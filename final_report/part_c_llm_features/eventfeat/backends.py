"""LLM backends with one interface:

    backend.chat(conversations, temperature=..., top_p=..., max_tokens=..., n=..., seed=...)
        -> list (one per conversation) of lists (n completions) of strings

- HFBackend:     Hugging Face transformers. Works on any GPU, including a free
                 Colab T4 (use float16 there; T4 has no bfloat16).
- VLLMBackend:   vLLM. Much faster on A100/L4; T4 support depends on the vLLM version.
- OpenAICompatBackend: any OpenAI-compatible HTTP API. The key is read from an
                 environment variable and never printed.
- MockBackend:   deterministic fake model for tests (no GPU, no network).
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import re
import time
from typing import Dict, List, Optional

Conversation = List[Dict[str, str]]


def merge_system_into_user(conv: Conversation) -> Conversation:
    """For chat templates that reject a system role (e.g. some Mistral/Gemma)."""
    if not conv or conv[0]["role"] != "system":
        return conv
    sys_text, rest = conv[0]["content"], [dict(m) for m in conv[1:]]
    if rest and rest[0]["role"] == "user":
        rest[0]["content"] = sys_text + "\n\n" + rest[0]["content"]
    else:
        rest.insert(0, {"role": "user", "content": sys_text})
    return rest


class Backend:
    name: str = "backend"

    def chat(self, conversations: List[Conversation], *, temperature: float = 0.0,
             top_p: float = 1.0, max_tokens: int = 256, n: int = 1,
             seed: Optional[int] = None) -> List[List[str]]:
        raise NotImplementedError

    def close(self) -> None:
        """Free memory (GPU) before loading the next model."""

    def info(self) -> dict:
        return {"backend": type(self).__name__, "model": self.name}


# ---------------------------------------------------------------------------
# Hugging Face transformers
# ---------------------------------------------------------------------------
MODEL_CLASSES = ("AutoModelForCausalLM", "AutoModelForMultimodalLM", "AutoModelForImageTextToText")


def load_hf_model(transformers, model_id, kwargs):
    """Newer families (Qwen3.5, Gemma 4) are multimodal checkpoints that the
    causal-LM class may refuse; we only feed them text, so try the classes in turn."""
    errors = []
    for cls_name in MODEL_CLASSES:
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            return cls.from_pretrained(model_id, **kwargs), cls_name
        except (ValueError, KeyError, TypeError) as e:   # "Unrecognized configuration class ..."
            errors.append(f"{cls_name}: {str(e)[:200]}")
    raise RuntimeError(f"could not load {model_id}:\n" + "\n".join(errors))


class HFBackend(Backend):
    """template_kwargs go to the chat template; the default switches thinking
    off for families that think by default (Qwen3/3.5, Gemma 4). Templates that
    do not use the variable ignore it."""

    def __init__(self, model_id: str, dtype: str = "float16", load_in_4bit: bool = False,
                 batch_size: int = 8, merge_system: bool = False,
                 trust_remote_code: bool = False, token_env: str = "HF_TOKEN",
                 template_kwargs: Optional[dict] = None):
        import torch
        import transformers
        from transformers import AutoTokenizer

        self.torch = torch
        self.name = model_id
        self.batch_size = batch_size
        self.merge_system = merge_system
        self.template_kwargs = {"enable_thinking": False} if template_kwargs is None else template_kwargs
        token = os.environ.get(token_env) or None
        self.tok = AutoTokenizer.from_pretrained(model_id, token=token, padding_side="left",
                                                 trust_remote_code=trust_remote_code)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kwargs = dict(device_map="auto", token=token, trust_remote_code=trust_remote_code)
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4")
        else:
            kwargs["torch_dtype"] = getattr(torch, dtype)
        self.model, self.model_class = load_hf_model(transformers, model_id, kwargs)
        self.model.eval()
        self._dtype = "4bit" if load_in_4bit else dtype

    def _render(self, conv: Conversation) -> str:
        if self.merge_system:
            conv = merge_system_into_user(conv)
        return self.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True,
                                            **self.template_kwargs)

    def chat(self, conversations, *, temperature=0.0, top_p=1.0, max_tokens=256, n=1, seed=None):
        torch = self.torch
        prompts = [self._render(c) for c in conversations]
        out: List[List[str]] = []
        # n samples per prompt multiply memory use, so fewer prompts per batch.
        bs = max(1, self.batch_size // max(1, n))
        for i in range(0, len(prompts), bs):
            batch = prompts[i:i + bs]
            # The chat template already holds the special tokens.
            enc = self.tok(batch, return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)
            gen = dict(max_new_tokens=max_tokens, pad_token_id=self.tok.pad_token_id,
                       num_return_sequences=n)
            if temperature and temperature > 0:
                gen.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=0)
            else:
                gen.update(do_sample=False, temperature=None, top_p=None, top_k=None)
                if n > 1:
                    raise ValueError("n > 1 needs temperature > 0")
            if seed is not None:
                torch.manual_seed(seed + i)
            with torch.no_grad():
                ids = self.model.generate(**enc, **gen)
            new = ids[:, enc["input_ids"].shape[1]:]
            texts = self.tok.batch_decode(new, skip_special_tokens=True)
            # generate() returns rows ordered prompt0 seq0..n-1, prompt1 seq0..n-1, ...
            for j in range(len(batch)):
                out.append(texts[j * n:(j + 1) * n])
        return out

    def close(self):
        del self.model
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def info(self):
        return {"backend": "hf", "model": self.name, "dtype": self._dtype,
                "model_class": self.model_class, "template_kwargs": self.template_kwargs}


# ---------------------------------------------------------------------------
# vLLM
# ---------------------------------------------------------------------------
class VLLMBackend(Backend):
    def __init__(self, model_id: str, dtype: str = "auto", max_model_len: int = 4096,
                 gpu_memory_utilization: float = 0.85, merge_system: bool = False,
                 **engine_kwargs):
        from vllm import LLM, SamplingParams

        self.SamplingParams = SamplingParams
        self.name = model_id
        self.merge_system = merge_system
        self.llm = LLM(model=model_id, dtype=dtype, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, **engine_kwargs)
        self._dtype = dtype

    def chat(self, conversations, *, temperature=0.0, top_p=1.0, max_tokens=256, n=1, seed=None):
        if (not temperature) and n > 1:
            raise ValueError("n > 1 needs temperature > 0")
        sp = self.SamplingParams(n=n, temperature=temperature or 0.0,
                                 top_p=top_p if temperature else 1.0,
                                 max_tokens=max_tokens, seed=seed)
        convs = [merge_system_into_user(c) if self.merge_system else c for c in conversations]
        res = self.llm.chat(convs, sp, use_tqdm=False)
        return [[o.text for o in r.outputs] for r in res]

    def close(self):
        import torch
        del self.llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def info(self):
        return {"backend": "vllm", "model": self.name, "dtype": self._dtype}


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP API
# ---------------------------------------------------------------------------
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class OpenAICompatBackend(Backend):
    """A call that still fails after all retries returns None (not text), so
    the runner does not cache it and the next run tries it again.

    fixed_temperature: send this temperature whatever the runner asks for
        (Gemini 3 models are meant to run at their default of 1.0).
    reasoning_effort: e.g. "minimal" or "none" (Gemini: "none" only for 2.5 models).
    min_max_tokens: raise max_tokens to at least this (thinking tokens count against it).
    rpm: at most this many requests per minute, over all threads.
    """

    def __init__(self, model: str, base_url: Optional[str] = None,
                 api_key_env: str = "OPENAI_API_KEY", max_workers: int = 4,
                 send_seed: bool = True, max_retries: int = 6,
                 fixed_temperature: Optional[float] = None,
                 reasoning_effort: Optional[str] = None, min_max_tokens: int = 0,
                 rpm: Optional[float] = None, client=None, backoff: float = 1.0):
        import threading

        self.backoff = backoff

        if client is None:
            from openai import OpenAI

            key = os.environ.get(api_key_env)
            if not key:
                raise RuntimeError(f"environment variable {api_key_env} is not set")
            # we retry ourselves; the client's own hidden retries made waits look like hangs
            client = OpenAI(api_key=key, base_url=base_url, timeout=90, max_retries=0)
        self.client = client
        self.name = model
        self.max_workers = max_workers
        self.send_seed = send_seed
        self.max_retries = max_retries
        self.base_url = base_url
        self.fixed_temperature = fixed_temperature
        self.reasoning_effort = reasoning_effort
        self.min_max_tokens = min_max_tokens
        self._interval = 60.0 / rpm if rpm else 0.0
        self._lock = threading.Lock()
        self._next_time = 0.0
        self.usage = {"calls": 0, "failed": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "total_tokens": 0}
        self.last_error: Optional[str] = None

    def _wait_turn(self):
        if not self._interval:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_time)
            self._next_time = start + self._interval
        if start > now:
            time.sleep(start - now)

    def _one(self, conv, temperature, top_p, max_tokens, seed):
        temp = self.fixed_temperature if self.fixed_temperature is not None else temperature
        kwargs = dict(model=self.name, messages=conv, temperature=temp,
                      max_tokens=max(max_tokens, self.min_max_tokens))
        if temp and top_p < 1.0:
            kwargs["top_p"] = top_p
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.send_seed and seed is not None:
            kwargs["seed"] = seed
        for attempt in range(self.max_retries):
            self._wait_turn()
            try:
                r = self.client.chat.completions.create(**kwargs)
                u = getattr(r, "usage", None)
                with self._lock:
                    self.usage["calls"] += 1
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        self.usage[k] += int(getattr(u, k, 0) or 0)
                return r.choices[0].message.content or ""
            except Exception as e:  # rate limits, timeouts, server errors
                self.last_error = f"{type(e).__name__}: {str(e)[:300]}"
                status = getattr(e, "status_code", None)
                if status in (400, 401, 403, 404):   # will not get better by waiting
                    print(f"[{self.name}] API error, not retried: {self.last_error}", flush=True)
                    break
                wait = min(60, self.backoff * 2 ** attempt * (5 if status == 429 else 1))
                if self.backoff >= 1:
                    print(f"[{self.name}] API error (attempt {attempt + 1}/{self.max_retries}), "
                          f"waiting {wait:.0f} s: {self.last_error[:160]}", flush=True)
                time.sleep(wait)
        with self._lock:
            self.usage["failed"] += 1
        return None

    def chat(self, conversations, *, temperature=0.0, top_p=1.0, max_tokens=256, n=1, seed=None):
        from concurrent.futures import ThreadPoolExecutor

        jobs = [(ci, k) for ci in range(len(conversations)) for k in range(n)]
        out = [[None] * n for _ in conversations]
        with ThreadPoolExecutor(self.max_workers) as ex:
            futs = {ex.submit(self._one, conversations[ci], temperature, top_p, max_tokens,
                              None if seed is None else seed + k): (ci, k) for ci, k in jobs}
            for fut, (ci, k) in futs.items():
                out[ci][k] = fut.result()
        return out

    def cost(self, usd_in_per_m: float, usd_out_per_m: float) -> float:
        """Cost so far. Thinking tokens are billed as output; they are in
        total_tokens - prompt_tokens even when completion_tokens leaves them out."""
        out_tok = max(self.usage["completion_tokens"],
                      self.usage["total_tokens"] - self.usage["prompt_tokens"])
        return (self.usage["prompt_tokens"] * usd_in_per_m + out_tok * usd_out_per_m) / 1e6

    def info(self):
        return {"backend": "openai_compat", "model": self.name, "base_url": self.base_url,
                "fixed_temperature": self.fixed_temperature,
                "reasoning_effort": self.reasoning_effort}


# ---------------------------------------------------------------------------
# Mock model for tests
# ---------------------------------------------------------------------------
class MockBackend(Backend):
    """Deterministic fake LLM. It reads the requested keys from the prompt,
    guesses values from keywords in the event text, adds model- and
    sample-specific noise, and returns broken output at `error_rate` so the
    repair path is exercised. It knows nothing real; use it only for tests."""

    def __init__(self, name: str = "mock-a", seed: int = 0, error_rate: float = 0.15,
                 flip_rate: float = 0.1, issue_rate: float = 0.3):
        self.name = name
        self.seed = seed
        self.error_rate = error_rate
        self.flip_rate = flip_rate
        self.issue_rate = issue_rate
        self.calls = 0

    @staticmethod
    def _keys(text: str) -> List[str]:
        m = re.search(r"Keys, in this order: (.*?)\.\s*$", text, flags=re.S | re.M)
        if not m:
            return []
        return [k for k in re.findall(r'"([a-z_]+)"', m.group(1)) if k != "reasoning"]

    def _rng(self, *parts) -> random.Random:
        h = hashlib.sha1("|".join(map(str, (self.seed,) + parts)).encode()).hexdigest()
        return random.Random(int(h[:12], 16))

    def _guess(self, event: str, keys: List[str], rng: random.Random, temperature: float) -> dict:
        e = event.lower()
        if "concert at history" in e:
            base = 2000
        elif any(w in e for w in ("streets", "route", "parade", "marathon", "fireworks")):
            base = 80000
        elif any(w in e for w in ("stadium", "field", "rogers centre", "wrigley")):
            base = 35000
        elif any(w in e for w in ("convention", "auto show", "autoshow", "exhibition")):
            base = 30000
        else:
            base = 17000
        noise = rng.gauss(0, 0.1 + 0.3 * temperature)
        ans = {
            "expected_attendance": int(base * (2.718281828 ** noise)),
            "high_stakes": any(w in e for w in ("postseason", "playoff", "swift", "final")),
            "free_public": any(w in e for w in ("parade", "fireworks", "open streets", "free")),
            "audience_age": "young" if "concert" in e else "mixed",
            "formality": "formal" if any(w in e for w in ("symphony", "orchestra", "opera")) else "casual",
            "exit_pattern": ("spread" if any(w in e for w in ("convention", "day ", "open streets", "fair"))
                             else "gradual" if any(w in e for w in ("parade", "marathon")) else "burst"),
            "outdoor": any(w in e for w in ("stadium", "field", "streets", "park", "waterfront")),
            "street_closure": any(w in e for w in ("parade", "open streets", "marathon", "closure")),
        }
        for k in list(ans):
            if k == "expected_attendance" or rng.random() >= self.flip_rate * (1 + temperature):
                continue
            v = ans[k]
            if isinstance(v, bool):
                ans[k] = not v
            else:
                levels = {"audience_age": ["young", "mixed", "older"],
                          "formality": ["casual", "smart_casual", "formal"],
                          "exit_pattern": ["burst", "gradual", "spread"]}[k]
                ans[k] = rng.choice([x for x in levels if x != v])
        return {"reasoning": "mock answer", **{k: ans[k] for k in keys}}

    def _complete(self, conv: Conversation, temperature: float, sample: int) -> str:
        self.calls += 1
        system = conv[0]["content"] if conv[0]["role"] == "system" else ""
        users = [m["content"] for m in conv if m["role"] == "user"]
        event = users[0]
        last = users[-1]
        rng = self._rng(event, last, temperature, sample)
        if system.startswith("You review another analyst"):
            shown = json.loads(last.split("Estimates to review:\n", 1)[1].split("\n\n")[0])
            issues = []
            if rng.random() < self.issue_rate and shown:
                field = rng.choice(sorted(shown))
                v = shown[field]
                sug = (not v) if isinstance(v, bool) else (
                    int(v * 1.5) if isinstance(v, int) else v)
                issues.append({"field": field, "suggested": sug, "reason": "mock critique"})
            return json.dumps({"issues": issues})
        keys = self._keys(last) or self._keys(system)
        if last.startswith("A reviewer checked"):
            prev = json.loads(conv[-2]["content"][conv[-2]["content"].find("{"):])
            issues = json.loads(last.split("points:\n", 1)[1].split("\nReconsider", 1)[0])
            for it in issues:
                if rng.random() < 0.5:
                    prev[it["field"]] = it["suggested"]
            return json.dumps(prev)
        ans = self._guess(event, keys, rng, temperature)
        if not last.startswith("Your answer could not be used") and rng.random() < self.error_rate:
            kind = rng.randrange(3)
            if kind == 0:
                return "Sure! " + json.dumps(ans)[:-1]          # unbalanced brace
            if kind == 1 and keys:
                ans.pop(keys[-1])                                # missing key
            elif keys:
                k = next((k for k in keys if k in ("audience_age", "formality", "exit_pattern")), None)
                if k:
                    ans[k] = "somewhat " + str(ans[k])           # invalid label
        return "```json\n" + json.dumps(ans) + "\n```"

    def chat(self, conversations, *, temperature=0.0, top_p=1.0, max_tokens=256, n=1, seed=None):
        if (not temperature) and n > 1:
            raise ValueError("n > 1 needs temperature > 0")
        return [[self._complete(c, temperature, (seed or 0) * 1000 + k) for k in range(n)]
                for c in conversations]
