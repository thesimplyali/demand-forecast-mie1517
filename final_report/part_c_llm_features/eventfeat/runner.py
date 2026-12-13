"""Run the variants and keep every answer in an append-only JSONL cache.

Cache keys include the prompt version, model, tag, group, event, stage and
sample, so a run can be stopped at any time (e.g. a Colab disconnect) and
resumed without repeating calls. Changing any prompt text changes the
prompt version, so old answers are never mixed with new ones.

Variants (built from these calls in aggregate.py):
  V1  one model, greedy (tag "greedy")
  V2  one model, n samples at temperature > 0, median (tag "sample")
  V3  several models, greedy, median across models (reuses V1 answers)
  V4  author's greedy answer -> critique by a second model -> author revises
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

from . import prompts
from .parsing import parse_answer, parse_critique
from .schema import DEFAULT_GROUPS, check_groups

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(x, **k):
        return x


def make_key(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()


class Cache:
    """Append-only JSONL store; the last record for a key wins."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: Dict[str, dict] = {}
        self.bad_lines = 0
        if self.path.exists():
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:   # e.g. a line cut off by a crash
                        self.bad_lines += 1
                        continue
                    self.records[rec["key"]] = rec

    def get(self, key: str) -> Optional[dict]:
        return self.records.get(key)

    def add_many(self, recs: Iterable[dict]) -> None:
        recs = list(recs)
        if not recs:
            return
        with open(self.path, "a", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        for r in recs:
            self.records[r["key"]] = r

    def __len__(self):
        return len(self.records)


def _rows(events) -> List[dict]:
    """Accept a DataFrame or a list of dicts."""
    if hasattr(events, "to_dict"):
        return events.to_dict("records")
    return list(events)


def _chunks(seq: list, size: int):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def _generate_with_repair(backend, convs, fields, parse: Callable, repair_msg: Callable,
                          temperature, top_p, max_tokens, n, seed, max_repairs):
    """Generate n answers per conversation; ask the model to fix invalid ones
    (greedy) up to max_repairs times. Returns per conversation a list of n dicts."""
    t0 = time.time()
    outs = backend.chat(convs, temperature=temperature, top_p=top_p,
                        max_tokens=max_tokens, n=n, seed=seed)
    results = []
    for conv, texts in zip(convs, outs):
        row = []
        for raw in texts:
            if raw is None:   # API call failed after retries: not an answer, do not cache
                row.append({"raw": None, "raw_first": None, "parsed": None,
                            "errors": ["api_error"], "n_repairs": 0, "history": [],
                            "api_error": True})
                continue
            parsed, errors = parse(raw)
            row.append({"raw": raw, "raw_first": raw, "parsed": parsed, "errors": errors,
                        "n_repairs": 0, "history": [{"role": "assistant", "content": raw}],
                        "api_error": False})
        results.append(row)
    for _ in range(max_repairs):
        todo = [(ci, k) for ci, row in enumerate(results) for k, r in enumerate(row)
                if r["errors"] and not r["api_error"]]
        if not todo:
            break
        rconvs = []
        for ci, k in todo:
            r = results[ci][k]
            rconvs.append(convs[ci] + r["history"] + [repair_msg(r["errors"])])
        routs = backend.chat(rconvs, temperature=0.0, top_p=1.0, max_tokens=max_tokens, n=1)
        for (ci, k), texts in zip(todo, routs):
            r = results[ci][k]
            raw = texts[0]
            if raw is None:
                r["api_error"] = True
                continue
            parsed, errors = parse(raw)
            r["history"] += [repair_msg(r["errors"]), {"role": "assistant", "content": raw}]
            r.update(raw=raw, parsed=parsed, errors=errors, n_repairs=r["n_repairs"] + 1)
    secs = (time.time() - t0) / max(1, len(convs) * n)
    return results, secs


def _base_record(pv, backend, tag, stage, group, eid, sample, **extra):
    rec = dict(prompt_version=pv, model=backend.name, backend=backend.info(), tag=tag,
               stage=stage, group=group, event_id=eid, sample=sample, ts=time.time())
    rec.update(extra)
    rec["key"] = make_key(pv, backend.name, tag, group, eid, stage, sample)
    return rec


def answer_key(pv, model, tag, group, eid, sample=0):
    return make_key(pv, model, tag, group, eid, "answer", sample)


# ---------------------------------------------------------------------------
# V1 / V2: answers
# ---------------------------------------------------------------------------
def run_answers(backend, events, cache: Cache, *, groups=DEFAULT_GROUPS, tag="greedy",
                temperature=0.0, top_p=0.95, n=1, seed=0, max_tokens=256, max_repairs=2,
                chunk_size=32, mask_teams=False) -> dict:
    check_groups(groups)
    pv = prompts.prompt_version(groups)
    rows = _rows(events)
    stats = {"calls_events": 0, "skipped_cached": 0, "api_errors": 0}
    for group, fields in groups.items():
        pending = [r for r in rows if not all(
            cache.get(answer_key(pv, backend.name, tag, group, r["event_id"], k)) for k in range(n))]
        stats["skipped_cached"] += len(rows) - len(pending)
        parse = lambda raw, f=fields: (lambda v, e, rs: ({"values": v, "reasoning": rs}, e))(*parse_answer(raw, f))
        repair = lambda errs, f=fields: prompts.repair_message(errs, f)
        for ci, chunk in enumerate(tqdm(list(_chunks(pending, chunk_size)),
                                        desc=f"{backend.name} {tag} {group}")):
            convs = [prompts.answer_messages(r, fields, mask_teams) for r in chunk]
            chunk_seed = None if seed is None else seed + 7919 * ci
            res, secs = _generate_with_repair(backend, convs, fields, parse, repair,
                                              temperature, top_p, max_tokens, n, chunk_seed,
                                              max_repairs)
            recs = []
            for r, row in zip(chunk, res):
                for k, a in enumerate(row):
                    if a["api_error"]:          # retried on the next run
                        stats["api_errors"] += 1
                        continue
                    p = a["parsed"] or {"values": {}, "reasoning": None}
                    recs.append(_base_record(
                        pv, backend, tag, "answer", group, r["event_id"], k,
                        temperature=temperature, top_p=top_p, n=n, seed=chunk_seed,
                        max_tokens=max_tokens, mask_teams=mask_teams,
                        raw=a["raw"], raw_first=a["raw_first"], values=p["values"],
                        reasoning=p["reasoning"], valid=not a["errors"],
                        errors=a["errors"], n_repairs=a["n_repairs"], seconds=secs))
            cache.add_many(recs)
            stats["calls_events"] += len(chunk)
    return stats


# ---------------------------------------------------------------------------
# V4: critique, then revision
# ---------------------------------------------------------------------------
def _critique_repair(errs):
    return {"role": "user", "content": prompts.REPAIR_TEXT.format(errors="; ".join(errs))
            + 'Format: {"issues": [{"field": ..., "suggested": ..., "reason": ...}]}.'}


def run_critique(critic, events, cache: Cache, *, author_model: str, author_tag="greedy",
                 groups=DEFAULT_GROUPS, max_tokens=384, max_repairs=2, chunk_size=32,
                 mask_teams=False) -> dict:
    pv = prompts.prompt_version(groups)
    tag = f"critique|{author_model}|{author_tag}"
    rows = _rows(events)
    stats = {"calls_events": 0, "skipped_cached": 0, "missing_author": 0, "api_errors": 0}
    for group, fields in groups.items():
        todo = []
        for r in rows:
            if cache.get(make_key(pv, critic.name, tag, group, r["event_id"], "critique", 0)):
                stats["skipped_cached"] += 1
                continue
            a = cache.get(answer_key(pv, author_model, author_tag, group, r["event_id"]))
            if not a or not a["valid"]:
                stats["missing_author"] += 1
                continue
            todo.append((r, a))
        parse = lambda raw, f=fields: (lambda iss, err: (iss, [err] if err else []))(*parse_critique(raw, f))
        for chunk in tqdm(list(_chunks(todo, chunk_size)), desc=f"critic {critic.name} {group}"):
            convs = [prompts.critic_messages(r, fields, a["values"], mask_teams) for r, a in chunk]
            res, secs = _generate_with_repair(critic, convs, fields, parse, _critique_repair,
                                              0.0, 1.0, max_tokens, 1, None, max_repairs)
            recs = []
            for (r, a), row in zip(chunk, res):
                c = row[0]
                if c["api_error"]:
                    stats["api_errors"] += 1
                    continue
                recs.append(_base_record(
                    pv, critic, tag, "critique", group, r["event_id"], 0,
                    author_model=author_model, author_tag=author_tag, raw=c["raw"],
                    issues=c["parsed"] if not c["errors"] else None, valid=not c["errors"],
                    errors=c["errors"], n_repairs=c["n_repairs"], seconds=secs))
            cache.add_many(recs)
            stats["calls_events"] += len(chunk)
    return stats


def run_revise(author, events, cache: Cache, *, critic_model: str, author_tag="greedy",
               groups=DEFAULT_GROUPS, max_tokens=256, max_repairs=2, chunk_size=32,
               mask_teams=False) -> dict:
    pv = prompts.prompt_version(groups)
    ctag = f"critique|{author.name}|{author_tag}"
    tag = f"revise|{critic_model}|{author_tag}"
    rows = _rows(events)
    stats = {"calls_events": 0, "no_issues": 0, "skipped_cached": 0, "missing_inputs": 0,
             "api_errors": 0}
    for group, fields in groups.items():
        todo, recs = [], []
        for r in rows:
            eid = r["event_id"]
            if cache.get(make_key(pv, author.name, tag, group, eid, "revise", 0)):
                stats["skipped_cached"] += 1
                continue
            a = cache.get(answer_key(pv, author.name, author_tag, group, eid))
            c = cache.get(make_key(pv, critic_model, ctag, group, eid, "critique", 0))
            if not a or not a["valid"] or not c or not c["valid"]:
                stats["missing_inputs"] += 1
                continue
            if not c["issues"]:   # nothing to reconsider: keep the first answer, no call
                recs.append(_base_record(
                    pv, author, tag, "revise", group, eid, 0, critic_model=critic_model,
                    values=a["values"], reasoning=a.get("reasoning"), issues=[], changed=[],
                    adopted=[], skipped=True, valid=True, errors=[], n_repairs=0, raw=None))
                stats["no_issues"] += 1
            else:
                todo.append((r, a, c))
        cache.add_many(recs)
        parse = lambda raw, f=fields: (lambda v, e, rs: ({"values": v, "reasoning": rs}, e))(*parse_answer(raw, f))
        repair = lambda errs, f=fields: prompts.repair_message(errs, f)
        for chunk in tqdm(list(_chunks(todo, chunk_size)), desc=f"revise {author.name} {group}"):
            convs = []
            for r, a, c in chunk:
                first = json.dumps({"reasoning": a.get("reasoning") or "", **a["values"]},
                                   ensure_ascii=False)
                convs.append(prompts.revise_messages(r, fields, first, c["issues"], mask_teams))
            res, secs = _generate_with_repair(author, convs, fields, parse, repair,
                                              0.0, 1.0, max_tokens, 1, None, max_repairs)
            recs = []
            for (r, a, c), row in zip(chunk, res):
                x = row[0]
                if x["api_error"]:
                    stats["api_errors"] += 1
                    continue
                p = x["parsed"] or {"values": {}, "reasoning": None}
                changed = [f for f in fields if f in p["values"] and p["values"][f] != a["values"].get(f)]
                adopted = [it["field"] for it in c["issues"]
                           if p["values"].get(it["field"]) == it["suggested"]]
                recs.append(_base_record(
                    pv, author, tag, "revise", group, r["event_id"], 0, critic_model=critic_model,
                    values=p["values"], reasoning=p["reasoning"], issues=c["issues"],
                    changed=changed, adopted=adopted, skipped=False, valid=not x["errors"],
                    errors=x["errors"], n_repairs=x["n_repairs"], raw=x["raw"], seconds=secs))
            cache.add_many(recs)
            stats["calls_events"] += len(chunk)
    return stats
