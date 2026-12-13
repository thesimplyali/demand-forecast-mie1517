"""Turn raw LLM text into validated feature values.

Small models often wrap JSON in code fences, add text around it, use Python
literals (True/None) or write numbers as "45,000". We fix only these surface
problems; anything else is reported as an error so the runner can ask the
model to repair its answer.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from .schema import FEATURE_BY_NAME, Feature


def extract_json_object(text: str) -> Optional[str]:
    """Return the first balanced {...} block in text, or None."""
    if text is None:
        return None
    # drop any reasoning block a thinking model still writes before the answer
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    t = re.sub(r"```(?:json)?", "", t)
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return t[start:i + 1]
        start = t.find("{", start + 1)
    return None


def _loads_lenient(block: str) -> Any:
    try:
        return json.loads(block)
    except json.JSONDecodeError:
        pass
    fixed = re.sub(r",\s*([}\]])", r"\1", block)                 # trailing commas
    fixed = re.sub(r"\bTrue\b", "true", fixed)
    fixed = re.sub(r"\bFalse\b", "false", fixed)
    fixed = re.sub(r"\bNone\b", "null", fixed)
    return json.loads(fixed)


def parse_json(text: str) -> Tuple[Optional[dict], Optional[str]]:
    """Return (object, error)."""
    block = extract_json_object(text)
    if block is None:
        return None, "no JSON object found"
    try:
        obj = _loads_lenient(block)
    except json.JSONDecodeError as e:
        return None, f"invalid JSON ({e.msg})"
    if not isinstance(obj, dict):
        return None, "JSON is not an object"
    return obj, None


_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_RANGE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)")


def _to_count(v: Any, f: Feature) -> Tuple[Optional[int], Optional[str]]:
    if isinstance(v, bool):
        return None, f'"{f.name}" must be an integer, not true/false'
    if isinstance(v, (int, float)):
        x = float(v)
    elif isinstance(v, str):
        s = v.strip().lower().replace(",", "").replace("_", "")
        rng = _RANGE.search(s)
        m = _NUM.search(s)
        if not m:
            return None, f'"{f.name}" must be an integer'
        if rng:  # "40000-45000" or "40000 to 45000": take the midpoint
            x = (float(rng.group(1)) + float(rng.group(2))) / 2
            tail = s[rng.end():].strip()
        else:
            x = float(m.group())
            tail = s[m.end():].strip()
        if re.match(r"(k|thousand)\b", tail):
            x *= 1_000
        elif re.match(r"(m|mn|million)\b", tail):
            x *= 1_000_000
    else:
        return None, f'"{f.name}" must be an integer'
    if not math.isfinite(x):
        return None, f'"{f.name}" must be a finite number'
    if f.min_value is not None and x < f.min_value:
        return None, f'"{f.name}" must be at least {f.min_value:g}'
    if f.max_value is not None and x > f.max_value:
        return None, f'"{f.name}" must be at most {f.max_value:g}'
    return int(round(x)), None


def _norm_label(s: str) -> str:
    return re.sub(r"[\s\-]+", "_", s.strip().lower())


def _to_ordinal(v: Any, f: Feature) -> Tuple[Optional[str], Optional[str]]:
    allowed = ", ".join(f'"{lv}"' for lv in f.levels)
    if isinstance(v, bool):
        return None, f'"{f.name}" must be one of {allowed}'
    if isinstance(v, (int, float)) and float(v).is_integer() and 1 <= int(v) <= len(f.levels):
        return f.levels[int(v) - 1], None
    if isinstance(v, str):
        s = _norm_label(v)
        if s in f.levels:
            return s, None
        # tolerate e.g. "smart casual" or "Burst (most leave together)"
        hits = [lv for lv in f.levels if re.match(re.escape(lv) + r"(?![a-z0-9])", s)]
        if len(hits) == 1:
            return hits[0], None
    return None, f'"{f.name}" must be one of {allowed}'


_TRUE = {"true", "yes", "y", "1"}
_FALSE = {"false", "no", "n", "0"}


def _to_binary(v: Any, f: Feature) -> Tuple[Optional[bool], Optional[str]]:
    if isinstance(v, bool):
        return v, None
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v), None
    if isinstance(v, str):
        s = v.strip().lower()
        if s in _TRUE:
            return True, None
        if s in _FALSE:
            return False, None
    return None, f'"{f.name}" must be true or false'


def validate(obj: dict, fields: List[str]) -> Tuple[Dict[str, Any], List[str]]:
    """Return (values, errors). values holds only the fields that passed."""
    values: Dict[str, Any] = {}
    errors: List[str] = []
    for name in fields:
        f = FEATURE_BY_NAME[name]
        if name not in obj or obj[name] is None:
            errors.append(f'missing "{name}"')
            continue
        conv = {"count": _to_count, "ordinal": _to_ordinal, "binary": _to_binary}[f.kind]
        val, err = conv(obj[name], f)
        if err:
            errors.append(err)
        else:
            values[name] = val
    return values, errors


def parse_answer(text: str, fields: List[str]) -> Tuple[Dict[str, Any], List[str], Optional[str]]:
    """Parse and validate one answer. Returns (values, errors, reasoning)."""
    obj, err = parse_json(text)
    if err:
        return {}, [err], None
    values, errors = validate(obj, fields)
    reasoning = obj.get("reasoning")
    return values, errors, reasoning if isinstance(reasoning, str) else None


def parse_critique(text: str, fields: List[str]) -> Tuple[Optional[List[dict]], Optional[str]]:
    """Parse a critic's answer. Issues about unknown fields or with invalid
    suggested values are dropped (they cannot be acted on)."""
    obj, err = parse_json(text)
    if err:
        return None, err
    issues = obj.get("issues")
    if not isinstance(issues, list):
        return None, 'missing "issues" list'
    clean = []
    for it in issues:
        if not isinstance(it, dict) or it.get("field") not in fields:
            continue
        val, verr = validate({it["field"]: it.get("suggested")}, [it["field"]])
        if verr:
            continue
        clean.append({"field": it["field"], "suggested": val[it["field"]],
                      "reason": str(it.get("reason", ""))[:300]})
    return clean, None
