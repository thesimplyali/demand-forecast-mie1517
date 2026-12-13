"""Prompt construction for feature extraction, critique and revision.

All prompts are plain chat messages: [{"role": ..., "content": ...}, ...].
The few-shot examples are invented events (not from our cities' data), so
they cannot leak into the evaluation. They are fixed and identical for every
event, as recommended by the literature review (no rolling history).
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from typing import Dict, List, Optional

from .schema import DEFAULT_GROUPS, FEATURE_BY_NAME, Feature
from .venues import VENUE_CAPACITY, capacity_text

Message = Dict[str, str]

# ---------------------------------------------------------------------------
# Few-shot examples (invented; values are illustrative and internally consistent)
# ---------------------------------------------------------------------------
EXAMPLES: List[dict] = [
    {
        "event": (
            "Type: sports / minor-league baseball\n"
            "Venue: a 9,000-seat open-air ballpark\n"
            "Starts: Tuesday, 7:05 PM\n"
            "Description: Regular-season game between two minor-league teams."
        ),
        "answer": {
            "reasoning": "Weeknight minor-league game; small ballpark usually about "
                         "two-thirds full; family crowd in casual clothes that leaves "
                         "together after the last out.",
            "expected_attendance": 5500, "high_stakes": False, "free_public": False,
            "audience_age": "mixed", "formality": "casual", "exit_pattern": "burst",
            "outdoor": True, "street_closure": False,
        },
    },
    {
        "event": (
            "Type: performing arts / opera\n"
            "Venue: a 3,000-seat opera house\n"
            "Starts: Saturday, 7:30 PM\n"
            "Description: Opening night of a new production."
        ),
        "answer": {
            "reasoning": "Opening night draws a near-full house of mostly older "
                         "regulars in formal dress, leaving together at the end.",
            "expected_attendance": 2900, "high_stakes": True, "free_public": False,
            "audience_age": "older", "formality": "formal", "exit_pattern": "burst",
            "outdoor": False, "street_closure": False,
        },
    },
    {
        "event": (
            "Type: festival / food festival\n"
            "Venue: a downtown park and several adjacent blocks closed to traffic\n"
            "Starts: Saturday, 11:00 AM; open until 9:00 PM\n"
            "Description: Free three-day summer food festival. Day 2 of 3."
        ),
        "answer": {
            "reasoning": "Free weekend festival day with people coming and going all "
                         "day; mixed ages and families; streets are closed for it.",
            "expected_attendance": 60000, "high_stakes": False, "free_public": True,
            "audience_age": "mixed", "formality": "casual", "exit_pattern": "spread",
            "outdoor": True, "street_closure": True,
        },
    },
    {
        "event": (
            "Type: concert / pop\n"
            "Venue: a 50,000-seat open-air stadium\n"
            "Starts: Friday, 7:00 PM\n"
            "Description: Sold-out world-tour stop by a globally famous pop star."
        ),
        "answer": {
            "reasoning": "A global star's sold-out stadium show fills the venue with "
                         "a mostly young crowd that leaves at once after the encore.",
            "expected_attendance": 50000, "high_stakes": True, "free_public": False,
            "audience_age": "young", "formality": "casual", "exit_pattern": "burst",
            "outdoor": True, "street_closure": False,
        },
    },
    {
        "event": (
            "Type: race / half marathon\n"
            "Venue: a route through downtown streets\n"
            "Starts: Sunday, 7:30 AM\n"
            "Description: Annual half marathon with about 10,000 registered runners."
        ),
        "answer": {
            "reasoning": "About 10,000 runners plus spectators along closed streets; "
                         "finishers and spectators leave over several hours.",
            "expected_attendance": 30000, "high_stakes": False, "free_public": True,
            "audience_age": "mixed", "formality": "casual", "exit_pattern": "gradual",
            "outdoor": True, "street_closure": True,
        },
    },
    {
        "event": (
            "Type: comedy / stand-up\n"
            "Venue: a 2,500-seat theatre\n"
            "Starts: Thursday, 8:00 PM\n"
            "Description: Stand-up show by a comedian popular with younger audiences."
        ),
        "answer": {
            "reasoning": "Popular comedian in a mid-size theatre; mostly young adults "
                         "who dress up a little for a night out; one exit wave.",
            "expected_attendance": 2400, "high_stakes": False, "free_public": False,
            "audience_age": "young", "formality": "smart_casual",
            "exit_pattern": "burst", "outdoor": False, "street_closure": False,
        },
    },
]

RULES = (
    "Rules:\n"
    "- Use only what was knowable before the event: the description plus general "
    "knowledge about the venue, teams, performers and city. Do not use knowledge of "
    "what actually happened at this specific event (reported attendance, scores, "
    "cancellations, weather).\n"
    "- Judge each event on its own and apply the definitions exactly.\n"
    "- Answer with one JSON object and nothing else."
)


def render_feature(f: Feature) -> str:
    lines = [f'- "{f.name}" ({f.type_hint()}): {f.question}']
    if f.help:
        lines.append(f"  {f.help}")
    for lv, desc in zip(f.levels, f.level_help):
        lines.append(f'  * "{lv}": {desc}')
    return "\n".join(lines)


def keys_line(fields: List[str]) -> str:
    return "Keys, in this order: " + ", ".join(['"reasoning"'] + [f'"{n}"' for n in fields])


def example_answer(answer: dict, fields: List[str]) -> str:
    out = {"reasoning": answer["reasoning"]}
    for n in fields:
        out[n] = answer[n]
    return json.dumps(out, ensure_ascii=False)


def system_prompt(fields: List[str]) -> str:
    parts = [
        "You prepare event information for a city transport model. For each event, "
        "estimate the features below from its description, as a well-informed local "
        "planner would a few days before the event.",
        RULES,
        "Features:\n" + "\n".join(render_feature(FEATURE_BY_NAME[n]) for n in fields),
        "Output format: one JSON object. \"reasoning\" comes first and has at most "
        "40 words. " + keys_line(fields) + ".",
        "Invented examples that show the format and how to apply the definitions:",
    ]
    for i, ex in enumerate(EXAMPLES, 1):
        parts.append(f"Example {i}\n{ex['event']}\nAnswer: {example_answer(ex['answer'], fields)}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Event rendering
# ---------------------------------------------------------------------------
def _fmt_time(s) -> Optional[str]:
    if s is None or (isinstance(s, float) and s != s) or str(s).strip() == "":
        return None
    try:
        t = datetime.fromisoformat(str(s).strip())
    except ValueError:
        return str(s)
    hour = t.strftime("%I").lstrip("0") or "12"
    return f"{t.strftime('%A, %B')} {t.day}, {t.year}, {hour}:{t.strftime('%M %p')}"


def _clean(v) -> Optional[str]:
    if v is None or (isinstance(v, float) and v != v):
        return None
    s = str(v).strip()
    return s or None


def mask_team_names(text: str, home: Optional[str], away: Optional[str]) -> str:
    """Replace team names with neutral placeholders (leakage test)."""
    for name, placeholder in ((home, "the home team"), (away, "the visiting team")):
        if name:
            text = re.sub(re.escape(name), placeholder, text)
    return text


def render_event(row: dict, mask_teams: bool = False, venue_facts: bool = True) -> str:
    """Pre-event information only: no attendance, no source URL.
    venue_facts adds the venue's seating capacity (see venues.py)."""
    cat = _clean(row.get("category"))
    sub = _clean(row.get("subcategory"))
    venue = _clean(row.get("venue"))
    loc = _clean(row.get("location_type"))
    text = _clean(row.get("text")) or ""
    if mask_teams:
        text = mask_team_names(text, _clean(row.get("home_team")), _clean(row.get("away_team")))
    lines = [f"City: {_clean(row.get('city'))}"]
    lines.append("Type: " + " / ".join(x for x in (cat, sub) if x))
    if venue:
        lines.append(f"Venue: {venue}" + (f" ({loc})" if loc else ""))
        cap = capacity_text(venue, sub) if venue_facts else None
        if cap:
            lines.append(f"Venue capacity: {cap}")
    st, en = _fmt_time(row.get("start_time")), _fmt_time(row.get("expected_end_time"))
    if st:
        lines.append(f"Starts: {st} (local time)")
    if en:
        lines.append(f"Expected end: {en}")
    lines.append(f"Description: {text}")
    return "\n".join(lines)


def answer_messages(row: dict, fields: List[str], mask_teams: bool = False) -> List[Message]:
    return [
        {"role": "system", "content": system_prompt(fields)},
        {"role": "user", "content": "Event:\n" + render_event(row, mask_teams)
         + "\n\nReturn the JSON object now."},
    ]


REPAIR_TEXT = "Your answer could not be used: {errors}. Return only the corrected JSON object. "

REVISE_TEXT = (
    "A reviewer checked your answer and raised these points:\n{issues}\n"
    "Reconsider each point. Change a value only if the reviewer's reason is "
    "convincing given the event information and the definitions; otherwise keep "
    "your value. Return the complete JSON object in the same format. "
)


def repair_message(errors: List[str], fields: List[str]) -> Message:
    return {
        "role": "user",
        "content": REPAIR_TEXT.format(errors="; ".join(errors)) + keys_line(fields) + ".",
    }


# ---------------------------------------------------------------------------
# Critique and revision (variant V4)
# ---------------------------------------------------------------------------
def critic_system_prompt(fields: List[str]) -> str:
    return "\n\n".join([
        "You review another analyst's feature estimates for an event, using the "
        "same definitions. Check each value against the definitions and the event "
        "information. Report only values you believe are clearly wrong, with your "
        "corrected value and a one-sentence reason. If all values are reasonable, "
        "return an empty list.",
        RULES,
        "Features:\n" + "\n".join(render_feature(FEATURE_BY_NAME[n]) for n in fields),
        'Output format: {"issues": [{"field": "<feature name>", "suggested": '
        '<corrected value>, "reason": "<one sentence>"}]}. Use {"issues": []} if '
        "you agree with every value.",
    ])


def critic_messages(row: dict, fields: List[str], answer: dict,
                    mask_teams: bool = False) -> List[Message]:
    shown = {n: answer.get(n) for n in fields}
    return [
        {"role": "system", "content": critic_system_prompt(fields)},
        {"role": "user", "content": "Event:\n" + render_event(row, mask_teams)
         + "\n\nEstimates to review:\n" + json.dumps(shown, ensure_ascii=False)
         + "\n\nReturn the JSON object now."},
    ]


def revise_messages(row: dict, fields: List[str], first_raw: str, issues: List[dict],
                    mask_teams: bool = False) -> List[Message]:
    msgs = answer_messages(row, fields, mask_teams)
    msgs.append({"role": "assistant", "content": first_raw})
    msgs.append({
        "role": "user",
        "content": REVISE_TEXT.format(issues=json.dumps(issues, ensure_ascii=False))
        + keys_line(fields) + ".",
    })
    return msgs


# ---------------------------------------------------------------------------
# Version hash: any change to the text above changes it
# ---------------------------------------------------------------------------
def prompt_version(groups: Dict[str, List[str]] = DEFAULT_GROUPS) -> str:
    h = hashlib.sha1()
    for g in sorted(groups):
        h.update(g.encode())
        h.update(system_prompt(groups[g]).encode())
        h.update(critic_system_prompt(groups[g]).encode())
    for s in (RULES, REPAIR_TEXT, REVISE_TEXT):
        h.update(s.encode())
    h.update(json.dumps(VENUE_CAPACITY, sort_keys=True).encode())
    h.update(render_event({"city": "X", "category": "c", "subcategory": "s", "venue": "v",
                           "location_type": "venue", "start_time": "2024-01-06 19:30",
                           "expected_end_time": "2024-01-06 22:00", "text": "t"}).encode())
    return h.hexdigest()[:10]
