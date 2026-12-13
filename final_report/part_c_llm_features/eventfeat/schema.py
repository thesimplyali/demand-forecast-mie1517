"""Feature definitions (Part C1).

Each feature is something an LLM estimates from the pre-event description.
Three kinds:
  - count:   a number with real units (people); encoded as log1p(value)
  - ordinal: one label from an ordered list; encoded as 1..k
  - binary:  true/false; encoded as 0/1

The text here is shown to the LLM verbatim, so every change to it changes
PROMPT_VERSION (see prompts.py) and invalidates cached answers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import math


@dataclass(frozen=True)
class Feature:
    name: str
    kind: str                      # "count" | "ordinal" | "binary"
    question: str                  # what the LLM is asked
    help: str = ""                 # extra rubric text
    levels: Tuple[str, ...] = ()   # ordinal labels, ordered low -> high
    level_help: Tuple[str, ...] = ()
    min_value: Optional[float] = None
    max_value: Optional[float] = None

    def __post_init__(self):
        if self.kind not in ("count", "ordinal", "binary"):
            raise ValueError(f"unknown kind {self.kind!r} for {self.name}")
        if self.kind == "ordinal" and len(self.levels) != len(self.level_help):
            raise ValueError(f"{self.name}: levels and level_help differ in length")

    def type_hint(self) -> str:
        """Short description of the allowed JSON value."""
        if self.kind == "count":
            return "integer"
        if self.kind == "binary":
            return "true or false"
        return "one of " + ", ".join(f'"{lv}"' for lv in self.levels)

    def encode(self, value) -> float:
        """Map a validated value to a number for the downstream model."""
        if value is None:
            return float("nan")
        if self.kind == "count":
            return math.log1p(float(value))
        if self.kind == "binary":
            return 1.0 if value else 0.0
        return float(self.levels.index(value) + 1)


FEATURES: List[Feature] = [
    Feature(
        name="expected_attendance",
        kind="count",
        question=(
            "How many people will attend this event on this date? For a multi-day "
            "event, count this day only. For a parade, race or street event, count "
            "participants plus spectators along the route."
        ),
        help=(
            "Give one integer. Base it on the size of the venue or area (use the "
            "venue capacity when it is given) and on how much demand this particular "
            "event (teams, performers, occasion) usually draws. For sports, count the "
            "crowd, not the players."
        ),
        min_value=0,
        max_value=5_000_000,
    ),
    Feature(
        name="high_stakes",
        kind="binary",
        question=(
            "Is demand for this event clearly higher than for a typical event of the "
            "same kind at the same venue?"
        ),
        help=(
            "True for playoff or postseason games, season openers, major rivalries, "
            "tours by globally famous performers, and once-a-year signature events. "
            "False for ordinary regular-season games and routine shows."
        ),
    ),
    Feature(
        name="free_public",
        kind="binary",
        question="Can most people attend without buying a ticket?",
        help=(
            "True for free public events such as parades, fireworks, open-streets "
            "days, free festivals and race spectators. False if most attendees need "
            "a ticket or paid admission."
        ),
    ),
    Feature(
        name="audience_age",
        kind="ordinal",
        question="What is the typical age of the crowd?",
        levels=("young", "mixed", "older"),
        level_help=(
            "most attendees are roughly 18 to 34",
            "a broad range of ages, often including families with children",
            "most attendees are roughly 45 or older",
        ),
    ),
    Feature(
        name="formality",
        kind="ordinal",
        question="How dressed-up and formal is the typical attendee?",
        levels=("casual", "smart_casual", "formal"),
        level_help=(
            "everyday or sports clothes such as jerseys, t-shirts and sneakers",
            "many people dress up somewhat, as for theatre or an upscale concert",
            "formal or elegant dress is common, as for opera, symphony, ballet, "
            "galas or award ceremonies",
        ),
    ),
    Feature(
        name="exit_pattern",
        kind="ordinal",
        question="How do attendees leave the event?",
        levels=("burst", "gradual", "spread"),
        level_help=(
            "most people leave together within about 30 to 45 minutes after a fixed "
            "end time, as after a game, concert, show or fireworks",
            "departures stretch over one to three hours, as at races or parades "
            "where the crowd thins out as the event passes",
            "people arrive and leave throughout the opening hours, as at fairs, "
            "conventions, festivals or open-streets days",
        ),
    ),
    Feature(
        name="outdoor",
        kind="binary",
        question="Is the event held mainly in the open air?",
        help=(
            "True for open-air stadiums, parks, streets and waterfronts. False for "
            "indoor arenas, theatres, convention centres, and venues with a fixed or "
            "retractable roof (a retractable roof can be closed in bad weather)."
        ),
    ),
    Feature(
        name="street_closure",
        kind="binary",
        question=(
            "Does the event itself close public streets, beyond normal traffic "
            "control around a venue?"
        ),
        help=(
            "True for parades, races, open-streets days and festivals held on closed "
            "roads. False for events inside a venue or a park."
        ),
    ),
]

FEATURE_BY_NAME: Dict[str, Feature] = {f.name: f for f in FEATURES}

# Fields are split into two calls to limit anchoring between fields that are
# rated in one response (Stureborg et al. 2024).
DEFAULT_GROUPS: Dict[str, List[str]] = {
    "size": ["expected_attendance", "high_stakes", "free_public"],
    "crowd": ["audience_age", "formality", "exit_pattern", "outdoor", "street_closure"],
}


def check_groups(groups: Dict[str, List[str]]) -> None:
    """Every feature must appear in exactly one group."""
    seen: List[str] = []
    for g, names in groups.items():
        for n in names:
            if n not in FEATURE_BY_NAME:
                raise ValueError(f"group {g!r}: unknown feature {n!r}")
            seen.append(n)
    dup = {n for n in seen if seen.count(n) > 1}
    if dup:
        raise ValueError(f"features in more than one group: {sorted(dup)}")


check_groups(DEFAULT_GROUPS)
