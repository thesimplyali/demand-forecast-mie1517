"""Seating capacity of the fixed venues in our data (pre-event, public facts).

Source: English Wikipedia infoboxes, read December 2026. Only seated venues
are listed; streets, parks, waterfronts and convention centres have no fixed
capacity and get no line. Values are per configuration where the source gives
one (keys are our `subcategory` values; "default" otherwise).
"""
from __future__ import annotations

from typing import Optional

VENUE_CAPACITY = {
    "Madison Square Garden": {"default": "about 19,800 seats for basketball",
                              "NHL": "about 18,000 seats for ice hockey"},
    "Barclays Center": {"default": "about 17,700 seats for basketball"},
    "Yankee Stadium": {"default": "about 46,500 seats for baseball",
                       "MLS": "about 28,700 seats in its soccer setup",
                       "college football": "about 54,300 seats for football"},
    "United Center": {"default": "about 20,900 seats for basketball",
                      "NHL": "about 19,700 seats for ice hockey"},
    "Wintrust Arena": {"default": "about 10,400 seats for basketball"},
    "Wrigley Field": {"default": "about 41,600 seats for baseball"},
    "Guaranteed Rate Field": {"default": "about 40,600 seats for baseball"},
    "Soldier Field": {"default": "about 62,500 seats for football"},
    "Scotiabank Arena": {"default": "about 19,800 seats for basketball and concerts",
                         "NHL": "about 18,800 seats for ice hockey",
                         "college hockey": "about 18,800 seats for ice hockey"},
    "Rogers Centre": {"default": "about 39,000 seats for baseball",
                      "pop": "up to about 55,000 for a full-stadium concert (about 10,000 "
                             "in its smallest concert setup)"},
    "BMO Field": {"default": "about 28,000 seats"},
    "Coca-Cola Coliseum": {"default": "about 8,100 seats for ice hockey; concert layouts vary"},
    "History": {"default": "about 2,500 people"},
}


def capacity_text(venue: Optional[str], subcategory: Optional[str]) -> Optional[str]:
    caps = VENUE_CAPACITY.get(venue or "")
    if not caps:
        return None
    return caps.get(subcategory or "", caps["default"])
