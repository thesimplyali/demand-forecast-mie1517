# LLM event features (Part C1)

Eight features that an LLM estimates from each event's pre-event description.
They are computed once, saved, and used as fixed inputs to the stage-2 model.
The exact wording the LLM sees is in `eventfeat/schema.py`.

| Feature | Type | Values | Encoded as | Why it matters for bike departures |
|---|---|---|---|---|
| `expected_attendance` | count | people (integer) | log(1 + people) | Size of the crowd that leaves the venue |
| `high_stakes` | binary | true / false | 0 / 1 | Unusual demand for this venue: playoffs, rivalries, famous tours, signature events |
| `free_public` | binary | true / false | 0 / 1 | Free events draw a different, often more local crowd |
| `audience_age` | ordinal | young / mixed / older | 1 / 2 / 3 | Bike-share riders skew younger; families and older crowds ride less |
| `formality` | ordinal | casual / smart_casual / formal | 1 / 2 / 3 | Dressed-up crowds are less likely to ride after the event |
| `exit_pattern` | ordinal | burst / gradual / spread | 1 / 2 / 3 | Shape of the departure peak: one sharp wave, a few hours, or all day |
| `outdoor` | binary | true / false | 0 / 1 | Weather exposure of the crowd (retractable roof counts as indoor) |
| `street_closure` | binary | true / false | 0 / 1 | Closed streets can block docks and reroute riders |

## Design choices

- **Facts and quantities instead of abstract scores.** No "importance 0–5".
  Counts have real units; yes/no questions are more reliable than fine scales.
- **Fixed rubric and fixed examples.** Every level has a written definition. Six
  invented example events (not from our cities) show the format and cover every
  level. No rolling history of earlier answers.
- **Two calls per event.** `size` = attendance, high_stakes, free_public;
  `crowd` = the other five. Rating many attributes in one answer makes later
  ratings follow earlier ones.
- **Pre-event knowledge only.** The prompt gets city, type, venue, start and
  expected end time, and the description. Never attendance or source URLs.
  The model is told not to use what it knows about how the event turned out.
- **Short reasoning first.** Each answer starts with at most 40 words of
  reasoning, then the values.
- **Versioned prompts.** Any change to the wording changes `prompt_version`, so
  answers from different prompt versions are never mixed.

## Variants compared in the pilot (C2)

| Variant | What | Extra features |
|---|---|---|
| V1 | One model, greedy decoding | – |
| V2 | One model, 5 samples at temperature 0.7, median (share for binary) | `__sd`: spread across samples |
| V3 | Three models from three families, greedy, median (share for binary) | `__sd`: disagreement between models |
| V4 | V1 answer → critique by a second model → first model may revise | – |
| V5 | Sentence embedding of the text, PCA to 8 dimensions fitted on the training period | – |

Each variant is judged by (1) consistency (ICC across samples or models),
(2) direction checks (e.g. parades close streets), and finally (3) whether
stage 2 with these features beats the event-flag and hand-made controls.
