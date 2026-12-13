"""Tests that need no GPU or network (they use MockBackend).

Run from the project folder:  python -m pytest -q tests
Set EVENTS_DIR to the folder with the three event CSVs to run the
end-to-end tests on real event rows; otherwise those tests use synthetic rows.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eventfeat import aggregate, prompts, reliability, runner, sanity, sampling
from eventfeat.backends import MockBackend, merge_system_into_user
from eventfeat.parsing import extract_json_object, parse_answer, parse_critique, validate
from eventfeat.schema import DEFAULT_GROUPS, FEATURE_BY_NAME, FEATURES

ALL = [f.name for f in FEATURES]


# ----------------------------------------------------------------- schema
def test_groups_cover_every_feature_once():
    names = [n for g in DEFAULT_GROUPS.values() for n in g]
    assert sorted(names) == sorted(ALL)


def test_encoding():
    assert FEATURE_BY_NAME["expected_attendance"].encode(0) == 0.0
    assert math.isclose(FEATURE_BY_NAME["expected_attendance"].encode(20000), math.log1p(20000))
    assert FEATURE_BY_NAME["formality"].encode("formal") == 3.0
    assert FEATURE_BY_NAME["outdoor"].encode(True) == 1.0
    assert math.isnan(FEATURE_BY_NAME["outdoor"].encode(None))


# ----------------------------------------------------------------- prompts
def test_examples_hold_every_feature_with_valid_values():
    for ex in prompts.EXAMPLES:
        vals, errs = validate(ex["answer"], ALL)
        assert errs == [], errs


def test_system_prompt_mentions_only_group_fields():
    for g, fields in DEFAULT_GROUPS.items():
        sp = prompts.system_prompt(fields)
        for n in ALL:
            assert (f'"{n}"' in sp) == (n in fields), (g, n)


def test_render_event_and_masking():
    row = dict(city="Toronto", category="sports", subcategory="NBA", venue="Scotiabank Arena",
               location_type="venue", start_time="2024-11-02 19:30",
               expected_end_time="2024-11-02 21:45", home_team="Toronto Raptors",
               away_team="Sacramento Kings", attendance=float("nan"), source_url="http://x",
               text="NBA regular-season game: Sacramento Kings at Toronto Raptors.")
    s = prompts.render_event(row)
    assert "Starts: Saturday, November 2, 2024, 7:30 PM (local time)" in s
    assert "Expected end: Saturday, November 2, 2024, 9:45 PM" in s
    assert "http" not in s and "attendance" not in s.lower()
    assert "Venue capacity: about 19,800 seats for basketball and concerts" in s
    assert "Venue capacity" not in prompts.render_event(row, venue_facts=False)
    row2 = dict(row, venue="Rogers Centre", subcategory="pop")
    assert "up to about 55,000 for a full-stadium concert" in prompts.render_event(row2)
    assert "Venue capacity" not in prompts.render_event(dict(row, venue="Toronto streets"))
    m = prompts.render_event(row, mask_teams=True)
    assert "Raptors" not in m and "Kings" not in m and "the visiting team at the home team" in m


def test_prompt_version_is_stable_and_sensitive():
    v1 = prompts.prompt_version()
    assert v1 == prompts.prompt_version()
    other = {"a": ["expected_attendance"], "b": [n for n in ALL if n != "expected_attendance"]}
    assert prompts.prompt_version(other) != v1


def test_merge_system():
    conv = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    assert merge_system_into_user(conv) == [{"role": "user", "content": "S\n\nU"}]


# ----------------------------------------------------------------- parsing
@pytest.mark.parametrize("text", [
    '{"a": 1}', 'Sure! ```json\n{"a": 1}\n```', 'x {"a": 1} y {"b": 2}',
    '{"a": "}{"}',
])
def test_extract_json_object(text):
    assert json.loads(extract_json_object(text)) is not None


def test_extract_json_object_skips_think_block():
    t = '<think>maybe {"a": 0}?</think>\n{"a": 1}'
    assert json.loads(extract_json_object(t)) == {"a": 1}


def test_hf_loader_falls_back_to_multimodal_class():
    from types import SimpleNamespace
    from eventfeat.backends import load_hf_model

    class Refuses:
        @staticmethod
        def from_pretrained(mid, **kw):
            raise ValueError("Unrecognized configuration class Qwen3_5Config")

    class Accepts:
        @staticmethod
        def from_pretrained(mid, **kw):
            return ("model", mid, kw)

    tf = SimpleNamespace(AutoModelForCausalLM=Refuses, AutoModelForMultimodalLM=Accepts)
    model, cls = load_hf_model(tf, "Qwen/Qwen3.5-9B", {"device_map": "auto"})
    assert cls == "AutoModelForMultimodalLM" and model[1] == "Qwen/Qwen3.5-9B"
    with pytest.raises(RuntimeError):
        load_hf_model(SimpleNamespace(AutoModelForCausalLM=Refuses), "x", {})


def test_extract_json_object_none():
    assert extract_json_object("no json here") is None
    assert extract_json_object('{"a": 1') is None


SIZE = DEFAULT_GROUPS["size"]
CROWD = DEFAULT_GROUPS["crowd"]


@pytest.mark.parametrize("att,expected", [
    (45000, 45000), (45000.4, 45000), ("45,000", 45000), ("about 45000 people", 45000),
    ("45k", 45000), ("1.2 million", 1200000), ("40000-50000", 45000), ("40,000 to 50,000", 45000),
    ("45000 max", 45000),
])
def test_count_parsing(att, expected):
    vals, errs = validate({"expected_attendance": att, "high_stakes": False, "free_public": True}, SIZE)
    assert errs == [] and vals["expected_attendance"] == expected


@pytest.mark.parametrize("att", [-5, True, "many", 10_000_000, float("inf")])
def test_count_rejects(att):
    vals, errs = validate({"expected_attendance": att, "high_stakes": False, "free_public": True}, SIZE)
    assert errs and "expected_attendance" not in vals


@pytest.mark.parametrize("label,expected", [
    ("smart casual", "smart_casual"), ("Smart-Casual", "smart_casual"), ("casual", "casual"),
    ("casual (everyday clothes)", "casual"), (3, "formal"), ("FORMAL", "formal"),
])
def test_ordinal_parsing(label, expected):
    obj = {"audience_age": "mixed", "formality": label, "exit_pattern": "burst",
           "outdoor": "yes", "street_closure": 0}
    vals, errs = validate(obj, CROWD)
    assert errs == [] and vals["formality"] == expected
    assert vals["outdoor"] is True and vals["street_closure"] is False


@pytest.mark.parametrize("label", ["somewhat casual", "dressy", 4, True, None])
def test_ordinal_rejects(label):
    obj = {"audience_age": "mixed", "formality": label, "exit_pattern": "burst",
           "outdoor": True, "street_closure": False}
    vals, errs = validate(obj, CROWD)
    assert errs and "formality" not in vals


def test_parse_answer_python_literals_and_trailing_comma():
    raw = "{'reasoning': 'x'}"  # single quotes are not fixed on purpose
    v, e, r = parse_answer(raw, SIZE)
    assert e
    raw = '{"reasoning": "ok", "expected_attendance": 100, "high_stakes": True, "free_public": False,}'
    v, e, r = parse_answer(raw, SIZE)
    assert e == [] and v["high_stakes"] is True and r == "ok"


def test_parse_critique_drops_unusable_issues():
    raw = json.dumps({"issues": [
        {"field": "high_stakes", "suggested": True, "reason": "playoff"},
        {"field": "not_a_field", "suggested": 1, "reason": "x"},
        {"field": "expected_attendance", "suggested": "lots", "reason": "x"},
    ]})
    issues, err = parse_critique(raw, SIZE)
    assert err is None and issues == [{"field": "high_stakes", "suggested": True, "reason": "playoff"}]
    assert parse_critique('{"x": 1}', SIZE)[1] is not None


# ----------------------------------------------------------------- reliability
def test_icc_matches_shrout_fleiss_1979():
    # Table 2 of Shrout & Fleiss (1979): ICC(1,1) = .17, ICC(2,1) = .29
    x = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]])
    r = reliability.icc(x)
    assert round(r["icc1"], 2) == 0.17 and round(r["icc_a1"], 2) == 0.29


def test_icc_perfect_and_degenerate():
    x = np.array([[1, 1], [2, 2], [3, 3.0]])
    r = reliability.icc(x)
    assert math.isclose(r["icc1"], 1.0) and math.isclose(r["icc_a1"], 1.0)
    assert math.isnan(reliability.icc(np.ones((5, 3)))["icc1"])   # no variance


# ----------------------------------------------------------------- cache
def test_cache_survives_cut_line(tmp_path):
    c = runner.Cache(tmp_path / "c.jsonl")
    c.add_many([{"key": "a", "v": 1}, {"key": "b", "v": 2}])
    with open(tmp_path / "c.jsonl", "a") as fh:
        fh.write('{"key": "c", "v"')        # simulated crash mid-write
    c2 = runner.Cache(tmp_path / "c.jsonl")
    assert len(c2) == 2 and c2.bad_lines == 1


# ----------------------------------------------------------------- end to end
def _events():
    d = os.environ.get("EVENTS_DIR")
    if d:
        files = sorted(Path(d).glob("*.csv"))
        ev = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        return sampling.pilot_sample(ev)
    rows = []
    for i, (cat, sub, venue, loc, txt) in enumerate([
        ("sports", "MLB", "Yankee Stadium", "venue", "MLB regular-season game at Yankee Stadium"),
        ("sports", "NBA", "Madison Square Garden", "venue", "NBA regular-season game"),
        ("concert", "music", "History", "venue", "Concert at History, The Beaches, Toronto: Band"),
        ("concert", "music", "Rogers Centre", "venue", "Concert at Rogers Centre: Taylor Swift, The Eras Tour"),
        ("parade", "parade", "Toronto streets", "route", "Santa Claus Parade along Bloor"),
        ("convention", "auto show", "McCormick Place", "venue", "Chicago Auto Show, Day 2 of 10"),
    ] * 4):
        rows.append(dict(event_id=f"E{i:03d}", city="Toronto", category=cat, subcategory=sub,
                         title=txt, venue=venue, location_type=loc, start_time="2024-06-01 19:00",
                         expected_end_time="2024-06-01 22:00", stage="regular" if cat == "sports" else None,
                         text=txt + f" #{i}"))
    return pd.DataFrame(rows)


class _FakeAPIError(Exception):
    def __init__(self, status):
        super().__init__(f"status {status}")
        self.status_code = status


class _FakeOpenAIClient:
    """Stands in for openai.OpenAI: answers like MockBackend, fails on request."""

    def __init__(self, fail_first=0, always_fail_events=()):
        import threading
        from types import SimpleNamespace as NS

        self.NS = NS
        self.lock = threading.Lock()
        self.fail_first = fail_first
        self.always_fail = set(always_fail_events)
        self.kwargs = []
        self.mock = MockBackend("api", seed=5, error_rate=0.0)
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        NS = self.NS
        with self.lock:
            self.kwargs.append(kw)
            if self.fail_first > 0:
                self.fail_first -= 1
                raise _FakeAPIError(429)
        if any(e in kw["messages"][1]["content"] for e in self.always_fail):
            raise _FakeAPIError(500)
        text = self.mock._complete(kw["messages"], 0.0, 0)
        usage = NS(prompt_tokens=1000, completion_tokens=60, total_tokens=1100)  # 40 thinking
        return NS(choices=[NS(message=NS(content=text))], usage=usage)


def test_api_backend_retries_throttle_and_failed_calls_not_cached(tmp_path):
    import time as _t
    from eventfeat.backends import OpenAICompatBackend

    ev = _events().head(6)
    bad = ev.iloc[0]["text"][:40]
    client = _FakeOpenAIClient(fail_first=3, always_fail_events=[bad])
    api = OpenAICompatBackend("fake-gemini", client=client, fixed_temperature=1.0,
                              reasoning_effort="minimal", min_max_tokens=2048, rpm=1200,
                              max_retries=3, backoff=0.001, max_workers=3)
    cache = runner.Cache(tmp_path / "c.jsonl")
    t0 = _t.monotonic()
    s = runner.run_answers(api, ev, cache, tag="api_default")
    elapsed = _t.monotonic() - t0
    # the event whose calls always fail: 2 groups, not cached, counted
    assert s["api_errors"] == 2 and len(cache) == 2 * len(ev) - 2
    assert api.usage["failed"] == 2 and api.usage["calls"] == 2 * len(ev) - 2
    kw = client.kwargs[-1]
    assert kw["temperature"] == 1.0 and kw["reasoning_effort"] == "minimal" and kw["max_tokens"] == 2048
    assert "seed" in kw
    n_requests = len(client.kwargs)
    assert elapsed >= (n_requests - 1) * 0.05 * 0.9          # 1200 rpm = one request per 0.05 s
    # thinking tokens (total - prompt > completion) are billed as output
    assert math.isclose(api.cost(1.0, 10.0), (api.usage["prompt_tokens"] * 1.0 + 100 * api.usage["calls"] * 10.0) / 1e6)
    # next run after the API recovers: only the failed event is called again
    client.always_fail.clear()
    before = len(client.kwargs)
    s2 = runner.run_answers(api, ev, cache, tag="api_default")
    assert s2["api_errors"] == 0 and s2["skipped_cached"] == 2 * (len(ev) - 1)
    assert len(client.kwargs) - before == 2 and len(cache) == 2 * len(ev)
    # 404-type errors are not retried
    client.always_fail.add(bad)
    client.create_orig = client.create
    def create_404(**kw):
        client.kwargs.append(kw)
        raise _FakeAPIError(404)
    client.chat.completions.create = create_404
    api2 = OpenAICompatBackend("other", client=client, max_retries=5, backoff=0.001)
    out = api2.chat([[{"role": "user", "content": "x"}]])
    assert out == [[None]] and api2.usage["failed"] == 1 and "404" in api2.last_error


def test_report_with_extra_model(tmp_path):
    from eventfeat import report
    from eventfeat.backends import OpenAICompatBackend

    ev = _events()
    cache = runner.Cache(tmp_path / "c.jsonl")
    a = MockBackend("mock-a", seed=1)
    runner.run_answers(a, ev, cache, tag="greedy")
    runner.run_answers(a, ev, cache, tag="sample", temperature=0.7, n=3, seed=1)
    g = OpenAICompatBackend("fake-gemini", client=_FakeOpenAIClient(), fixed_temperature=1.0)
    runner.run_answers(g, ev, cache, tag="api_default")
    runner.run_answers(g, ev, cache, tag="api_default_sample", temperature=1.0, n=3, seed=1)
    summ = report.build_report(cache, ev, [a.name], tmp_path / "r",
                               extra_models=[("fake-gemini", "api_default")])
    assert {"V1_mock-a", "V2_samples", "V1_fake-gemini", "V2_samples_fake-gemini"} <= set(summ["variants"])
    ag = pd.read_csv(tmp_path / "r" / "agreement_with_extra_models.csv")
    assert (ag.k_raters == 2).all() and (ag.n_items == len(ev)).all()
    assert (tmp_path / "r" / "reliability_samples_fake-gemini.csv").exists()


def test_end_to_end_with_mocks(tmp_path):
    ev = _events()
    cache = runner.Cache(tmp_path / "cache.jsonl")
    a, b, c = (MockBackend(n, seed=s) for n, s in (("mock-a", 1), ("mock-b", 2), ("mock-c", 3)))
    s1 = runner.run_answers(a, ev, cache, tag="greedy")
    assert s1["calls_events"] == 2 * len(ev)
    calls = a.calls
    s1b = runner.run_answers(a, ev, cache, tag="greedy")          # resume: nothing to do
    assert a.calls == calls and s1b["calls_events"] == 0
    runner.run_answers(a, ev, cache, tag="sample", temperature=0.7, n=5, seed=11)
    runner.run_answers(b, ev, cache, tag="greedy")
    runner.run_answers(c, ev, cache, tag="greedy")
    runner.run_critique(b, ev, cache, author_model=a.name)
    rs = runner.run_revise(a, ev, cache, critic_model=b.name)
    assert rs["missing_inputs"] == 0

    recs = aggregate.records_frame(cache, prompts.prompt_version())
    assert len(recs) == len(cache)
    answers = recs[recs.stage == "answer"]
    assert answers["valid"].all(), answers.loc[~answers["valid"], "errors"].head()
    assert (answers["n_repairs"] > 0).any()                     # repair path was used

    long = aggregate.long_values(recs)
    v1 = aggregate.single(long, a.name)
    v2 = aggregate.over_samples(long, a.name)
    v3 = aggregate.over_models(long, [a.name, b.name, c.name])
    v4 = aggregate.revised(long, a.name, b.name)
    for t in (v1, v2, v3, v4):
        assert len(t) == len(ev)
        assert all(n in t.columns for n in ALL)
    assert (v2["expected_attendance__n"] == 5).all() and (v3["outdoor__n"] == 3).all()
    assert v3["outdoor"].between(0, 1).all()

    samp = long[(long.model == a.name) & (long.tag == "sample")]
    rt = reliability.reliability_table(samp, by="sample")
    assert set(rt.feature) == set(ALL) and (rt.k_raters == 5).all()
    mt = reliability.reliability_table(long[(long.tag == "greedy") & (long.stage == "answer")], by="model")
    assert (mt.k_raters == 3).all()
    vs = reliability.validity_summary(recs)
    assert vs["total"].sum() == len(recs)
    rv = reliability.revision_summary(recs)
    assert len(rv) == 1 and rv["answers"].iloc[0] == 2 * len(ev)

    chk = sanity.run_checks(ev, v1)
    assert set(chk.result) <= {"pass", "FAIL", "skipped"}

    from eventfeat import report
    runner.run_answers(a, ev[ev.category == "sports"], cache, tag="greedy_masked", mask_teams=True)
    summ = report.build_report(cache, ev, [a.name, b.name, c.name], tmp_path / "report")
    lk = pd.read_csv(tmp_path / "report" / "leakage_named_vs_masked.csv")
    assert (lk.k_raters == 2).all() and (lk.n_items == (ev.category == "sports").sum()).all()
    assert set(summ["variants"]) == {"V1_mock-a", "V1_mock-b", "V1_mock-c", "V2_samples",
                                     "V3_panel", "V4_critique_revise"}
    for f in ("validity.csv", "reliability_samples.csv", "agreement_models.csv",
              "revision_summary.csv", "sanity_checks.csv", "author_answers_readable.csv"):
        assert (tmp_path / "report" / f).exists(), f
