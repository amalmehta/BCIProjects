"""Scoring of the second-monkey test, on made-up numbers and on Indy's published ones."""
import json

import pytest
import yaml

from telepathy import second_monkey as sm


def cross(rc, fixed, wiener, aligned, days=5):
    rows = lambda v: [[x] * 3 for x in (v if isinstance(v, list) else [v] * days)]
    return {"days": ["d"] * days, "day_index": list(range(days)),
            "methods": {"sld_rc": rows(rc), "sld_fixed": rows(fixed), "wiener_rc": rows(wiener), "sld_aligned": rows(aligned)}}


def verdicts(*a):
    r = sm.score(cross(*a))
    return [r[k]["verdict"] for k in ("L1", "L2", "L3", "L4")]


def test_verdicts():
    assert verdicts(.6, .4, .3, .6) == ["supported"] * 4
    assert verdicts(.35, .34, .34, .40) == ["refuted"] * 4
    assert verdicts(.45, .40, .40, .45) == ["can't tell"] * 3 + ["supported"]
    # a big average gain that comes from two days only isn't enough
    assert verdicts([.9, .9, .3, .3, .3], [.3, .3, .3, .3, .3], .1, .5)[0] == "can't tell"


def test_same_rules_on_indy():
    """The bars are ones Indy's own results clear."""
    r = sm.score(json.loads((sm.PROJECT / "results" / "cross_day.json").read_text()))
    assert r["L3"]["r2"] == pytest.approx(0.636, abs=0.001)
    assert r["r2_mean"]["wiener_rc"] == pytest.approx(0.353, abs=0.001)
    assert r["L2"]["gain"] > 0.10 and r["L1"]["gain"] > 0.10


def test_settings_match_indys():
    a, b = (yaml.safe_load((sm.PROJECT / "configs" / f"{n}.yaml").read_text()) for n in ("cpu", "loco"))
    changed = {k for k in b if a[k] != b[k]}
    assert changed == {"name", "data_dir", "results_dir", "ablations"}
