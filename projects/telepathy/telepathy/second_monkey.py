"""Does re-centring work on a second monkey?

Everything on the project page comes from one monkey, Indy. The same public dataset (Zenodo 583331)
has a second, Loco: ten sessions over 20 days, with its own array in motor cortex. The decoder,
settings and splits are the ones used for Indy (configs/loco.yaml): the first five sessions
calibrate, every later one is held out, and nothing uses a held-out day's labels.

On Indy's 19 held-out days: re-centred decoder R^2 0.64, the same decoder left as trained 0.39,
re-centred Wiener filter 0.35, unsupervised alignment on top 0.02 lower outside the broken days.

Predictions, written before any decoder was trained on Loco. R^2 is the mean over held-out days,
each day the mean of three seeds:

  L1  Re-centring beats leaving the decoder as trained by at least 0.10, and wins on all but at
      most one day. Refuted if the gain is 0.02 or less.
  L2  The re-centred decoder beats the re-centred Wiener filter by at least 0.10, winning on all
      but at most one day. Refuted if the gain is 0.02 or less.
  L3  The re-centred decoder reaches at least 0.50. Refuted under 0.40.
  L4  Unsupervised alignment on top adds less than 0.02. Refuted at 0.02 or more.

    python -m telepathy.data --data-dir ../../data/telepathy_loco --sessions $(python -m telepathy.second_monkey --names)
    python -m telepathy.second_monkey --register
    python -m telepathy.experiments --config configs/loco.yaml --stage prep     (then train, eval)
    python -m telepathy.second_monkey --score    writes results/loco/summary.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "results" / "loco"
FILES = ["telepathy/second_monkey.py", "configs/loco.yaml", "telepathy/data.py", "telepathy/features.py",
         "telepathy/train.py", "telepathy/models.py", "telepathy/linear.py", "telepathy/align.py",
         "telepathy/experiments.py"]
SESSIONS = ("loco_20170210_03", "loco_20170213_02", "loco_20170214_02", "loco_20170215_02", "loco_20170216_02",
            "loco_20170217_02", "loco_20170227_04", "loco_20170228_02", "loco_20170301_05", "loco_20170302_02")
SEEDS = 3


def by_day(cross: dict, method: str) -> np.ndarray:
    """R^2 of each held-out day, averaged over seeds."""
    return np.array([np.mean(v) for v in cross["methods"][method]])


def gain(a: np.ndarray, b: np.ndarray) -> dict:
    """``a`` over ``b``: a win needs 0.10 and all but one day; 0.02 or less is a loss."""
    g, wins = float((a - b).mean()), int((a > b).sum())
    v = "supported" if g >= 0.10 and wins >= len(a) - 1 else "refuted" if g <= 0.02 else "can't tell"
    return {"gain": g, "days_won": wins, "days": len(a), "verdict": v}


def score(cross: dict) -> dict:
    rc, fixed, wiener, aligned = (by_day(cross, m) for m in ("sld_rc", "sld_fixed", "wiener_rc", "sld_aligned"))
    level, extra = float(rc.mean()), float((aligned - rc).mean())
    return {
        "days": cross["days"], "day_index": cross["day_index"],
        "r2_by_day": {m: by_day(cross, m).tolist() for m in cross["methods"]},
        "r2_mean": {m: float(by_day(cross, m).mean()) for m in cross["methods"]},
        "L1": gain(rc, fixed), "L2": gain(rc, wiener),
        "L3": {"r2": level, "verdict": "supported" if level >= 0.50 else "refuted" if level < 0.40 else "can't tell"},
        "L4": {"gain": extra, "verdict": "supported" if extra < 0.02 else "refuted"},
    }


def digest() -> str:
    h = hashlib.sha256()
    for f in FILES:
        h.update((PROJECT / f).read_bytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    for f in ("names", "register", "score"):
        ap.add_argument(f"--{f}", action="store_true")
    a = ap.parse_args()
    note = OUT / "registered.txt"
    if a.names:
        print(*SESSIONS)
    if a.register:
        if (OUT / "prep.json").exists():
            raise SystemExit("decoders already fitted; too late to register")
        OUT.mkdir(parents=True, exist_ok=True)
        note.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {digest()}  {' + '.join(FILES)}\n")
        print(note.read_text())
    if a.score:
        if digest() not in note.read_text():
            raise SystemExit("a file changed after registering")
        prep, cross = (json.loads((OUT / f).read_text()) for f in ("prep.json", "cross_day.json"))
        assert tuple(prep["anchor_days"] + prep["test_days"]) == SESSIONS, "not the ten registered sessions"
        assert all(len(v) == SEEDS for v in cross["methods"]["sld_rc"]) and len(cross["methods"]["sld_rc"]) == 5
        res = score(cross)
        (OUT / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({k: res[k] for k in ("r2_mean", "L1", "L2", "L3", "L4")}, indent=1))


if __name__ == "__main__":
    main()
