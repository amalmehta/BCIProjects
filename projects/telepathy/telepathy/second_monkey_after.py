"""Why is Loco harder than Indy? Looked at after the results in second_monkey.py, so not a prediction.

Loco stops for long stretches. This scores the re-centred decoder (three seeds averaged) on each held-out
day's test block, then again on only the bins inside reaches of 3 s or less, and measures how often the cursor
is nearly still (under 5 mm/s) for both monkeys.

    python -m telepathy.second_monkey_after     writes results/loco/after.json
"""
import json

import numpy as np

from .experiments import Ctx, neural_rc, unlabelled
from .metrics import r2_score

QUICK, STILL = 3.0, 5.0     # seconds, mm/s


def reach_seconds(d):
    """For every bin, how long the reach it belongs to lasted."""
    n = np.diff(np.append(d.trial_starts, d.T))
    return np.repeat(n, n) * 0.02


def still(d):
    return float((np.hypot(*d.Y[d.test].T) < STILL).mean())


def main():
    loco, indy = Ctx("configs/loco.yaml"), Ctx("configs/cpu.yaml")
    cks = [loco.load_model(f"sld_s{s}") for s in range(3)]
    days = {}
    for d in loco.tests:
        a = max(0, d.test.start - 300)
        P = np.mean([neural_rc(c, unlabelled(d)).predict(d.X[a:])[d.test.start - a:] for c in cks], 0)
        Y, q = d.Y[d.test], reach_seconds(d)[d.test] <= QUICK
        days[d.name] = {"r2": float(r2_score(Y, P)), "r2_quick_reaches": float(r2_score(Y[q], P[q])),
                        "quick_share_of_time": float(q.mean()), "still_share_of_time": still(d)}
    mean = {k: float(np.mean([v[k] for v in days.values()])) for k in next(iter(days.values()))}
    res = {"loco": days, "loco_mean": mean, "indy_still_share_of_time": float(np.mean([still(d) for d in indy.tests]))}
    (loco.res / "after.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"loco_mean": mean, "indy_still": res["indy_still_share_of_time"]}, indent=1))


if __name__ == "__main__":
    main()
