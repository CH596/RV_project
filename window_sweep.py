"""
Window sweep: does the length of the training window matter?

Design frozen on 2026-12-27, before any new window was run:
  * rolling 365, 500, 700 and 900 usable rows, plus expanding; the Phase 2 models, test
    days, losses and back-transform are unchanged
  * dummies: model 4 vs model 3 at every window (Diebold-Mariano)
  * window: model 4 at every other window vs model 4 at rolling 700 (Diebold-Mariano)
  * the window does not matter if every MSE is within 5% of rolling 700; it matters if one
    is more than 5% away and significant (two-sided p < 0.05); otherwise inconclusive
    (MSE on log RV decides, QLIKE is reported beside it)

Reads the forecasts saved by phase2_oos.py, so run this first:
    for w in 365 500 700 900; do python3 phase2_oos.py --window $w; done
Then:
    python3 window_sweep.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

import har

DATA = Path(__file__).resolve().parent / "data"
WINDOWS = [365, 500, 700, 900]
REF = "700"
PLAIN, CARRIED = "3 HAR (d, w, m)", "4 HAR (d, w, m) + DoW"
MARGIN, ALPHA = 0.05, 0.05
LOSSES = ["mse_log", "qlike"]

# ---- 1. Forecasts and losses -------------------------------------------------
parts = []
for w in WINDOWS:
    tag = "" if w == 700 else f"_w{w}"
    fc = pd.read_parquet(DATA / f"phase2_forecasts{tag}.parquet")
    parts.append(fc[fc["scheme"] == "rolling"].assign(window=str(w)))
    if w == 700:                    # the expanding fits do not depend on --window
        parts.append(fc[fc["scheme"] == "expanding"].assign(window="expanding"))
fc = pd.concat(parts)
fc["window"] = pd.Categorical(fc["window"], [*map(str, WINDOWS), "expanding"], ordered=True)
fc["mse_log"] = (fc["y"] - fc["yhat"]) ** 2
fc["qlike"] = har.qlike(np.exp(2 * fc["y"]), np.exp(2 * fc["yhat"]) * fc["smear"])

loss = {name: fc.pivot(index="origin", columns=["model", "window"], values=name)
        for name in LOSSES}
for name in LOSSES:                 # same test days, same number, for every model and window
    assert loss[name].notna().all().all()
windows = list(fc["window"].cat.categories)
print(f"{len(loss['mse_log'])} test days, windows: {', '.join(windows)}")

# ---- 2. Losses, all models and windows ---------------------------------------
pd.set_option("display.width", 140)
for name in LOSSES:
    print(f"\n==== mean {name} ====")
    print(loss[name].mean().unstack("window")[windows].round(4).to_string())

# ---- 3. Do the dummies help at every window? ---------------------------------
print("\n==== model 4 (+ DoW) vs model 3 (plain HAR), same window; negative = dummies help ====")
holds = True
for name in LOSSES:
    for w in windows:
        a, b = loss[name][(CARRIED, w)], loss[name][(PLAIN, w)]
        dbar, stat, p, _ = har.dm_test(a, b)
        if name == "mse_log":
            holds &= dbar < 0 and p < ALPHA
        print(f"  {name:8s} {w:>9s}  change {a.mean() / b.mean() - 1:+7.1%}  "
              f"mean d {dbar:+.4f}  DM {stat:+6.2f}  p {p:.3g}")
print(f"Gain holds at every window (MSE): {'yes' if holds else 'NO'}")

# ---- 4. Does the window matter? ----------------------------------------------
print(f"\n==== model 4 at each window vs rolling {REF}; negative = better than {REF} ====")
far, far_significant = False, False
for name in LOSSES:
    ref = loss[name][(CARRIED, REF)]
    for w in windows:
        if w == REF:
            continue
        a = loss[name][(CARRIED, w)]
        change = a.mean() / ref.mean() - 1
        dbar, stat, p, _ = har.dm_test(a, ref)
        if name == "mse_log" and abs(change) > MARGIN:
            far = True
            far_significant |= p < ALPHA
        print(f"  {name:8s} {w:>9s}  change {change:+7.1%}  "
              f"mean d {dbar:+.5f}  DM {stat:+6.2f}  p {p:.3f}")
verdict = ("the window matters" if far_significant else
           "inconclusive" if far else "the window does not matter")
print(f"Verdict (MSE, {MARGIN:.0%} margin): {verdict}")
