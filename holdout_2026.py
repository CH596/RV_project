"""
Holdout: the frozen Phase 2 design on October-December 2026, days nobody had seen when the
design was fixed (2026-10-26). Prediction and pass rule frozen on 2027-01-01, before running.

Passes if model 4 (+ DoW) has lower losses than model 3 (plain HAR) on both MSE of log RV
and QLIKE, rolling 700 window. The Phase 2 numbers themselves do not change.

Run first:
    python3 phase2_oos.py
    python3 phase2_oos.py --data-end 2026-12-31 --test-start 2026-09-30 --test-end 2026-12-30
Then:
    python3 holdout_2026.py
For ETH (a companion check, run after Bitcoin's result was known), add --symbol ETHUSDT to
every command.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import har

parser = argparse.ArgumentParser(description="October-December 2026 holdout.")
parser.add_argument("--symbol", default="BTCUSDT")
ASSET = parser.parse_args().symbol.removesuffix("USDT").lower()
TAG, PREFIX = ("", "") if ASSET == "btc" else (f"_{ASSET}", f"{ASSET}_")

DATA = Path(__file__).resolve().parent / "data"
PLAIN, CARRIED = "3 HAR (d, w, m)", "4 HAR (d, w, m) + DoW"
LOSSES = ["mse_log", "qlike"]

old = pd.read_parquet(DATA / f"phase2_forecasts{TAG}.parquet")
new = pd.read_parquet(DATA / f"phase2_forecasts{TAG}_test20260930_20261230.parquet")
assert old["origin"].max() + pd.Timedelta("1D") == new["origin"].min()    # contiguous, no overlap
periods = {"Oct-Dec 2026": new, "original": old, "pooled": pd.concat([old, new])}
pd.set_option("display.width", 140)

# ---- 1. Losses and the dummies' gain -----------------------------------------
for scheme in ("rolling", "expanding"):
    print(f"\n==== {scheme} window ====")
    for label, fc in periods.items():
        fc = fc[fc["scheme"] == scheme].copy()
        fc["mse_log"] = (fc["y"] - fc["yhat"]) ** 2
        fc["qlike"] = har.qlike(np.exp(2 * fc["y"]), np.exp(2 * fc["yhat"]) * fc["smear"])
        print(f"\n{label}: {fc['origin'].nunique()} days")
        print(fc.groupby("model")[LOSSES].mean().round(4).to_string())
        for name in LOSSES:
            wide = fc.pivot(index="origin", columns="model", values=name)
            dbar, stat, p, lags = har.dm_test(wide[CARRIED], wide[PLAIN])
            change = wide[CARRIED].mean() / wide[PLAIN].mean() - 1
            print(f"  4 vs 3, {name:8s} change {change:+6.1%}  mean d {dbar:+.4f}  "
                  f"DM {stat:+6.2f}  p {p:.2g}  (NW lags {lags})")

# ---- 2. Forecast bias by target weekday, rolling window ----------------------
print("\n==== mean error y - yhat by target weekday, rolling window ====")
bias = {}
for label in ("original", "Oct-Dec 2026"):
    fc = periods[label]
    fc = fc[fc["scheme"] == "rolling"]
    day = (fc["origin"] + pd.Timedelta("1D")).dt.dayofweek
    for m, short in ((PLAIN, "3"), (CARRIED, "4")):
        keep = fc["model"] == m
        bias[f"model {short}, {label}"] = (fc["y"] - fc["yhat"])[keep].groupby(day[keep]).mean()
print(pd.DataFrame(bias).set_axis(har.WEEKDAYS).round(3).to_string())

# ---- 3. Level of volatility and weekly pattern -------------------------------
rv = pd.read_parquet(DATA / f"rv_daily_{PREFIX}tau0_to20261231.parquet")[["rv", "log_rv"]]
samples = {"Jan 2024-Sep 2026": rv["2024-01-02":"2026-09-30"],
           "Jan-Sep 2026": rv["2026-01-01":"2026-09-30"],
           "Oct-Dec 2026": rv["2026-10-01":"2026-12-31"]}
print("\n==== daily volatility ====")
print(pd.DataFrame({k: {"days": len(s), "median RV": s["rv"].median(), "mean log RV": s["log_rv"].mean(),
                        "sd log RV": s["log_rv"].std(), "max RV": s["rv"].max()}
                    for k, s in samples.items()}).round(4).to_string())
print("\nMean log RV by weekday, relative to the period's mean (se: sd / sqrt(n))")
pattern = {}
for k, s in samples.items():
    g = s["log_rv"].groupby(s.index.dayofweek)
    pattern[k] = g.mean() - s["log_rv"].mean()
    pattern[f"se {k}"] = g.std() / np.sqrt(g.size())
print(pd.DataFrame(pattern).set_axis(har.WEEKDAYS).round(3).to_string())
