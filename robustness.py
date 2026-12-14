"""
Robustness of the headline result to the two most obvious attacks.

Attack 1: "your observations are event-sampled, so they are heavily
           autocorrelated and your Wilson intervals are far too narrow."
  Answer: a moving-block bootstrap, which preserves serial dependence within
  blocks, gives an honest interval on R^2. The point estimate is unaffected by
  autocorrelation; only its uncertainty is.

Attack 2: "event-time sampling over-weights busy periods, which is where the
           signal lives, so the result is an artefact of the sampling clock."
  Answer: resample the book on a fixed wall-clock grid instead and redo it.
"""

import numpy as np
import pandas as pd
from lob_data import load, next_mid_move
from lob_core import arctan_law_imbalance

rng = np.random.default_rng(20260914)


def r2(y, p):
    return 1 - np.mean((y - p) ** 2) / np.mean((y - y.mean()) ** 2)


def block_bootstrap_r2(y, p, block=2000, reps=400):
    n = len(y)
    nb = int(np.ceil(n / block))
    starts_pool = n - block
    out = np.empty(reps)
    for r in range(reps):
        idx = np.concatenate([np.arange(s, s + block)
                              for s in rng.integers(0, starts_pool, nb)])[:n]
        out[r] = r2(y[idx], p[idx])
    return out


print(f"{'ticker':<6} {'clock':<12} {'n':>9} {'R2 (%)':>9} "
      f"{'block-bootstrap 95% CI':>26}")
print("-" * 68)

for tk in ("INTC", "MSFT", "AAPL"):
    df = load(tk)
    large = tk in ("INTC", "MSFT")

    # ---- event clock (as used in the report)
    mid = df["mid"].to_numpy()
    nxt = next_mid_move(mid)
    keep = nxt != 0
    if large:
        keep &= df["spread_ticks"].to_numpy() <= 1.0001
    y = (nxt[keep] > 0).astype(float)
    p = arctan_law_imbalance(df["imb"].to_numpy()[keep])
    boot = block_bootstrap_r2(y, p)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{tk:<6} {'event':<12} {len(y):>9,} {100*r2(y,p):>9.2f} "
          f"   [{100*lo:>7.2f}, {100*hi:>7.2f}]")

    # ---- wall-clock grid: one observation per second, last state in that second
    d = df[keep].copy()
    sec = np.floor(d["time"].to_numpy()).astype(int)
    last = pd.DataFrame({"sec": sec, "i": np.arange(len(d))}).groupby("sec")["i"].last()
    j = last.to_numpy()
    y2 = (nxt[keep] > 0).astype(float)[j]
    p2 = arctan_law_imbalance(d["imb"].to_numpy()[j])
    boot2 = block_bootstrap_r2(y2, p2, block=max(50, len(y2) // 100))
    lo2, hi2 = np.percentile(boot2, [2.5, 97.5])
    print(f"{'':<6} {'1-second':<12} {len(y2):>9,} {100*r2(y2,p2):>9.2f} "
          f"   [{100*lo2:>7.2f}, {100*hi2:>7.2f}]")
