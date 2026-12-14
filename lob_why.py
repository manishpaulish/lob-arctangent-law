"""
Why the arctan law works where it works, and why the refinement fails.

Two measurements:

(1) DRIFT.  v(n) = lambda(n) - mu(n) - c(n) is the expected net growth of the
    queue per second at length n. The arctan law's precondition is not
    literally lambda = mu; it is that the queue has no drift in the region
    where it actually lives. We overlay v(n) on the occupancy density of n.

(2) SUFFICIENCY.  The birth-death model assumes the queue length n is a
    sufficient statistic: given n, the future is independent of the past. We
    test this by splitting observations at the SAME n according to whether the
    queue was rising or falling immediately beforehand, and comparing the
    probability that the price then moves against that queue. If n were
    sufficient these two numbers would coincide.
"""

import numpy as np
import pandas as pd
import pickle

from lob_data import load, next_mid_move, TICKERS
from lob_analysis import unit_size
from lob_queue_reactive import measure_rates


def drift_profile(df, unit, M=60, spread1=True):
    R = measure_rates(df, unit, M=M, spread1=spread1)
    out = {}
    for side in ("bid", "ask"):
        s = R[side]
        v = s["lam"] - s["mu"] - s["can"]
        occ = s["expo"] / max(s["expo"].sum(), 1e-9)
        out[side] = pd.DataFrame({"n": s["n"], "drift": v, "occ": occ,
                                  "expo": s["expo"], "lam": s["lam"],
                                  "mu": s["mu"], "can": s["can"]})
    return out


def sufficiency_test(df, unit, spread1=True, lookback=10, nbins=6):
    """
    At matched queue length, does recent history still predict the outcome?

    For the bid queue we ask: what is P(the next mid move is DOWN), which is
    the event that this queue loses the race. We condition on the queue length
    now, and additionally on the sign of its change over the previous
    `lookback` events. Under the model the second conditioning is irrelevant.
    """
    d = df
    if spread1:
        d = d[d["spread_ticks"] <= 1.0001]
    d = d.reset_index(drop=True)
    if len(d) < 5000:
        return None

    mid = d["mid"].to_numpy()
    nxt = next_mid_move(mid)
    rows = []
    for side, col, bad_move in (("bid", "bid_q", -1), ("ask", "ask_q", +1)):
        q = d[col].to_numpy() / unit
        prev = np.concatenate([np.full(lookback, np.nan), q[:-lookback]])
        trend = q - prev
        ok = np.isfinite(trend) & (nxt != 0) & (trend != 0)
        qq, tt, yy = q[ok], trend[ok], (nxt[ok] == bad_move).astype(float)

        edges = np.quantile(qq, np.linspace(0, 1, nbins + 1))
        edges = np.unique(edges)
        b = np.clip(np.digitize(qq, edges[1:-1]), 0, len(edges) - 2)
        for i in range(len(edges) - 1):
            m = b == i
            if m.sum() < 500:
                continue
            up, dn = m & (tt > 0), m & (tt < 0)
            if up.sum() < 200 or dn.sum() < 200:
                continue
            p_up_trend = yy[up].mean()
            p_dn_trend = yy[dn].mean()
            se = np.sqrt(p_up_trend * (1 - p_up_trend) / up.sum()
                         + p_dn_trend * (1 - p_dn_trend) / dn.sum())
            rows.append({
                "side": side, "n_mid": float(qq[m].mean()),
                "p_lose_rising": p_up_trend, "p_lose_falling": p_dn_trend,
                "gap": p_dn_trend - p_up_trend, "se": se,
                "z": (p_dn_trend - p_up_trend) / se if se > 0 else np.nan,
                "n_rising": int(up.sum()), "n_falling": int(dn.sum()),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    store = {}
    for tk in TICKERS:
        df = load(tk)
        u = unit_size(df)
        large = tk in ("INTC", "MSFT")
        dp = drift_profile(df, u, M=60, spread1=large)
        st = sufficiency_test(df, u, spread1=large)
        store[tk] = {"drift": dp, "suff": st, "unit": u}

        if large:
            b = dp["bid"]
            m = b["expo"] > 20
            cum = b.loc[m, "occ"].cumsum() / b.loc[m, "occ"].sum()
            lo = b.loc[m, "n"][cum.searchsorted(0.1) if False else (cum >= 0.10).idxmax()]
            hi = b.loc[m, "n"][(cum >= 0.90).idxmax()]
            core = b[(b["n"] >= lo) & (b["n"] <= hi) & m]
            wdrift = np.average(core["drift"], weights=core["expo"])
            print(f"\n=== {tk} ===  unit={u:.0f} shares")
            print(f"  central 80% of the occupancy distribution: n in [{lo}, {hi}]")
            print(f"  time-weighted mean drift over that range : {wdrift:+.4f} units/s")
            print(f"  mean |lambda| over that range            : "
                  f"{np.average(core['lam'], weights=core['expo']):.3f} units/s")
        if st is not None:
            print(f"  sufficiency test ({tk}):")
            print(st.to_string(index=False, float_format=lambda x: f"{x:8.4f}"))

    with open("why.pkl", "wb") as f:
        pickle.dump(store, f)
    print("\nsaved why.pkl")
