"""
The full comparison. Three predictions of the same quantity, in increasing
order of how much they are allowed to learn from the data.

  A  arctan law            0 fitted parameters
  B  constant-rate CTMC    3 fitted parameters per side (lambda, mu, theta)
  C  queue-reactive CTMC   measured rate functions lambda(n), mu(n), c(n)

All three are solved by exactly the same first-passage argument. Only the
rates differ, so any difference in performance isolates the rate assumption.
"""

import numpy as np
import pandas as pd
import pickle

from lob_data import load, next_mid_move, TICKERS
from lob_core import arctan_law_imbalance, solve_exact
from lob_queue_reactive import measure_rates, solve_state_dependent
from lob_empirical import binned_curve

M_GRID = 80


def unit_size(df):
    return df.loc[df["type"].isin([1, 2, 3, 4]), "size"].mean()


def constant_rates(df, unit, spread1=True):
    """
    Per-side, time-weighted, spread-filtered constant rate estimates.

    theta is obtained by regressing the measured cancellation rate c(n) on n
    through the origin, weighted by time spent at n, which is the correct
    way to impose the model's own c(n) = theta*n form on the data.
    """
    R = measure_rates(df, unit, M=M_GRID, spread1=spread1)
    out = {}
    for side in ("bid", "ask"):
        s = R[side]
        w = s["expo"]
        ok = (w > 1.0) & np.isfinite(s["lam"])
        n = s["n"][ok].astype(float)
        lam = float(np.average(s["lam"][ok], weights=w[ok]))
        mu = float(np.average(s["mu"][ok], weights=w[ok]))
        c = s["can"][ok]
        theta = float(np.sum(w[ok] * n * c) / np.sum(w[ok] * n * n))
        out[side] = {"lambda": lam, "mu": mu, "theta": theta,
                     "n_bar": float(np.average(n, weights=w[ok]))}
    out["raw"] = R
    return out


def empirical_curve(df, spread1=True, nbins=13):
    mid = df["mid"].to_numpy()
    nxt = next_mid_move(mid)
    keep = nxt != 0
    if spread1:
        keep &= df["spread_ticks"].to_numpy() <= 1.0001
    S = pd.DataFrame({
        "imb": df["imb"].to_numpy()[keep],
        "bid_q": df["bid_q"].to_numpy()[keep],
        "ask_q": df["ask_q"].to_numpy()[keep],
        "up": (nxt[keep] > 0).astype(np.int8),
    })
    return S, binned_curve(S, nbins=nbins)


def lookup(P, b, a):
    M = P.shape[0]
    bi = np.clip(np.round(b).astype(int), 1, M)
    ai = np.clip(np.round(a).astype(int), 1, M)
    return P[bi - 1, ai - 1]


def analyse(tk, spread1=True):
    df = load(tk)
    unit = unit_size(df)
    cr = constant_rates(df, unit, spread1=spread1)
    S, cur = empirical_curve(df, spread1=spread1)
    if len(S) < 500:
        return None

    # --- B: constant-rate model, symmetrised across the two sides
    lam = 0.5 * (cr["bid"]["lambda"] + cr["ask"]["lambda"])
    mu = 0.5 * (cr["bid"]["mu"] + cr["ask"]["mu"])
    th = 0.5 * (cr["bid"]["theta"] + cr["ask"]["theta"])
    P_const = solve_exact(M_GRID, lam=lam, mu=mu, theta=th, far_field="reflecting")

    # --- C: queue-reactive model with the measured rate functions
    R = cr["raw"]
    P_qr = solve_state_dependent(
        lam_b=R["bid"]["lam"], mu_b=R["bid"]["mu"], can_b=R["bid"]["can"],
        lam_a=R["ask"]["lam"], mu_a=R["ask"]["mu"], can_a=R["ask"]["can"],
        M=M_GRID)

    bu = S["bid_q"].to_numpy() / unit
    au = S["ask_q"].to_numpy() / unit
    pred = {
        "arctan": arctan_law_imbalance(S["imb"].to_numpy()),
        "const": lookup(P_const, bu, au),
        "qreact": lookup(P_qr, bu, au),
    }
    y = S["up"].to_numpy()
    base = np.mean((y - y.mean()) ** 2)

    cur["p_arctan"] = arctan_law_imbalance(cur["imb"].to_numpy())
    cur["p_const"] = lookup(P_const, cur["bid_q"] / unit, cur["ask_q"] / unit)
    cur["p_qreact"] = lookup(P_qr, cur["bid_q"] / unit, cur["ask_q"] / unit)

    w = cur["n"] / cur["n"].sum()
    res = {
        "ticker": tk, "unit": unit, "n_obs": len(S),
        "lam": lam, "mu": mu, "theta": th,
        "n_bar": 0.5 * (cr["bid"]["n_bar"] + cr["ask"]["n_bar"]),
        "price": float(df["mid"].mean() / 1e4),
        "mean_spread": float(df["spread_ticks"].mean()),
        "frac_1tick": float((df["spread_ticks"] <= 1.0001).mean()),
        "curve": cur, "rates": cr, "base_var": base,
    }
    for k, p in pred.items():
        res[f"brier_{k}"] = float(np.mean((y - p) ** 2))
        res[f"r2_{k}"] = float(1 - np.mean((y - p) ** 2) / base)
        res[f"rmse_{k}"] = float(np.sqrt((w * (cur["p_emp"] - cur[f"p_{k}"]) ** 2).sum()))
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    out = {}
    rows = []
    for tk in TICKERS:
        large = tk in ("INTC", "MSFT")
        r = analyse(tk, spread1=large)
        if r is None:
            print(f"{tk}: insufficient data under the spread filter")
            continue
        out[tk] = r
        rows.append({k: r[k] for k in
                     ["ticker", "price", "mean_spread", "frac_1tick", "n_bar", "n_obs",
                      "lam", "mu", "theta",
                      "rmse_arctan", "rmse_const", "rmse_qreact",
                      "r2_arctan", "r2_const", "r2_qreact"]})
    T = pd.DataFrame(rows)
    print(T.to_string(index=False, float_format=lambda x: f"{x:9.4f}"))
    with open("analysis.pkl", "wb") as f:
        pickle.dump(out, f)
    print("\nsaved analysis.pkl")
