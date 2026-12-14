"""
Empirical test of the birth-death model against LOBSTER data.

Three layers, in increasing order of how much the data is allowed to inform
the prediction:

  Layer 0  the arctan law,  p = 1/2 + (2/pi) arctan(I).  ZERO fitted
           parameters. Either it works or it does not.
  Layer 1  the exact CTMC solution using (lambda, mu, theta) estimated from
           the same day's message flow. Three parameters, none of them fitted
           to the thing being predicted.
  Layer 2  diagnostics of the model's own assumptions, to explain any gap.
"""

import numpy as np
import pandas as pd
import pickle
from scipy import stats

from lob_data import load, race_sample, TICKERS
from lob_core import solve_exact, arctan_law_imbalance


# ----------------------------------------------------------------------
# Rate estimation
# ----------------------------------------------------------------------

def estimate_rates(df):
    """
    Estimate lambda, mu, theta for the queue at the best quote.

    The model counts queue length in indivisible units. Real orders have
    heterogeneous sizes, so we take one unit = the mean event size and
    convert every share count into units. Then:

        lambda  = units added by new limit orders, per second
        mu      = units removed by executions, per second
        theta   = units removed by cancellation per second, per unit queued

    If the queue is stationary these must satisfy  lambda = mu + theta * E[n],
    which we report as an internal consistency check that was never imposed.
    """
    T = df["time"].max() - df["time"].min()
    unit = df.loc[df["type"].isin([1, 2, 3, 4]), "size"].mean()

    def flow(types):
        return df.loc[df["type"].isin(types), "size"].sum() / unit / T

    lam = flow([1])
    mu = flow([4])
    cancel_rate = flow([2, 3])

    n_bar = 0.5 * (df["bid_q"].mean() + df["ask_q"].mean()) / unit
    theta = cancel_rate / n_bar

    return {
        "lambda": lam, "mu": mu, "theta": theta,
        "unit": unit, "n_bar": n_bar, "T": T,
        "balance_lhs": lam,                      # should equal ...
        "balance_rhs": mu + theta * n_bar,       # ... this
        "n_star": (lam - mu) / theta if theta > 0 else np.nan,
    }


# ----------------------------------------------------------------------
# Binned empirical curve
# ----------------------------------------------------------------------

def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


def binned_curve(races, nbins=13):
    """Equal-count bins in imbalance, with Wilson intervals."""
    if len(races) < nbins * 10:
        nbins = max(5, len(races) // 30)
    qs = np.linspace(0, 1, nbins + 1)
    edges = np.unique(np.quantile(races["imb"], qs))
    idx = np.clip(np.digitize(races["imb"], edges[1:-1]), 0, len(edges) - 2)

    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        n = int(m.sum())
        if n < 15:
            continue
        k = int(races["up"][m].sum())
        lo, hi = wilson(k, n)
        rows.append({
            "imb": float(races["imb"][m].mean()),
            "p_emp": k / n, "lo": lo, "hi": hi, "n": n,
            "bid_q": float(races["bid_q"][m].mean()),
            "ask_q": float(races["ask_q"][m].mean()),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Model prediction on the exact grid
# ----------------------------------------------------------------------

def model_grid(rates, M=120):
    return solve_exact(M, lam=rates["lambda"], mu=rates["mu"],
                       theta=rates["theta"], far_field="reflecting")


def model_p_up(P, b_units, a_units):
    """Bilinear lookup of p_up(b,a) on the solved grid, clipped to its range."""
    M = P.shape[0]
    b = np.clip(np.asarray(b_units, float), 1.0, M - 1e-9)
    a = np.clip(np.asarray(a_units, float), 1.0, M - 1e-9)
    b0 = np.floor(b).astype(int); a0 = np.floor(a).astype(int)
    b1 = np.minimum(b0 + 1, M); a1 = np.minimum(a0 + 1, M)
    fb = b - b0; fa = a - a0
    g = lambda bb, aa: P[bb - 1, aa - 1]
    return ((1 - fb) * (1 - fa) * g(b0, a0) + fb * (1 - fa) * g(b1, a0)
            + (1 - fb) * fa * g(b0, a1) + fb * fa * g(b1, a1))


# ----------------------------------------------------------------------
# Assumption diagnostics
# ----------------------------------------------------------------------

def diagnostics(df, rates):
    """Test the three load-bearing assumptions of the model."""
    out = {}

    # (1) Are event interarrival times exponential?
    t = np.sort(df["time"].to_numpy())
    dt = np.diff(t)
    dt = dt[dt > 0]
    if len(dt) > 1000:
        sub = np.random.default_rng(0).choice(dt, size=min(50000, len(dt)),
                                              replace=False)
        scale = sub.mean()
        ks = stats.kstest(sub, "expon", args=(0, scale))
        out["interarrival_cv"] = float(sub.std() / sub.mean())  # 1.0 if exponential
        out["interarrival_ks_D"] = float(ks.statistic)
        out["interarrival_ks_p"] = float(ks.pvalue)
        out["n_dt"] = int(len(sub))

    # (2) Is the cancellation rate really proportional to queue length?
    #     Bin by queue size and measure cancellations per second per unit time.
    d = df[df["type"].isin([1, 2, 3, 4])].copy()
    d["q_units"] = np.where(d["dir"] == 1, d["bid_q"], d["ask_q"]) / rates["unit"]
    bins = np.quantile(d["q_units"], np.linspace(0, 1, 11))
    bins = np.unique(bins)
    d["qb"] = np.clip(np.digitize(d["q_units"], bins[1:-1]), 0, len(bins) - 2)
    rows = []
    for b in sorted(d["qb"].unique()):
        m = d["qb"] == b
        sub = d[m]
        if len(sub) < 200:
            continue
        span = sub["time"].max() - sub["time"].min()
        # fraction of this bin's event stream that is a cancellation, scaled by
        # the bin's total event intensity, gives cancellation events per second
        n_can = sub["type"].isin([2, 3]).sum()
        rows.append({"q_units": float(sub["q_units"].mean()),
                     "cancel_frac": float(n_can / len(sub)),
                     "n": int(len(sub))})
    out["cancel_vs_queue"] = pd.DataFrame(rows)

    # (3) Is order flow independent? Sign autocorrelation of executions.
    ex = df[df["type"] == 4]
    if len(ex) > 500:
        s = ex["dir"].to_numpy().astype(float)   # -1 sell limit hit = buy trade
        s = s - s.mean()
        ac = [float(np.corrcoef(s[:-k], s[k:])[0, 1]) for k in range(1, 21)]
        out["trade_sign_acf"] = ac
        out["n_trades"] = int(len(ex))
    return out


# ----------------------------------------------------------------------

def run():
    results = {}
    for tk in TICKERS:
        df = load(tk)
        rates = estimate_rates(df)
        races_all = race_sample(df)

        # the model assumes no price levels exist between the bid and the ask.
        # that is only literally true when the spread is one tick.
        races_1t = races_all[races_all["spread_ticks"] <= 1.0001].reset_index(drop=True)

        entry = {"rates": rates,
                 "n_events": len(df),
                 "mean_spread": float(df["spread_ticks"].mean()),
                 "frac_1tick": float((df["spread_ticks"] <= 1.0001).mean()),
                 "queue_units": rates["n_bar"],
                 "price": float(df["mid"].mean() / 1e4)}

        P = model_grid(rates, M=120)

        for label, R in (("all", races_all), ("spread1", races_1t)):
            if len(R) < 200:
                entry[label] = None
                continue
            R = R.reset_index(drop=True)
            cur = binned_curve(R)
            cur["p_arctan"] = arctan_law_imbalance(cur["imb"].to_numpy())
            cur["p_model"] = model_p_up(P, cur["bid_q"] / rates["unit"],
                                        cur["ask_q"] / rates["unit"])
            w = cur["n"] / cur["n"].sum()
            entry[label] = {
                "curve": cur,
                "n_races": len(R),
                "rmse_arctan": float(np.sqrt((w * (cur.p_emp - cur.p_arctan) ** 2).sum())),
                "rmse_model": float(np.sqrt((w * (cur.p_emp - cur.p_model) ** 2).sum())),
                "brier_arctan": float(np.mean(
                    (R["up"] - arctan_law_imbalance(R["imb"].to_numpy())) ** 2)),
                "brier_model": float(np.mean(
                    (R["up"] - model_p_up(P, R["bid_q"] / rates["unit"],
                                          R["ask_q"] / rates["unit"])) ** 2)),
                "brier_base": float(np.mean((R["up"] - 0.5) ** 2)),
            }

        entry["diag"] = diagnostics(df, rates)
        results[tk] = entry

        r = rates
        print(f"\n=== {tk} ===")
        print(f"  lambda={r['lambda']:.3f}/s  mu={r['mu']:.3f}/s  theta={r['theta']:.4f}/s"
              f"   queue={r['n_bar']:.1f} units")
        print(f"  stationarity check: lambda={r['balance_lhs']:.3f} vs "
              f"mu+theta*n={r['balance_rhs']:.3f}  (ratio {r['balance_lhs']/r['balance_rhs']:.3f})")
        for label in ("all", "spread1"):
            e = entry[label]
            if e is None:
                print(f"  {label:8s}: too few races")
                continue
            print(f"  {label:8s}: n={e['n_races']:6d}  "
                  f"RMSE arctan={e['rmse_arctan']:.4f}  RMSE model={e['rmse_model']:.4f}  "
                  f"Brier {e['brier_base']:.4f}->{e['brier_arctan']:.4f}(arctan)"
                  f"/{e['brier_model']:.4f}(model)")

    with open("results.pkl", "wb") as f:
        pickle.dump(results, f)
    print("\nsaved results.pkl")
    return results


if __name__ == "__main__":
    run()
