"""
Independent verification pass.

Every numeric claim made in report.tex is recomputed here from the saved
results and checked. Anything that disagrees is printed as a FAIL.
"""

import pickle
import numpy as np
import pandas as pd

A = pickle.load(open("analysis.pkl", "rb"))
W = pickle.load(open("why.pkl", "rb"))
T = pickle.load(open("theory.pkl", "rb"))

fails, checks = [], 0


def chk(label, got, want, tol=5e-3):
    global checks
    checks += 1
    ok = abs(got - want) <= tol
    if not ok:
        fails.append(f"{label}: report says {want}, code gives {got:.6g}")
    print(f"  {'ok ' if ok else 'FAIL'}  {label:<52} report={want:<10} code={got:.6g}")


print("\n[1] sample size")
tot = sum(A[t]["n_obs"] for t in A)
chk("total observations", tot, 679445, tol=0)
for t in ("INTC", "MSFT", "AMZN", "AAPL", "GOOG"):
    print(f"        {t}: {A[t]['n_obs']:,}")

print("\n[2] R-squared of the parameter-free law (%)")
for t, want in [("INTC", 10.6), ("MSFT", 12.2), ("AMZN", -17.5),
                ("AAPL", -28.9), ("GOOG", -22.1)]:
    chk(f"R^2 arctan {t}", 100 * A[t]["r2_arctan"], want, tol=0.06)

print("\n[3] R-squared of the two refinements (%)")
for t, want in [("INTC", -0.2), ("MSFT", 0.3)]:
    chk(f"R^2 constant-rate {t}", 100 * A[t]["r2_const"], want, tol=0.06)
for t, want in [("INTC", -88.2), ("MSFT", -62.6)]:
    chk(f"R^2 measured-rates {t}", 100 * A[t]["r2_qreact"], want, tol=0.06)

print("\n[4] RMSE of the binned curves")
for t, w in [("INTC", 0.076), ("MSFT", 0.080), ("AMZN", 0.230),
             ("AAPL", 0.272), ("GOOG", 0.247)]:
    chk(f"RMSE arctan {t}", A[t]["rmse_arctan"], w, tol=6e-4)
for t, w in [("INTC", 0.182), ("MSFT", 0.192)]:
    chk(f"RMSE const {t}", A[t]["rmse_const"], w, tol=6e-4)
for t, w in [("INTC", 0.507), ("MSFT", 0.447)]:
    chk(f"RMSE measured {t}", A[t]["rmse_qreact"], w, tol=6e-4)

print("\n[5] cross-section table")
want = {"INTC": (27.04, 1.31, 69.4, 28.6), "MSFT": (30.55, 1.34, 66.4, 19.6),
        "AMZN": (222.79, 13.66, 1.2, 1.9), "AAPL": (583.30, 15.34, 0.6, 1.7),
        "GOOG": (570.62, 29.31, 0.1, 2.0)}
for t, (pr, sp, f1, q) in want.items():
    chk(f"{t} price", A[t]["price"], pr, tol=0.01)
    chk(f"{t} mean spread (ticks)", A[t]["mean_spread"], sp, tol=0.01)
    chk(f"{t} spread=1 (% of time)", 100 * A[t]["frac_1tick"], f1, tol=0.06)
    chk(f"{t} queue depth (units)", A[t]["n_bar"], q, tol=0.06)
    chk(f"{t} tick in bp of price", 1e4 * 0.01 / A[t]["price"],
        {"INTC": 3.70, "MSFT": 3.27, "AMZN": 0.45,
         "AAPL": 0.17, "GOOG": 0.18}[t], tol=0.006)

print("\n[6] INTC constant-rate estimates and implied equilibrium")
chk("INTC lambda", A["INTC"]["lam"], 2.37, tol=0.006)
chk("INTC mu", A["INTC"]["mu"], 0.087, tol=6e-4)
chk("INTC theta", A["INTC"]["theta"], 0.060, tol=6e-4)
nstar = (A["INTC"]["lam"] - A["INTC"]["mu"]) / A["INTC"]["theta"]
chk("INTC n* = (lam-mu)/theta", nstar, 38, tol=0.6)
chk("INTC lambda/mu ratio", A["INTC"]["lam"] / A["INTC"]["mu"], 27, tol=0.6)
pc = A["INTC"]["curve"]["p_const"]
chk("INTC constant-rate prediction (flat)", float(pc.mean()), 0.527, tol=6e-4)
print(f"        constant-rate spread across all bins: "
      f"{float(pc.max() - pc.min()):.2e}  (i.e. flat)")

print("\n[7] drift: gross flow versus net drift over the middle 80%")
for t, wdrift, wlam, wlo, whi in [("INTC", 0.092, 2.16, 11, 56),
                                  ("MSFT", 0.090, 2.06, 7, 31)]:
    b = W[t]["drift"]["bid"]
    m = b["expo"] > 15
    occ = b["occ"][m].to_numpy(); nn = b["n"][m].to_numpy()
    cum = np.cumsum(occ) / occ.sum()
    lo, hi = nn[np.searchsorted(cum, 0.10)], nn[np.searchsorted(cum, 0.90)]
    core = b[(b["n"] >= lo) & (b["n"] <= hi) & m]
    dr = np.average(core["drift"], weights=core["expo"])
    lm = np.average(core["lam"], weights=core["expo"])
    chk(f"{t} central-80% lower edge", lo, wlo, tol=0)
    chk(f"{t} central-80% upper edge", hi, whi, tol=0)
    chk(f"{t} mean net drift (units/s)", dr, wdrift, tol=6e-4)
    chk(f"{t} mean lambda (units/s)", lm, wlam, tol=0.006)
    chk(f"{t} drift as % of flow", 100 * dr / lm, 4.3, tol=0.06)

print("\n[8] sufficiency test: gaps and z-scores")
for t, gmin, gmax, zmin, zmax in [("INTC", 7.5, 11.9, 14.3, 22.5),
                                  ("MSFT", 3.5, 11.5, 6.6, 22.0)]:
    s = W[t]["suff"]
    s = s[s["side"] == "bid"]
    chk(f"{t} min gap (pct pts)", 100 * s["gap"].min(), gmin, tol=0.06)
    chk(f"{t} max gap (pct pts)", 100 * s["gap"].max(), gmax, tol=0.06)
    chk(f"{t} min z", s["z"].min(), zmin, tol=0.06)
    chk(f"{t} max z", s["z"].max(), zmax, tol=0.06)

print("\n[9] Monte Carlo validation table")
for m in T["mc"]:
    lab = f"({m['b']},{m['a']})"
    dev = abs(m["mc"] - m["exact"]) / m["se"]
    print(f"  {'ok ' if dev < 3 else 'FAIL'}  {lab:<8} MC={m['mc']:.5f} "
          f"exact={m['exact']:.5f} law={m['arctan']:.5f}  |MC-exact|={dev:.2f} s.e.")
    checks += 1
    if dev >= 3:
        fails.append(f"MC {lab} deviates {dev:.1f} s.e. from exact")

print("\n[10] the two claims quoted verbatim in the text")
cu = A["INTC"]["curve"]
i = int(np.argmin(np.abs(cu["imb"].to_numpy() + 0.047)))
chk("INTC law at I=-0.047", float(cu["p_arctan"].iloc[i]), 0.470, tol=6e-4)
chk("INTC data at I=-0.047", float(cu["p_emp"].iloc[i]), 0.478, tol=6e-4)

R = pickle.load(open("results.pkl", "rb"))["INTC"]
cancel = R["diag"] if False else None
print("\n[11] event mix for INTC (cancellation share of posted limit orders)")
from lob_data import load
df = load("INTC")
ev = df["type"].value_counts()
share = (ev.get(2, 0) + ev.get(3, 0)) / ev.get(1, 1)
chk("share of limit orders cancelled", 100 * share, 84, tol=0.6)

print("\n" + "=" * 72)
if fails:
    print(f"{len(fails)} of {checks} checks FAILED:")
    for f in fails:
        print("   -", f)
else:
    print(f"all {checks} numeric claims in report.tex verified against the code")
print("=" * 72)
