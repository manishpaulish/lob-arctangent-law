"""Precompute the theory-side numbers used in the validation figure and table."""

import numpy as np
import pickle
from lob_core import solve_exact, arctan_law, arctan_law_imbalance, mc_p_up

M = 400
print("solving the exact system on a 400x400 grid ...")
P = solve_exact(M, lam=1.0, mu=1.0, theta=0.0, far_field="arctan")

# (a) p_up against imbalance at several queue totals
totals = [4, 10, 30, 100]
curves = {}
for S in totals:
    bs, ps, imbs = [], [], []
    for b in range(1, S):
        a = S - b
        if a < 1:
            continue
        bs.append(b); ps.append(P[b - 1, a - 1])
        imbs.append((b - a) / (b + a))
    curves[S] = (np.array(imbs), np.array(ps))

# (b) how the lattice answer converges on the diffusive law
scales = np.array([2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128])
err = []
for s in scales:
    e = 0.0
    cnt = 0
    for (rb, ra) in [(1, 1), (2, 1), (1, 2), (3, 1), (1, 3), (3, 2), (2, 3)]:
        b = int(round(s * rb)); a = int(round(s * ra))
        if b < 1 or a < 1 or b > M or a > M:
            continue
        e += abs(P[b - 1, a - 1] - float(arctan_law(b, a)))
        cnt += 1
    err.append(e / cnt)
err = np.array(err)

# (c) independent Monte Carlo confirmation at a handful of states
print("running Monte Carlo confirmation ...")
mc = []
for (b, a) in [(5, 5), (10, 5), (8, 24), (20, 10), (30, 10)]:
    est, se, cens = mc_p_up(b, a, 1.0, 1.0, 0.0, n_paths=300_000,
                            max_steps=400_000, seed=7)
    mc.append({"b": b, "a": a, "mc": est, "se": se, "cens": cens,
               "exact": float(P[b - 1, a - 1]),
               "arctan": float(arctan_law(b, a))})
    print(f"  ({b},{a}) mc={est:.5f}+/-{se:.5f} exact={P[b-1,a-1]:.5f} "
          f"arctan={float(arctan_law(b,a)):.5f} censored={cens:.5f}")

# (d) what cancellations do to the law
theta_curves = {}
for th in [0.0, 0.02, 0.05, 0.15]:
    Q = solve_exact(120, lam=1.0, mu=1.0, theta=th, far_field="reflecting")
    S = 60
    imbs, ps = [], []
    for b in range(2, S - 1):
        a = S - b
        imbs.append((b - a) / (b + a)); ps.append(Q[b - 1, a - 1])
    theta_curves[th] = (np.array(imbs), np.array(ps))

with open("theory.pkl", "wb") as f:
    pickle.dump({"P": P, "curves": curves, "scales": scales, "err": err,
                 "mc": mc, "theta_curves": theta_curves}, f)
print("saved theory.pkl")
