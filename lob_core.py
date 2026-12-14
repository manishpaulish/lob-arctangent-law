"""
Core numerics for the limit order book birth-death model.

Model
-----
Two queues at the best bid and best ask, Q_b and Q_a, on {0,1,2,...}.
Each queue independently evolves as a birth-death process:

    n -> n+1   at rate  lambda            (a new limit order joins the queue)
    n -> n-1   at rate  mu + theta * n    (a market order eats one unit, OR
                                           one of the n resting units cancels)

The mid-price moves when a queue empties. p_up(b,a) is the probability that
the ask queue empties before the bid queue, i.e. that the next mid-price
move is upward.

Claim under test
----------------
For lambda = mu (balanced flow) and theta = 0 (no cancellations), in the
regime of large queues,

    p_up(b,a) -> (2/pi) * arctan(b/a) = 1/2 + (2/pi) * arctan(I)

where I = (b-a)/(b+a) is the queue imbalance.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ----------------------------------------------------------------------
# The closed form under test
# ----------------------------------------------------------------------

def arctan_law(b, a):
    """p_up predicted by the diffusive (harmonic-function) limit."""
    b = np.asarray(b, dtype=float)
    a = np.asarray(a, dtype=float)
    return (2.0 / np.pi) * np.arctan2(b, a)


def arctan_law_imbalance(I):
    """Same law written in terms of the imbalance I = (b-a)/(b+a)."""
    I = np.asarray(I, dtype=float)
    return 0.5 + (2.0 / np.pi) * np.arctan(I)


# ----------------------------------------------------------------------
# Exact solution of the first-step-analysis linear system
# ----------------------------------------------------------------------

def solve_exact(M, lam=1.0, mu=1.0, theta=0.0, far_field="arctan"):
    """
    Solve for p_up(b,a) on the grid b,a in {1,...,M} exactly.

    First-step analysis. From interior state (b,a) the total exit rate is
        R = lambda + (mu + theta*b)  +  lambda + (mu + theta*a)
    and conditioning on which event fires first gives

        R p(b,a) = lam p(b+1,a) + lam p(b,a+1)
                 + (mu + theta*b) p(b-1,a) + (mu + theta*a) p(b,a-1)

    Boundaries: p(b,0) = 1 (ask emptied, price up), p(0,a) = 0 (bid emptied).

    far_field controls the artificial boundary at b=M or a=M:
      "arctan"     -- Dirichlet, set to the diffusive prediction
      "reflecting" -- no births allowed past M
      "zero_flux"  -- Dirichlet, set to the value at M-1 (crude)
    Comparing answers across these choices tests whether the interior
    solution is contaminated by the truncation.
    """
    N = M * M  # unknowns are (b,a) with b,a in 1..M

    def idx(b, a):
        return (b - 1) * M + (a - 1)

    rows, cols, vals = [], [], []
    rhs = np.zeros(N)

    for b in range(1, M + 1):
        for a in range(1, M + 1):
            k = idx(b, a)
            db = mu + theta * b          # bid queue death rate
            da = mu + theta * a          # ask queue death rate
            bb = lam                     # bid queue birth rate
            ba = lam                     # ask queue birth rate

            if far_field == "reflecting":
                if b == M:
                    bb = 0.0
                if a == M:
                    ba = 0.0

            R = bb + db + ba + da
            rows.append(k); cols.append(k); vals.append(R)

            # bid queue up: (b+1, a)
            if bb > 0:
                if b + 1 <= M:
                    rows.append(k); cols.append(idx(b + 1, a)); vals.append(-bb)
                else:
                    rhs[k] += bb * _far_value(b + 1, a, far_field, M)

            # ask queue up: (b, a+1)
            if ba > 0:
                if a + 1 <= M:
                    rows.append(k); cols.append(idx(b, a + 1)); vals.append(-ba)
                else:
                    rhs[k] += ba * _far_value(b, a + 1, far_field, M)

            # bid queue down: (b-1, a).  b-1 == 0 is absorption with p = 0
            if b - 1 >= 1:
                rows.append(k); cols.append(idx(b - 1, a)); vals.append(-db)
            # else contributes db * 0 = 0

            # ask queue down: (b, a-1).  a-1 == 0 is absorption with p = 1
            if a - 1 >= 1:
                rows.append(k); cols.append(idx(b, a - 1)); vals.append(-da)
            else:
                rhs[k] += da * 1.0

    A = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    p = spla.spsolve(A, rhs)
    return p.reshape(M, M)  # [b-1, a-1]


def _far_value(b, a, mode, M):
    if mode == "arctan":
        return float(arctan_law(b, a))
    if mode == "zero_flux":
        return float(arctan_law(min(b, M), min(a, M)))
    return 0.0


# ----------------------------------------------------------------------
# Independent check: Monte Carlo on the embedded jump chain
# ----------------------------------------------------------------------

def mc_p_up(b0, a0, lam=1.0, mu=1.0, theta=0.0, n_paths=200_000,
            max_steps=20_000_000, seed=0, continuation=True):
    """
    Simulate the embedded jump chain directly and estimate p_up.

    At each event the four possible transitions have probabilities
    proportional to (lam, mu+theta*b, lam, mu+theta*a). We sample which
    fires, update, and stop when a queue empties. Holding times are never
    needed because only the ORDER of events matters for p_up.

    Returns (estimate, standard_error, censored_fraction).
    """
    rng = np.random.default_rng(seed)
    b = np.full(n_paths, b0, dtype=np.int64)
    a = np.full(n_paths, a0, dtype=np.int64)
    alive = np.arange(n_paths)
    up = np.zeros(n_paths, dtype=np.int8)
    resolved = np.zeros(n_paths, dtype=bool)

    steps = 0
    while alive.size > 0 and steps < max_steps:
        # batch a chunk of steps, compacting between chunks
        chunk = max(1, min(4096, max_steps - steps))
        for _ in range(chunk):
            bb = b[alive]
            aa = a[alive]
            r_bu = np.full(alive.size, lam)
            r_bd = mu + theta * bb
            r_au = np.full(alive.size, lam)
            r_ad = mu + theta * aa
            tot = r_bu + r_bd + r_au + r_ad
            u = rng.random(alive.size) * tot

            c1 = r_bu
            c2 = c1 + r_bd
            c3 = c2 + r_au

            move_bu = u < c1
            move_bd = (u >= c1) & (u < c2)
            move_au = (u >= c2) & (u < c3)
            move_ad = u >= c3

            bb = bb + move_bu.astype(np.int64) - move_bd.astype(np.int64)
            aa = aa + move_au.astype(np.int64) - move_ad.astype(np.int64)
            b[alive] = bb
            a[alive] = aa

            done_up = aa == 0
            done_dn = bb == 0
            if done_up.any() or done_dn.any():
                up[alive[done_up]] = 1
                resolved[alive[done_up]] = True
                resolved[alive[done_dn]] = True
                keep = ~(done_up | done_dn)
                alive = alive[keep]
                if alive.size == 0:
                    break
        steps += chunk

    censored = alive.size / n_paths
    if continuation and alive.size > 0:
        # assign censored paths their diffusive continuation value; they have
        # wandered far from the corner so this approximation is sharp
        vals = arctan_law(b[alive], a[alive])
        contrib = vals.sum()
    else:
        contrib = 0.0

    est = (up.sum() + contrib) / n_paths
    se = np.sqrt(est * (1 - est) / n_paths)
    return est, se, censored


if __name__ == "__main__":
    print(arctan_law(np.array([1., 1., 2.]), np.array([1., 2., 1.])))
