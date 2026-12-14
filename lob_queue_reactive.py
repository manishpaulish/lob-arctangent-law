"""
State-dependent (queue-reactive) rate estimation and first-passage solution.

The constant-rate model assumes the arrival rate of limit orders, the
execution rate and the per-unit cancellation rate do not depend on how long
the queue already is. That assumption is testable directly: bin the book by
current queue length, measure how long the book spends in each bin, and
count the events that occur out of each bin.

    lambda(n) = units of new limit orders per second while the queue is at n
    mu(n)     = units executed per second while the queue is at n
    c(n)      = units cancelled per second while the queue is at n
                (the constant-rate model insists c(n) = theta * n exactly)

Feeding the measured functions back into the same first-passage machinery
keeps every piece of stochastic-process theory intact and changes only the
rates, which isolates the assumption being tested.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def measure_rates(df, unit, M=80, spread1=True):
    """
    Time-weighted state-dependent rates for the bid and ask queues.

    Row i of the data reports the book state after event i, so the book sits
    in that state until event i+1. Event i+1 is therefore attributed to the
    state recorded at row i, and the exposure time of that state is the gap
    between the two timestamps. This is the standard likelihood decomposition
    for a Markov jump process: rate = events out of a state / time in it.
    """
    d = df
    if spread1:
        d = d[d["spread_ticks"] <= 1.0001]
    d = d.reset_index(drop=True)

    t = d["time"].to_numpy()
    typ = d["type"].to_numpy()
    dirn = d["dir"].to_numpy()
    size = d["size"].to_numpy() / unit
    bq = d["bid_q"].to_numpy() / unit
    aq = d["ask_q"].to_numpy() / unit

    dt = np.diff(t)
    ok = dt > 0
    # break the series wherever the spread filter removed a chunk of time
    ok &= dt < 5.0

    out = {}
    for side, q, sgn in (("bid", bq, 1), ("ask", aq, -1)):
        state = np.clip(np.round(q[:-1]).astype(int), 0, M)
        expo = np.bincount(state[ok], weights=dt[ok], minlength=M + 1)

        ev_state = state                      # state before event i+1
        ev_type = typ[1:]
        ev_dir = dirn[1:]
        ev_size = size[1:]
        on_side = (ev_dir == sgn) & ok

        def acc(mask):
            return np.bincount(ev_state[mask], weights=ev_size[mask], minlength=M + 1)

        lam = acc(on_side & (ev_type == 1))
        mu = acc(on_side & (ev_type == 4))
        can = acc(on_side & np.isin(ev_type, [2, 3]))

        with np.errstate(divide="ignore", invalid="ignore"):
            out[side] = {
                "n": np.arange(M + 1),
                "expo": expo,
                "lam": np.where(expo > 0, lam / expo, np.nan),
                "mu": np.where(expo > 0, mu / expo, np.nan),
                "can": np.where(expo > 0, can / expo, np.nan),
            }
    return out


def _fill(arr, M):
    """Forward/backward fill nan rates so the solver has a value everywhere."""
    a = np.array(arr[:M + 1], dtype=float)
    idx = np.flatnonzero(np.isfinite(a))
    if idx.size == 0:
        return np.zeros(M + 1)
    a[:idx[0]] = a[idx[0]]
    a[idx[-1] + 1:] = a[idx[-1]]
    bad = ~np.isfinite(a)
    a[bad] = np.interp(np.flatnonzero(bad), idx, a[idx])
    return a


def solve_state_dependent(lam_b, mu_b, can_b, lam_a, mu_a, can_a, M, floor=1e-4):
    """
    p_up(b,a) with arbitrary state-dependent birth rates lam_*(n) and death
    rates mu_*(n) + can_*(n), on b,a in {1..M}, absorbing at either axis.

    Each rate function is gap-filled independently BEFORE the death rates are
    summed. Filling after summing would silently turn an unobserved state into
    a zero death rate, which closes that region of the chain off from
    absorption entirely and makes the generator singular. A small floor on the
    death rate guarantees the absorbing boundary stays reachable from every
    state, which is what makes the linear system well posed.
    """
    lam_b = _fill(lam_b, M); dth_b = np.maximum(_fill(mu_b, M) + _fill(can_b, M), floor)
    lam_a = _fill(lam_a, M); dth_a = np.maximum(_fill(mu_a, M) + _fill(can_a, M), floor)

    N = M * M
    B, A = np.meshgrid(np.arange(1, M + 1), np.arange(1, M + 1), indexing="ij")
    B = B.ravel(); A = A.ravel()
    k = np.arange(N)

    lb = lam_b[B]; db = dth_b[B]
    la = lam_a[A]; da = dth_a[A]
    lb = np.where(B == M, 0.0, lb)      # reflecting cap
    la = np.where(A == M, 0.0, la)
    R = lb + db + la + da
    R[R == 0] = 1.0

    rows = [k]; cols = [k]; vals = [R.copy()]
    rhs = np.zeros(N)

    def idx(b, a):
        return (b - 1) * M + (a - 1)

    m = B < M
    rows.append(k[m]); cols.append(idx(B[m] + 1, A[m])); vals.append(-lb[m])
    m = A < M
    rows.append(k[m]); cols.append(idx(B[m], A[m] + 1)); vals.append(-la[m])
    m = B > 1
    rows.append(k[m]); cols.append(idx(B[m] - 1, A[m])); vals.append(-db[m])
    m = A > 1
    rows.append(k[m]); cols.append(idx(B[m], A[m] - 1)); vals.append(-da[m])

    np.add.at(rhs, k[A == 1], da[A == 1] * 1.0)     # ask empties -> price up

    Amat = sp.csr_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))),
                         shape=(N, N))
    p = spla.spsolve(Amat, rhs)
    return p.reshape(M, M)
