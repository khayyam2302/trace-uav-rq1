"""Case study for Fig. 2: coherent two-source deception (GNSS + OSINT).

Usage: python3 case_study.py OUTDIR
"""
import json
import os
import sys
from itertools import combinations
from math import factorial

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_sim as T  # noqa: E402


def build(seed):
    rng = np.random.default_rng(seed)
    tr = T.make_truth(rng)
    ev = T.gen_evidence(tr, rng, force=("gnss", "osint", "radar", "heading", "range", "eco"))
    decoy = T.make_decoy(tr, rng)
    for k in ["gnss", "osint"]:
        T.forge(ev, k, decoy, rng)
    keys = [k for k in T.SRC if k in ev]
    pm = np.full(T.NM, 0.1)
    pm[tr["m"]] = 0.8
    logpm = np.log(pm)
    W_obs = tr["W"] + 3.6 * rng.standard_normal(2)
    wp = T.waypoint_set(rng)
    LL, logq = T.loglik_arrays(ev, W_obs, wp, [c["V"] for c in T.CLASSES])
    return tr, ev, decoy, keys, logpm, W_obs, wp, LL, logq


def find_case(out):
    for seed in range(5000, 5400):
        tr, ev, decoy, keys, logpm, W_obs, wp, LL, logq = build(seed)
        if tr["m"] != 1:
            continue
        p_tr, r, _ = T.fuse(LL, logq, logpm, keys, "trace")
        p_nv, _, _ = T.fuse(LL, logq, logpm, keys, "naive")
        tc = T.cell_of(tr["lx"], tr["ly"])
        if T.hpd(p_tr)[tc] and not T.hpd(p_nv)[tc]:
            return seed
    raise RuntimeError("no case found")


def main():
    out = sys.argv[1]
    seed = find_case(out)
    tr, ev, decoy, keys, logpm, W_obs, wp, LL, logq = build(seed)
    G = len(T.XS)
    single = {}
    for k in keys:
        p, _, _ = T.fuse(LL, logq, logpm, [k], "naive")
        single[k] = p.reshape(G, G)
    p_tr, r_post, gam = T.fuse(LL, logq, logpm, keys, "trace")
    p_nv, _, _ = T.fuse(LL, logq, logpm, keys, "naive")

    # posterior trajectory samples (weights over class, waypoint, cell)
    a = np.array([T.PRIORS[k][0] for k in keys], float)
    b = np.array([T.PRIORS[k][1] for k in keys], float)
    tot = logpm[:, None, None] + 0.0
    for i, k in enumerate(keys):
        tot = tot + np.logaddexp(np.log(r_post[i]) + LL[k], np.log1p(-r_post[i]) + logq[k])
    w = np.exp(tot - tot.max()).ravel()
    w /= w.sum()
    rng = np.random.default_rng(1)
    idx = rng.choice(w.size, size=60, p=w)
    trajs = []
    for ix in idx:
        m, j, c = np.unravel_index(ix, (T.NM, T.M_WP, T.NC))
        lx, ly = T.CX[c], T.CY[c]
        g = T.path_geometry(lx, ly, wp[0][j], wp[1][j], T.CLASSES[m]["V"], W_obs)
        trajs.append(dict(m=int(m), pts=[[float(lx), float(ly)], [float(g["wx"]), float(g["wy"])], [0.0, 0.0]]))

    # exact Shapley values of log10 LR for A_true (20 km disk around truth)
    A = T.disk(tr["lx"], tr["ly"])
    p0 = A.sum() / T.NC

    def v(S):
        if not S:
            return 0.0
        p, _, _ = T.fuse(LL, logq, logpm, list(S), "trace")
        P = np.clip(p[A].sum(), 1e-12, 1 - 1e-12)
        return float(np.log10((P / (1 - P)) / (p0 / (1 - p0))))

    cache = {}
    n = len(keys)
    for size in range(n + 1):
        for S in combinations(keys, size):
            cache[frozenset(S)] = v([k for k in keys if k in S])
    phi = {}
    for k in keys:
        others = [x for x in keys if x != k]
        s = 0.0
        for size in range(n):
            for S in combinations(others, size):
                wgt = factorial(size) * factorial(n - size - 1) / factorial(n)
                s += wgt * (cache[frozenset(S) | {k}] - cache[frozenset(S)])
        phi[k] = s
    p_naive_A = float(p_nv[A].sum())
    res = dict(seed=seed, truth=[tr["lx"], tr["ly"]], m=tr["m"], decoy=list(map(float, decoy)),
               keys=keys, r_prior=[float(a[i] / (a[i] + b[i])) for i in range(n)],
               r_post=list(map(float, r_post)), phi=phi, v_full=cache[frozenset(keys)],
               p_trace_A=float(p_tr[A].sum()), p_naive_A=p_naive_A,
               area90_trace=float(T.hpd(p_tr).sum() * T.CELL ** 2),
               area90_naive=float(T.hpd(p_nv).sum() * T.CELL ** 2),
               radar=ev["radar"][1].tolist(), osint=ev["osint"].tolist(),
               gnss=ev["gnss"].tolist(), heading=ev["heading"], trajs=trajs)
    np.savez_compressed(os.path.join(out, "case_maps.npz"), p_tr=p_tr.reshape(G, G),
                        p_nv=p_nv.reshape(G, G), **{"s_" + k: v_ for k, v_ in single.items()})
    with open(os.path.join(out, "case.json"), "w") as f:
        json.dump(res, f)
    print(json.dumps({k: res[k] for k in ["seed", "keys", "r_prior", "r_post", "phi", "v_full",
                                           "p_trace_A", "p_naive_A", "area90_trace", "area90_naive"]}, indent=1))


if __name__ == "__main__":
    main()
