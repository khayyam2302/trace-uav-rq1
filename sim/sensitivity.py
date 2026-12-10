"""Sensitivity analysis for the TRACE-UAV launch-region module.

Experiments (100 incidents per cell unless stated):
  S1  waypoint quadrature size M in {16, 36, 64, 144, 256}, clean evidence
  S2  prior strength kappa in {0.5, 1, 2, 4, 8} (pseudo-counts scaled, means fixed),
      random corruption 25% and one forged GNSS log
  S3  GNSS / radar noise scale sigma in {0.5, 1, 2, 4} km, random corruption 25%

Usage: python3 sensitivity.py OUTDIR
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_sim as T  # noqa: E402


def one(args):
    seed, exp, level, cfg = args
    # configure module globals inside the worker
    T.M_WP = cfg.get("M", 144)
    T.SIG_GNSS = cfg.get("sig", 1.0)
    T.SIG_RADAR = cfg.get("sig", 1.0)
    kappa = cfg.get("kappa", 1.0)
    pri = {k: (kappa * a, kappa * b) for k, (a, b) in T.PRIORS.items()}
    rng = np.random.default_rng(seed)
    tr = T.make_truth(rng)
    force = ("gnss", "osint", "eco") if exp == "deception" else ()
    ev = T.gen_evidence(tr, rng, force=force)
    if exp == "random":
        for k in list(ev):
            if rng.random() < level:
                T.corrupt_random(ev, k, rng)
    else:
        decoy = T.make_decoy(tr, rng)
        for k in ["gnss", "osint", "eco"][:level]:
            T.forge(ev, k, decoy, rng)
    keys = [k for k in T.SRC if k in ev]
    pm = np.full(T.NM, 0.1)
    pm[tr["m"]] = 0.8
    logpm = np.log(pm)
    W_obs = tr["W"] + 3.6 * rng.standard_normal(2)
    wp = T.waypoint_set(rng)
    LL, logq = T.loglik_arrays(ev, W_obs, wp, [c["V"] for c in T.CLASSES])
    out = dict(seed=seed, exp=exp, level=level, cfg=cfg, m=tr["m"])
    p, r, g = T.fuse(LL, logq, logpm, keys, "trace", priors=pri)
    out["trace"] = T.evaluate(p, tr, np.random.default_rng(seed + 7))
    p, _, _ = T.fuse(LL, logq, logpm, keys, "naive")
    out["naive"] = T.evaluate(p, tr, np.random.default_rng(seed + 7))
    return out


def main():
    out = sys.argv[1]
    n = 100
    jobs = []
    for M in [16, 36, 64, 144, 256]:
        jobs += [(500000 + i, "random", 0.0, dict(exp="S1", M=M)) for i in range(n)]
    for kap in [0.5, 1, 2, 4, 8]:
        jobs += [(600000 + i, "random", 0.25, dict(exp="S2", kappa=kap)) for i in range(n)]
        jobs += [(700000 + i, "deception", 1, dict(exp="S2", kappa=kap)) for i in range(n)]
    for sig in [0.5, 1.0, 2.0, 4.0]:
        jobs += [(800000 + i, "random", 0.25, dict(exp="S3", sig=sig)) for i in range(n)]
    t0 = time.time()
    with Pool(4) as pool:
        res = pool.map(one, jobs, chunksize=1)
    with open(os.path.join(out, "sensitivity.json"), "w") as f:
        json.dump(dict(n_per_cell=n, runtime_s=time.time() - t0, trials=res), f)
    print("done", len(res), round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
