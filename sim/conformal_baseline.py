"""Split-conformal learned baseline (gradient-boosted regressor).

Trains on simulated incidents with random corruption only (the adversary's
strategy is unknown at training time), calibrates a 90% disk radius on a
held-out set, and evaluates on the exact incidents of the main run.

Usage: python3 conformal_baseline.py RESULTS_JSON OUTDIR
"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_sim as T  # noqa: E402


def regen(seed, exp, level):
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
    W_obs = tr["W"] + 3.6 * rng.standard_normal(2)
    return tr, ev, W_obs


def features(ev, W_obs, m_id):
    nan = np.nan
    f = []
    f += list(ev["gnss"]) if "gnss" in ev else [nan, nan]
    if "radar" in ev:
        ts, pts = ev["radar"]
        f += list(ts) + list(pts.ravel())
    else:
        f += [nan] * 9
    f += [ev.get("range", nan)]
    if "heading" in ev:
        f += [np.cos(ev["heading"]), np.sin(ev["heading"])]
    else:
        f += [nan, nan]
    if "osint" in ev:
        o = ev["osint"]
        f += list(o.mean(0)) + [len(o)]
    else:
        f += [nan, nan, 0]
    oh = [0.0] * T.N_ECO
    if "eco" in ev:
        oh[ev["eco"]] = 1.0
    f += oh + [1.0 if "eco" in ev else 0.0]
    f += list(W_obs)
    f += [1.0 if m_id == i else 0.0 for i in range(T.NM)]
    return f


def build(seeds, levels, rng):
    X, Y = [], []
    for s in seeds:
        lv = levels[rng.integers(len(levels))]
        tr, ev, W = regen(s, "random", lv)
        X.append(features(ev, W, tr["m"]))
        Y.append([tr["lx"], tr["ly"]])
    return np.array(X, float), np.array(Y, float)


def main():
    res_path, out = sys.argv[1:3]
    rng = np.random.default_rng(42)
    levels = [0.0, 0.1, 0.25, 0.4]
    Xtr, Ytr = build(range(2_000_000, 2_004_000), levels, rng)
    Xca, Yca = build(range(3_000_000, 3_001_000), levels, rng)
    mx = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0).fit(Xtr, Ytr[:, 0])
    my = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0).fit(Xtr, Ytr[:, 1])
    err = np.hypot(mx.predict(Xca) - Yca[:, 0], my.predict(Xca) - Yca[:, 1])
    n = len(err)
    q = float(np.quantile(err, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher"))
    trials = json.load(open(res_path))["trials"]
    rows = []
    for t in trials:
        tr, ev, W = regen(t["seed"], t["exp"], t["level"])
        x = np.array([features(ev, W, tr["m"])], float)
        px, py = mx.predict(x)[0], my.predict(x)[0]
        e = float(np.hypot(px - tr["lx"], py - tr["ly"]))
        rows.append(dict(seed=t["seed"], exp=t["exp"], level=t["level"], cov90=bool(e <= q),
                         area90=float(np.pi * q * q), err_km=e))
    with open(os.path.join(out, "conformal.json"), "w") as f:
        json.dump(dict(radius_km=q, n_train=len(Xtr), n_cal=n, rows=rows), f)
    print("radius", round(q, 1), "km")
    for e, lv in [("random", 0.0), ("random", 0.25), ("random", 0.4), ("deception", 1), ("deception", 2)]:
        S = [r for r in rows if r["exp"] == e and r["level"] == lv]
        print(e, lv, round(np.mean([r["cov90"] for r in S]), 3), round(np.median([r["err_km"] for r in S]), 1))


if __name__ == "__main__":
    main()
