"""Summary numbers for the real-flight tier and the conformal step.

Usage: python3 make_real_summary.py REVISION_DIR OUT.json
REVISION_DIR holds real_detour.json, real_direct.json, real_detour_tf.json,
calib.json and results_with_scores.json.
"""
import json
import sys

import numpy as np

D = sys.argv[1]
CONDS = ["no_log", "log_intact", "forged_log", "random25"]
METHODS = ["trace", "flat", "fixed", "naive", "murphy"]


def cllr(lt, lf):
    lt = np.clip(np.array(lt), 1e-300, 1e300)
    lf = np.clip(np.array(lf), 1e-300, 1e300)
    return float(0.5 * (np.mean(np.log2(1 + 1 / lt)) + np.mean(np.log2(1 + lf))))


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(c - h), float(c + h)]


out = {}
V = {k: json.load(open(f"{D}/real_{k}.json")) for k in ["detour", "direct", "detour_tf"]}
inc = V["detour"]["incidents"]
LEV = V["detour"]["meta"]["levels"]
tort = np.array([x["tort"] for x in inc])
out["desc"] = dict(n=len(inc), n_files=V["detour"]["meta"]["n_files"],
                   n_vtol=sum(x["mav"] == "VTOL Standard" for x in inc),
                   n_fw=sum(x["mav"] == "Fixed Wing" for x in inc),
                   d_km_q=list(np.quantile([x["d_km"] for x in inc], [0, .25, .5, .75, 1])),
                   tort_q=list(np.quantile(tort, [.25, .5, .75])),
                   n_direct=int((tort <= 2).sum()),
                   V_kmh_median=float(np.median([x["V_kmh"] for x in inc])))

# main table: detour model, all methods
tab = {}
for c in CONDS:
    for m in METHODS:
        E = [x["res"][c][m] for x in inc]
        k = sum(e["cov90"] for e in E)
        tab[f"{c}|{m}"] = dict(cov=k / len(E), ci=wilson(k, len(E)),
                               area_pct=float(np.median([e["area90_cells"] for e in E]) / 64.0),
                               err_rel=float(np.median([e["err_rel"] for e in E])),
                               cllr=cllr([e["lr_true"] for e in E], [e["lr_false"] for e in E]))
out["table"] = tab

# ablation: route model, TRACE only, all and direct-route subset
abl = {}
for k, R in V.items():
    I = R["incidents"]
    for lab, sel in [("all", np.ones(len(I), bool)), ("direct", tort <= 2), ("indirect", tort > 2)]:
        for c in CONDS:
            E = [x["res"][c]["trace"] for x, s in zip(I, sel) if s]
            abl[f"{k}|{lab}|{c}"] = dict(n=len(E), cov=float(np.mean([e["cov90"] for e in E])),
                                         area_pct=float(np.median([e["area90_cells"] for e in E]) / 64.0),
                                         cllr=cllr([e["lr_true"] for e in E], [e["lr_false"] for e in E]))
out["ablation"] = abl

# conformal: simulation calibration (exclusive score), applied to simulation and real
cal = json.load(open(f"{D}/calib.json"))["trials"]
res = json.load(open(f"{D}/results_with_scores.json"))["trials"]


def sx(e):
    return e["hpd_mass"] - np.exp(e["logscore"])


def qhat(s, a=0.1):
    s = np.sort(s)
    k = int(np.ceil((len(s) + 1) * (1 - a)))
    return float(s[min(k, len(s)) - 1])


q = qhat([sx(t["trace"]) for t in cal])
conf = dict(q_sim=q, n_cal=len(cal), sim={}, real_simq={}, real_split={})
for exp, lev in [("random", 0.0), ("random", 0.1), ("random", 0.25), ("random", 0.4),
                 ("deception", 1), ("deception", 2), ("deception", 3)]:
    S = [t["trace"] for t in res if t["exp"] == exp and t["level"] == lev]
    conf["sim"][f"{exp}{lev}"] = dict(cov_raw=float(np.mean([e["cov90"] for e in S])),
                                      cov=float(np.mean([sx(e) <= q for e in S])),
                                      area_raw=float(np.median([e["area90"] for e in S])),
                                      area=float(np.median([np.interp(q, LEV, e["area_lv"]) for e in S])))
R_ = [t["trace"] for t in res if t["exp"] == "random"]
conf["sim_random_pooled"] = dict(cov=float(np.mean([sx(e) <= q for e in R_])),
                                 ci=wilson(sum(sx(e) <= q for e in R_), len(R_)))
for c in CONDS:
    E = [x["res"][c]["trace"] for x in inc]
    conf["real_simq"][c] = dict(cov=float(np.mean([e["hpd_mass"] <= q for e in E])),
                                area_pct=float(np.median([np.interp(q, LEV, e["area_lv_cells"]) for e in E]) / 64))
rng = np.random.default_rng(1)
n = len(inc)
acc = {c: ([], [], [], []) for c in CONDS}
qs = []
for rep in range(500):
    p = rng.permutation(n)
    ca, te = p[: n // 2], p[n // 2:]
    sc = [inc[i]["res"][c]["trace"]["hpd_mass"] for i in ca for c in ["no_log", "log_intact", "random25"]]
    qq = qhat(sc)
    qs.append(qq)
    for c in CONDS:
        E = [inc[i]["res"][c]["trace"] for i in te]
        acc[c][0].append(np.mean([e["hpd_mass"] <= qq for e in E]))
        acc[c][1].append(np.median([np.interp(qq, LEV, e["area_lv_cells"]) / 64 for e in E]))
        Ed = [inc[i] for i in te if tort[i] <= 2]
        acc[c][2].append(np.mean([x["res"][c]["trace"]["hpd_mass"] <= qq for x in Ed]))
        acc[c][3].append(np.median([np.interp(qq, LEV, x["res"][c]["trace"]["area_lv_cells"]) / 64 for x in Ed]))
conf["real_split_q_median"] = float(np.median(qs))
for c in CONDS:
    conf["real_split"][c] = dict(cov=float(np.mean(acc[c][0])), cov_q05=float(np.quantile(acc[c][0], .05)),
                                 cov_q95=float(np.quantile(acc[c][0], .95)), area_pct=float(np.median(acc[c][1])),
                                 cov_direct=float(np.mean(acc[c][2])), area_pct_direct=float(np.median(acc[c][3])))
out["conformal"] = conf
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out["desc"], indent=1))
for c in CONDS:
    print(c, {m: (round(tab[f"{c}|{m}"]["cov"], 2), round(tab[f"{c}|{m}"]["area_pct"], 1), round(tab[f"{c}|{m}"]["cllr"], 2)) for m in METHODS})
print("conformal", json.dumps(conf, indent=0)[:2500])
