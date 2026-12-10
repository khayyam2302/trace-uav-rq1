"""Figures and summary table from results.json and case study outputs.

Usage: python3 make_figures.py RESULTS_DIR CASE_DIR FIG_OUT_DIR
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_sim as T  # noqa: E402

# Okabe-Ito palette
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73",
          yellow="#F0E442", blue="#0072B2", verm="#D55E00", purple="#CC79A7", grey="#999999")
METHODS = [("trace", "TRACE (EM, SL priors)", OI["blue"], "o"),
           ("flat", "EM, flat priors", OI["sky"], "s"),
           ("fixed", "Robust, fixed $r_k$", OI["green"], "^"),
           ("naive", "Naive product", OI["verm"], "v"),
           ("murphy", "Murphy average", OI["purple"], "D")]

plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
                     "legend.fontsize": 6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif",
                     "axes.linewidth": 0.6, "lines.linewidth": 1.0, "pdf.fonttype": 42})


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def cllr(lt, lf):
    lt = np.clip(np.array(lt), 1e-300, 1e300)
    lf = np.clip(np.array(lf), 1e-300, 1e300)
    return 0.5 * (np.mean(np.log2(1 + 1 / lt)) + np.mean(np.log2(1 + lf)))


def auroc(scores, labels):
    s = np.array(scores)
    y = np.array(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return gt + 0.5 * eq


def main():
    rdir, cdir, fdir = sys.argv[1:4]
    os.makedirs(fdir, exist_ok=True)
    D = json.load(open(os.path.join(rdir, "results.json")))
    tri = D["trials"]
    rnd = [t for t in tri if t["exp"] == "random"]
    dec = [t for t in tri if t["exp"] == "deception"]
    levels = sorted({t["level"] for t in rnd})
    nf = sorted({t["level"] for t in dec})
    summary = {"meta": D["meta"]}

    # ------------------------------------------------ Fig. 3 robustness
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 1.95))
    for key, lab, col, mk in METHODS:
        cov, lo, hi, med, q1, q3 = [], [], [], [], [], []
        for lv in levels:
            S = [t[key] for t in rnd if t["level"] == lv]
            p, a, b = wilson(sum(s["cov90"] for s in S), len(S))
            cov.append(p); lo.append(a); hi.append(b)
            ar = np.array([s["area90"] for s in S])
            med.append(np.median(ar)); q1.append(np.percentile(ar, 25)); q3.append(np.percentile(ar, 75))
        x = np.array(levels) * 100
        ax[0].plot(x, cov, marker=mk, ms=3, color=col, label=lab)
        ax[0].fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
        ax[1].plot(x, med, marker=mk, ms=3, color=col)
        c2, l2, h2 = [], [], []
        for n in nf:
            S = [t[key] for t in dec if t["level"] == n]
            p, a, b = wilson(sum(s["cov90"] for s in S), len(S))
            c2.append(p); l2.append(a); h2.append(b)
        ax[2].plot(nf, c2, marker=mk, ms=3, color=col)
        ax[2].fill_between(nf, l2, h2, color=col, alpha=0.15, lw=0)
    for a in (ax[0], ax[2]):
        a.axhline(0.9, ls="--", color=OI["grey"], lw=0.7)
        a.set_ylim(0, 1.02)
        a.set_ylabel("90% region coverage")
    ax[0].set_xlabel("Randomly corrupted sources (%)")
    ax[0].set_xticks(x)
    ax[1].set_xlabel("Randomly corrupted sources (%)")
    ax[1].set_xticks(x)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("90% region area (km$^2$), median")
    ax[2].set_xlabel("Coherently forged sources")
    ax[2].set_xticks(nf)
    for a, t in zip(ax, ["(a)", "(b)", "(c)"]):
        a.set_title(t, loc="left", fontweight="bold")
        a.grid(alpha=0.25, lw=0.4)
    ax[0].legend(loc="lower left", frameon=False, handlelength=1.5)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(os.path.join(fdir, "fig_robustness.pdf"))
    fig.savefig(os.path.join(fdir, "fig_robustness.png"), dpi=200)
    plt.close(fig)

    # ------------------------------------------------ summary table
    rows = {}
    conds = [("clean", [t for t in rnd if t["level"] == 0.0]),
             ("rand25", [t for t in rnd if t["level"] == 0.25]),
             ("dec1", [t for t in dec if t["level"] == 1]),
             ("dec2", [t for t in dec if t["level"] == 2])]
    for key, lab, _, _ in METHODS + [("single", "Oracle single source", None, None)]:
        rows[key] = {}
        for cn, S in conds:
            E = [t[key] for t in S]
            rows[key][cn] = dict(
                cov90=float(np.mean([e["cov90"] for e in E])),
                area_med=float(np.median([e["area90"] for e in E])),
                err_med=float(np.median([e["err_km"] for e in E])),
                cllr=float(cllr([e["lr_true"] for e in E], [e["lr_false"] for e in E])),
                conf_wrong=float(np.mean([e["lr_true"] < 1e-3 for e in E])),
                logscore=float(np.mean([max(e["logscore"], -50) for e in E])),
                n=len(E))
    summary["table"] = rows

    # ------------------------------------------------ Fig. 4 diagnostics
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 1.95))
    for key, lab, col, mk in [METHODS[0], METHODS[3]]:
        lt = np.log10(np.clip([t[key]["lr_true"] for t in rnd], 1e-30, 1e30))
        lf = np.log10(np.clip([t[key]["lr_false"] for t in rnd], 1e-30, 1e30))
        xs = np.linspace(-30, 30, 601)
        ax[0].plot(xs, [(lt >= x).mean() for x in xs], color=col, label=f"{lab}, $H_1$ true")
        ax[0].plot(xs, [(lf >= x).mean() for x in xs], color=col, ls="--", label=f"{lab}, $H_2$ true")
    ax[0].axvline(0, color=OI["grey"], lw=0.6)
    ax[0].set_xlim(-12, 6)
    ax[0].set_xlabel(r"$\log_{10}$ LR threshold")
    ax[0].set_ylabel("Share of cases, LR $\\geq$ threshold")
    ax[0].legend(frameon=False, loc="center left", fontsize=5.2)

    # breakdown count, correct vs wrong findings
    bc_max = 4
    width = 0.38
    for j, (lab, col, flag) in enumerate([("Correct finding", OI["blue"], True),
                                          ("Wrong finding", OI["verm"], False)]):
        S = [t["breakdown"] for t in dec if t["finding_correct"] == flag]
        h = np.bincount(S, minlength=bc_max + 1)[1:bc_max + 1]
        h = h / max(len(S), 1)
        ax[1].bar(np.arange(1, bc_max + 1) + (j - 0.5) * width, h, width=width, color=col,
                  label=f"{lab} (n={len(S)})")
    ax[1].set_xlabel("Breakdown count $B(A)$")
    ax[1].set_ylabel("Share of findings")
    ax[1].set_xticks(range(1, bc_max + 1))
    ax[1].set_xticklabels(["1", "2", "3", r"$\geq$4"])
    ax[1].legend(frameon=False)

    # ROC of reliability-drop flags
    a_all = {k: T.PRIORS[k] for k in T.SRC}
    roc = {}
    for nm, S, col in [("Random corruption", [t for t in rnd if t["level"] > 0], OI["blue"]),
                       ("Coherent forgery", dec, OI["verm"])]:
        sc, lb = [], []
        for t in S:
            for i, k in enumerate(t["keys"]):
                a, b = a_all[k]
                sc.append(a / (a + b) - (a + t["gamma"][i]) / (a + b + 1))
                lb.append(t["corrupted"][i])
        sc, lb = np.array(sc), np.array(lb, bool)
        th = np.unique(sc)[::-1]
        tpr = [(sc[lb] >= x).mean() for x in th]
        fpr = [(sc[~lb] >= x).mean() for x in th]
        A = auroc(sc, lb)
        roc[nm] = float(A)
        ax[2].plot([0] + fpr, [0] + tpr, color=col, label=f"{nm} (AUROC {A:.2f})")
    ax[2].plot([0, 1], [0, 1], ls="--", color=OI["grey"], lw=0.7)
    ax[2].set_xlabel("False-flag rate")
    ax[2].set_ylabel("Corrupted-source detection rate")
    ax[2].legend(frameon=False, loc="lower right")
    for a, t in zip(ax, ["(a)", "(b)", "(c)"]):
        a.set_title(t, loc="left", fontweight="bold")
        a.grid(alpha=0.25, lw=0.4)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(os.path.join(fdir, "fig_diagnostics.pdf"))
    fig.savefig(os.path.join(fdir, "fig_diagnostics.png"), dpi=200)
    plt.close(fig)
    summary["auroc"] = roc
    bcs = {}
    for flag in (True, False):
        S = [t["breakdown"] for t in dec if t["finding_correct"] == flag]
        bcs["correct" if flag else "wrong"] = dict(n=len(S), mean=float(np.mean(S)) if S else None,
                                                   share_b1=float(np.mean(np.array(S) == 1)) if S else None)
    summary["breakdown"] = bcs
    summary["decoy_sep_km_median"] = float(np.median([t["decoy_sep_km"] for t in dec]))
    summary["trace_correct_by_nf"] = {str(n): float(np.mean([t["finding_correct"] for t in dec if t["level"] == n])) for n in nf}
    summary["radar_present_effect"] = {}
    for n in nf:
        for rp in (True, False):
            S = [t for t in dec if t["level"] == n and ("radar" in t["keys"]) == rp]
            summary["radar_present_effect"][f"nf{n}_radar{int(rp)}"] = dict(
                n=len(S), cov90=float(np.mean([t["trace"]["cov90"] for t in S])) if S else None,
                naive_cov90=float(np.mean([t["naive"]["cov90"] for t in S])) if S else None)

    # ------------------------------------------------ Fig. 2 case study
    C = json.load(open(os.path.join(cdir, "case.json")))
    Z = np.load(os.path.join(cdir, "case_maps.npz"))
    tx, ty = C["truth"]
    dx, dy = C["decoy"]
    pts = np.array([[tx, ty], [dx, dy], [0, 0]])
    lo = pts.min(0) - 35
    hi = pts.max(0) + 35
    span = max(hi - lo)
    cen = (hi + lo) / 2
    lo, hi = cen - span / 2, cen + span / 2
    ext = [T.XS[0] - T.CELL / 2, T.XS[-1] + T.CELL / 2] * 2

    def frame(a):
        a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1]); a.set_aspect("equal")
        a.plot(tx, ty, marker="*", ms=8, color=OI["black"], mec="white", mew=0.5, zorder=6)
        a.plot(0, 0, marker="X", ms=6, color=OI["black"], mec="white", mew=0.5, zorder=6)
        a.plot(dx, dy, marker="P", ms=6, color=OI["verm"], mec="white", mew=0.5, zorder=6)
        a.set_xlabel("East (km)")

    def hpd_mask(p, lvl):
        return T.hpd(p.ravel(), lvl).reshape(p.shape).astype(float)

    fig, ax = plt.subplots(1, 4, figsize=(7.16, 2.25), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
    scol = dict(gnss=OI["verm"], osint=OI["orange"], radar=OI["blue"], range=OI["green"],
                heading=OI["purple"], eco=OI["grey"])
    slab = dict(gnss="GNSS log (forged)", osint="OSINT (forged)", radar="Radar track",
                range="Endurance", heading="Terminal heading", eco="Env. trace")
    X, Y = np.meshgrid(T.XS, T.XS)
    for k in ["radar", "range", "heading", "gnss", "osint"]:
        key = "s_" + k
        if key in Z:
            m = hpd_mask(Z[key], 0.9)
            ax[0].contourf(X, Y, m, levels=[0.5, 1.5], colors=[scol[k]], alpha=0.18)
            ax[0].contour(X, Y, m, levels=[0.5], colors=[scol[k]], linewidths=0.8)
            ax[0].plot([], [], color=scol[k], lw=2, label=slab[k])
    frame(ax[0])
    ax[0].set_ylabel("North (km)")
    ax[0].set_title("(a) Single sources, 90%", loc="left", fontweight="bold")

    ptr = Z["p_tr"]
    img = np.log10(ptr + 1e-12)
    ax[1].imshow(img, origin="lower", extent=ext, cmap="viridis", vmin=img.max() - 4, vmax=img.max())
    for lvl, ls in [(0.5, "-"), (0.9, "--")]:
        ax[1].contour(X, Y, hpd_mask(ptr, lvl), levels=[0.5], colors="white", linewidths=0.8, linestyles=ls)
    ax[1].contour(X, Y, hpd_mask(Z["p_nv"], 0.9), levels=[0.5], colors=[OI["verm"]], linewidths=1.2)
    frame(ax[1])
    ax[1].set_title("(b) Fused posterior", loc="left", fontweight="bold")
    ax[1].plot([], [], color="white", lw=0.8, label="TRACE 50/90%")
    ax[1].plot([], [], color=OI["verm"], lw=1.2, label="Naive 90%")
    leg = ax[1].legend(frameon=True, fontsize=5.2, loc="upper left", handlelength=1.2)
    leg.get_frame().set_facecolor("#333333"); leg.get_frame().set_linewidth(0)
    for txt in leg.get_texts():
        txt.set_color("white")

    ccol = [OI["sky"], OI["blue"], OI["orange"]]
    for trj in C["trajs"]:
        p = np.array(trj["pts"])
        ax[2].plot(p[:, 0], p[:, 1], color=ccol[trj["m"]], lw=0.5, alpha=0.5)
    rad = np.array(C["radar"])
    ax[2].plot(rad[:, 0], rad[:, 1], "o", ms=3, mfc="none", mec=OI["black"], mew=0.7)
    osn = np.array(C["osint"])
    ax[2].plot(osn[:, 0], osn[:, 1], "s", ms=3, mfc="none", mec=OI["orange"], mew=0.7)
    frame(ax[2])
    for i, nm in enumerate(["C1", "C2", "C3"]):
        ax[2].plot([], [], color=ccol[i], lw=1.2, label=f"class {nm}")
    ax[2].legend(frameon=False, fontsize=5.2, loc="upper left", handlelength=1.0, labelspacing=0.2)
    ax[2].set_title("(c) Trajectories", loc="left", fontweight="bold")

    keys = C["keys"]
    phi = [C["phi"][k] for k in keys]
    order = np.argsort(phi)
    yk = np.arange(len(keys))
    cols = [OI["verm"] if phi[i] < 0 else OI["blue"] for i in order]
    ax[3].barh(yk, [phi[i] for i in order], color=cols, height=0.6)
    ax[3].set_yticks(yk)
    ax[3].set_yticklabels([f"{slab[keys[i]]}\n$r$: {C['r_prior'][i]:.2f}$\\to${C['r_post'][i]:.2f}" for i in order],
                          fontsize=5.2)
    ax[3].axvline(0, color=OI["black"], lw=0.5)
    ax[3].set_xlabel(r"Shapley value, $\log_{10}$ LR")
    ax[3].set_title("(d) Shapley budget", loc="left", fontweight="bold")
    ax[3].grid(alpha=0.25, lw=0.4, axis="x")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=scol[k], lw=2) for k in ["radar", "range", "heading", "gnss", "osint"]]
    ls_ = [slab[k] for k in ["radar", "range", "heading", "gnss", "osint"]]
    hs += [Line2D([], [], ls="none", marker="*", ms=7, color=OI["black"]),
           Line2D([], [], ls="none", marker="X", ms=5, color=OI["black"]),
           Line2D([], [], ls="none", marker="P", ms=5, color=OI["verm"]),
           Line2D([], [], ls="none", marker="o", ms=3, mfc="none", mec=OI["black"]),
           Line2D([], [], ls="none", marker="s", ms=3, mfc="none", mec=OI["orange"])]
    ls_ += ["true launch", "terminal point z", "decoy", "radar fixes", "forged OSINT"]
    fig.legend(hs, ls_, loc="lower center", ncol=10, frameon=False, fontsize=5.4,
               handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(fdir, "fig_case.pdf"))
    fig.savefig(os.path.join(fdir, "fig_case.png"), dpi=200)
    plt.close(fig)
    summary["case"] = {k: C[k] for k in ["seed", "phi", "v_full", "p_trace_A", "p_naive_A",
                                          "area90_trace", "area90_naive", "r_prior", "r_post", "keys"]}
    summary["case"]["decoy_sep_km"] = float(np.hypot(dx - tx, dy - ty))
    summary["case"]["truth_dist_km"] = float(np.hypot(tx, ty))
    with open(os.path.join(fdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
