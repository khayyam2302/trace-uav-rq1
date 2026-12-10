"""Fig. 5 (sensitivity) and sensitivity summary.

Usage: python3 make_sensitivity_fig.py SENS_JSON FIGDIR
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OI = dict(blue="#0072B2", verm="#D55E00", green="#009E73", sky="#56B4E9", grey="#999999", purple="#CC79A7")
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "font.family": "serif", "mathtext.fontset": "dejavuserif",
                     "axes.linewidth": 0.6, "lines.linewidth": 1.1, "pdf.fonttype": 42})


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def stat(S, key):
    k = sum(t[key]["cov90"] for t in S)
    p, lo, hi = wilson(k, len(S))
    return p, lo, hi, float(np.median([t[key]["area90"] for t in S]))


def main():
    D = json.load(open(sys.argv[1]))
    fdir = sys.argv[2]
    tr = D["trials"]
    summ = {}
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 1.9))

    # S1 quadrature
    S1 = [t for t in tr if t["cfg"]["exp"] == "S1"]
    Ms = sorted({t["cfg"]["M"] for t in S1})
    cov, lo, hi, area = zip(*[stat([t for t in S1 if t["cfg"]["M"] == M], "trace") for M in Ms])
    xi = np.arange(len(Ms))
    ax[0].plot(xi, cov, "o-", ms=3, color=OI["blue"], label="coverage")
    ax[0].fill_between(xi, lo, hi, color=OI["blue"], alpha=0.15, lw=0)
    ax[0].axhline(0.9, ls="--", color=OI["grey"], lw=0.7)
    ax[0].set_xticks(xi)
    ax[0].set_xticklabels([str(m) for m in Ms])
    ax[0].set_xlabel("Waypoint nodes $M$ per cell (clean evidence)")
    ax[0].set_ylabel("90% region coverage")
    ax[0].set_ylim(0.4, 1.0)
    a2 = ax[0].twinx()
    a2.plot(xi, area, "s--", ms=3, color=OI["verm"], label="median area")
    a2.set_ylabel("Median area (km$^2$)", color=OI["verm"])
    a2.set_ylim(0, 100)
    a2.tick_params(axis="y", colors=OI["verm"], labelsize=6.5)
    summ["S1"] = {str(M): dict(cov=c, area=a) for M, c, a in zip(Ms, cov, area)}

    # S2 prior strength
    S2 = [t for t in tr if t["cfg"]["exp"] == "S2"]
    ks = sorted({t["cfg"]["kappa"] for t in S2})
    summ["S2"] = {}
    for (e, lv, lab, col) in [("random", 0.25, "Random 25%", OI["blue"]), ("deception", 1, "1 forged GNSS log", OI["verm"])]:
        res = [stat([t for t in S2 if t["cfg"]["kappa"] == k and t["exp"] == e], "trace") for k in ks]
        cov, lo, hi, area = zip(*res)
        ax[1].plot(ks, cov, "o-", ms=3, color=col, label=lab)
        ax[1].fill_between(ks, lo, hi, color=col, alpha=0.15, lw=0)
        summ["S2"][lab] = {str(k): dict(cov=c, area=a) for k, c, a in zip(ks, cov, area)}
    ax[1].axhline(0.9, ls="--", color=OI["grey"], lw=0.7)
    ax[1].set_xscale("log", base=2)
    ax[1].set_xticks(ks)
    ax[1].set_xticklabels([str(k) for k in ks])
    ax[1].set_xlabel(r"Prior strength $\kappa$ (pseudo-counts $\times\kappa$)")
    ax[1].set_ylabel("90% region coverage")
    ax[1].set_ylim(0.4, 1.0)
    ax[1].legend(frameon=False, loc="lower left")

    # S3 noise
    S3 = [t for t in tr if t["cfg"]["exp"] == "S3"]
    sg = sorted({t["cfg"]["sig"] for t in S3})
    summ["S3"] = {}
    for key, lab, col, mk in [("trace", "TRACE", OI["blue"], "o"), ("naive", "Naive product", OI["verm"], "v")]:
        cov, lo, hi, area = zip(*[stat([t for t in S3 if t["cfg"]["sig"] == s], key) for s in sg])
        ax[2].plot(sg, cov, marker=mk, ms=3, color=col, label=lab)
        ax[2].fill_between(sg, lo, hi, color=col, alpha=0.15, lw=0)
        summ["S3"][lab] = {str(s): dict(cov=c, area=a) for s, c, a in zip(sg, cov, area)}
    ax[2].axhline(0.9, ls="--", color=OI["grey"], lw=0.7)
    ax[2].set_xscale("log", base=2)
    ax[2].set_xticks(sg)
    ax[2].set_xticklabels([str(s) for s in sg])
    ax[2].set_xlabel(r"Noise $\sigma_G=\sigma_R$ (km), 25% corrupted")
    ax[2].set_ylabel("90% region coverage")
    ax[2].set_ylim(0.2, 1.0)
    ax[2].legend(frameon=False, loc="lower left")
    for a, t in zip(ax, ["(a)", "(b)", "(c)"]):
        a.set_title(t, loc="left", fontweight="bold")
        a.grid(alpha=0.25, lw=0.4)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(os.path.join(fdir, "fig_sensitivity.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(fdir, "fig_sensitivity.png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    with open(os.path.join(fdir, "sensitivity_summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
