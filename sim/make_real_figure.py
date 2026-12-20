"""Fig. 5 (Tier 2, real PX4 flights).

Usage: python3 make_real_figure.py results/revision/real_detour.json results/revision/example_flight.npz paper/figures/fig_real.pdf
Panel c uses flight 32680cab (VTOL, no-log condition); example_flight.npz holds its
TRACE and naive posteriors, track and evidence in km relative to the end point z.
"""
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight"})

inc = json.load(open(sys.argv[1]))["incidents"]
E = np.load(sys.argv[2])
conds = ["no_log", "log_intact", "forged_log", "random25"]
clab = ["No\nlog", "Log in\n60%", "Forged\nlog", "Random\n25%"]
meths = [("trace", "TRACE (EM, SL priors)", "#0072B2", "o"), ("fixed", "Robust, fixed $r_k$", "#56B4E9", "s"),
         ("flat", "EM, flat priors", "#009E73", "^"), ("murphy", "Murphy average", "#CC79A7", "D"),
         ("naive", "Naive product", "#D55E00", "v")]


def wil(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def region(post, lv=0.9):
    o = np.argsort(-post); cs = np.cumsum(post[o]); m = np.zeros(post.size, bool)
    m[o[:np.searchsorted(cs, lv) + 1]] = True
    return m


fig = plt.figure(figsize=(7.2, 2.75))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.05], wspace=0.45, left=0.08, right=0.98, top=0.80, bottom=0.2)
ax = fig.add_subplot(gs[0]); n = len(inc)
for j, (m, lab, col, mk) in enumerate(meths):
    xs = np.arange(4) + (j - 2) * 0.15
    for i, c in enumerate(conds):
        k = sum(x["res"][c][m]["cov90"] for x in inc); lo, hi = wil(k, n)
        ax.plot([xs[i]] * 2, [lo, hi], color=col, lw=0.9)
        ax.plot(xs[i], k / n, mk, color=col, ms=4)
ax.axhline(0.9, color="0.5", ls="--", lw=0.8)
ax.set_xticks(range(4)); ax.set_xticklabels(clab); ax.set_xlim(-0.5, 3.5)
ax.set_ylabel("90% region coverage"); ax.set_ylim(-0.03, 1.0); ax.set_xlabel("Evidence condition")
ax.text(-0.2, 1.02, "a", transform=ax.transAxes, fontweight="bold", fontsize=10)

ax2 = fig.add_subplot(gs[1], sharey=ax)
tort = np.array([x["tort"] for x in inc]); edges = [0, 1.5, 3, 8, np.inf]; blab = ["<1.5", "1.5–3", "3–8", ">8"]
for m, lab, col, mk in [meths[0], meths[4]]:
    ys, los, his = [], [], []
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        s = [x for x, t in zip(inc, tort) if lo_ <= t < hi_]
        k = sum(x["res"]["no_log"][m]["cov90"] for x in s); a, b = wil(k, len(s))
        ys.append(k / len(s)); los.append(a); his.append(b)
    xx = np.arange(4)
    ax2.fill_between(xx, los, his, color=col, alpha=0.15, lw=0)
    ax2.plot(xx, ys, "-" + mk, color=col, ms=4, lw=1.2)
cnt = [int(((tort >= a) & (tort < b)).sum()) for a, b in zip(edges[:-1], edges[1:])]
ax2.set_xticks(range(4)); ax2.set_xticklabels([f"{l}\nn={c}" for l, c in zip(blab, cnt)])
ax2.axhline(0.9, color="0.5", ls="--", lw=0.8); ax2.set_xlim(-0.3, 3.3)
ax2.set_xlabel("Path / straight-line distance"); ax2.tick_params(labelleft=False)
ax2.text(0.02, 0.97, "No log", transform=ax2.transAxes, va="top", fontsize=8)
ax2.text(-0.1, 1.02, "b", transform=ax2.transAxes, fontweight="bold", fontsize=10)

ax3 = fig.add_subplot(gs[2])
ng = int(round(np.sqrt(E["post_t"].size))); hf = float(E["half"]); ext = [-hf, hf, -hf, hf]
Rt = region(E["post_t"])
for post, col in [(E["post_t"], "#0072B2"), (E["post_n"], "#D55E00")]:
    R = region(post).reshape(ng, ng).astype(float)
    ax3.contourf(R, levels=[0.5, 1.5], colors=[col], alpha=0.28, extent=ext, origin="lower")
    ax3.contour(R, levels=[0.5], colors=[col], linewidths=0.9, extent=ext, origin="lower")
ax3.plot(E["x"], E["y"], color="0.3", lw=0.8)
ax3.plot(float(E["lx"]), float(E["ly"]), "*", color="k", ms=8)
ax3.plot(0, 0, "X", color="k", ms=6)
if len(E["radar"]): ax3.plot(E["radar"][:, 0], E["radar"][:, 1], "o", mfc="white", mec="k", ms=4)
if len(E["osint"]): ax3.plot(E["osint"][:, 0], E["osint"][:, 1], "^", mfc="white", mec="0.3", ms=4)
cx, cy = E["CX"][Rt], E["CY"][Rt]
ax3.set_xlim(min(cx.min(), float(E["lx"])) - 0.6, max(cx.max(), 0) + 0.6)
ax3.set_ylim(min(cy.min(), float(E["ly"])) - 0.6, max(cy.max(), 0) + 0.6)
ax3.set_aspect("equal"); ax3.set_xlabel("East (km)"); ax3.set_ylabel("North (km)")
ax3.text(-0.32, 1.02, "c", transform=ax3.transAxes, fontweight="bold", fontsize=10)

h = [Line2D([], [], color=c, marker=mk, ls="", ms=4) for _, _, c, mk in meths]
l = [lab for _, lab, _, _ in meths]
h += [Line2D([], [], color="0.3", lw=0.8), Line2D([], [], marker="*", color="k", ls="", ms=7),
      Line2D([], [], marker="X", color="k", ls="", ms=5), Line2D([], [], marker="o", mfc="white", mec="k", ls="", ms=4),
      Line2D([], [], marker="^", mfc="white", mec="0.3", ls="", ms=4)]
l += ["Flown track (c)", "True launch", "End point $z$", "Radar fixes", "Sightings"]
fig.legend(h, l, loc="upper center", ncol=5, fontsize=7, bbox_to_anchor=(0.53, 1.0), handletextpad=0.3,
           columnspacing=1.0, frameon=False)
fig.savefig(sys.argv[3])
