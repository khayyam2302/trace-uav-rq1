"""TRACE-UAV RQ1 Tier-1 Monte Carlo benchmark (reduced scale).

Grid-based variant of the robust backward-trajectory fusion:
launch cells are enumerated on a square grid, the intermediate waypoint
is integrated by Monte Carlo (M samples per cell), the airframe class is
summed out, and source reliabilities are inferred by EM.

Usage: python3 trace_sim.py OUTDIR [--quick]
"""
import json
import sys
import time
from itertools import combinations
from multiprocessing import Pool

import numpy as np

# ---------------------------------------------------------------- world
CELL = 4.0                      # km, cell edge
HALF = 160.0                    # km, domain is [-HALF, HALF]^2
XS = np.arange(-HALF + CELL / 2, HALF, CELL)
CX, CY = [a.ravel() for a in np.meshgrid(XS, XS)]
NC = CX.size
AREA = (2 * HALF) ** 2
import os
M_WP = int(os.environ.get("TRACE_MWP", "144"))   # waypoint samples per cell
GNSS_INT = os.environ.get("TRACE_GNSS_INT", "1") == "1"  # cell-integrated GNSS likelihood

# generic airframe classes: cruise airspeed (km/h), max air range (km)
CLASSES = [dict(name="C1", V=54.0, R=60.0),
           dict(name="C2", V=90.0, R=120.0),
           dict(name="C3", V=144.0, R=200.0)]
NM = len(CLASSES)

SRC = ["gnss", "radar", "range", "heading", "osint", "eco"]
K = len(SRC)
PRIORS = {"gnss": (4, 2), "radar": (6, 2), "range": (8, 2),
          "heading": (5, 3), "osint": (2, 3), "eco": (3, 3)}

SIG_GNSS = 1.0       # km
SIG_RADAR = 1.0      # km
SIG_OSINT = 3.0      # km
KAPPA_HEAD = 1.0 / np.deg2rad(15.0) ** 2
RANGE_REL = 0.15     # relative std of range observation
ECO_ACC = 0.85
N_ECO = 7

_eco_rng = np.random.default_rng(12345)
ECO_SEEDS = _eco_rng.uniform(-HALF, HALF, size=(N_ECO, 2))


def eco_of(x, y):
    d = (x[..., None] - ECO_SEEDS[:, 0]) ** 2 + (y[..., None] - ECO_SEEDS[:, 1]) ** 2
    return np.argmin(d, axis=-1)


ECO_CELL = eco_of(CX, CY)


def waypoint_set(rng):
    """Waypoint quadrature: stratified grid (default) or i.i.d. samples."""
    if os.environ.get("TRACE_WP_GRID", "1") == "1":
        from scipy.stats import norm
        n = int(round(np.sqrt(M_WP)))
        sv = 0.2 + 0.6 * (np.arange(n) + 0.5) / n
        hv = np.clip(0.25 * norm.ppf((np.arange(n) + 0.5) / n), -0.5, 0.5)
        S_, H_ = np.meshgrid(sv, hv)
        return S_.ravel(), H_.ravel()
    return rng.uniform(0.2, 0.8, M_WP), np.clip(0.25 * rng.standard_normal(M_WP), -0.5, 0.5)


# ---------------------------------------------------------- kinematics
def path_geometry(lx, ly, s, h, V, W):
    """Two-segment path launch -> waypoint -> terminal z=(0,0).

    lx, ly: launch coords (broadcastable); s, h: waypoint params.
    Returns dict with waypoint, unit vectors, ground speeds, lengths, times,
    air distance.
    """
    dx, dy = -lx, -ly                 # vector launch -> z
    px, py = -dy, dx                  # perpendicular
    wx = lx + s * dx + h * px
    wy = ly + s * dy + h * py
    s1x, s1y = wx - lx, wy - ly
    s2x, s2y = -wx, -wy
    L1 = np.hypot(s1x, s1y) + 1e-9
    L2 = np.hypot(s2x, s2y) + 1e-9
    u1x, u1y = s1x / L1, s1y / L1
    u2x, u2y = s2x / L2, s2y / L2
    gs1 = np.maximum(V + W[0] * u1x + W[1] * u1y, 0.3 * V)
    gs2 = np.maximum(V + W[0] * u2x + W[1] * u2y, 0.3 * V)
    T1, T2 = L1 / gs1, L2 / gs2
    return dict(wx=wx, wy=wy, u1x=u1x, u1y=u1y, u2x=u2x, u2y=u2y,
                gs1=gs1, gs2=gs2, L1=L1, L2=L2, T1=T1, T2=T2,
                Dair=V * (T1 + T2))


def pos_at(g, lx, ly, t):
    """Position t hours before impact; flag if before launch."""
    on2 = t <= g["T2"]
    x2 = -g["u2x"] * g["gs2"] * t
    y2 = -g["u2y"] * g["gs2"] * t
    tt = t - g["T2"]
    x1 = g["wx"] - g["u1x"] * g["gs1"] * tt
    y1 = g["wy"] - g["u1y"] * g["gs1"] * tt
    x = np.where(on2, x2, x1)
    y = np.where(on2, y2, y1)
    before = t > g["T1"] + g["T2"]
    return np.where(before, lx, x), np.where(before, ly, y), before


def dist_point_seg(qx, qy, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    wx, wy = qx - ax, qy - ay
    tt = np.clip((wx * vx + wy * vy) / (vx * vx + vy * vy + 1e-9), 0, 1)
    return np.hypot(wx - tt * vx, wy - tt * vy)


# ------------------------------------------------------------ scenario
def make_truth(rng):
    while True:
        m = rng.integers(NM)
        V = CLASSES[m]["V"] * (1 + 0.05 * rng.standard_normal())
        Rm = CLASSES[m]["R"]
        ang = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(0.25, 0.75) * Rm
        lx, ly = dist * np.cos(ang), dist * np.sin(ang)
        s = rng.uniform(0.2, 0.8)
        h = np.clip(0.25 * rng.standard_normal(), -0.5, 0.5)
        W = rng.uniform(0, 36.0) * np.array([np.cos(a := rng.uniform(0, 2 * np.pi)), np.sin(a)])
        g = path_geometry(lx, ly, s, h, V, W)
        if g["Dair"] <= 0.95 * Rm:
            return dict(m=int(m), V=V, lx=lx, ly=ly, s=s, h=h, W=W, g=g)


def gen_evidence(tr, rng, force=()):
    g = tr["g"]
    ev = {}
    pres = dict(gnss=0.6, radar=0.6, range=1.0, heading=0.9, osint=0.8, eco=0.7)
    for k in SRC:
        if k in force or rng.random() < pres[k]:
            ev[k] = None
    T = float(g["T1"] + g["T2"])
    if "gnss" in ev:
        ev["gnss"] = np.array([tr["lx"], tr["ly"]]) + SIG_GNSS * rng.standard_normal(2)
    if "radar" in ev:
        ts = np.sort(rng.uniform(0.15, 0.85, 3)) * T
        x, y, _ = pos_at(g, tr["lx"], tr["ly"], ts)
        ev["radar"] = (ts, np.c_[x, y] + SIG_RADAR * rng.standard_normal((3, 2)))
    if "range" in ev:
        ev["range"] = float(g["Dair"]) * (1 + 0.10 * rng.standard_normal())
    if "heading" in ev:
        ev["heading"] = float(np.arctan2(g["u2y"], g["u2x"]) + rng.vonmises(0, KAPPA_HEAD))
    if "osint" in ev:
        n = rng.integers(1, 4)
        ts = rng.uniform(0.05, 0.95, n) * T
        x, y, _ = pos_at(g, tr["lx"], tr["ly"], ts)
        ev["osint"] = np.c_[x, y] + SIG_OSINT * rng.standard_normal((n, 2))
    if "eco" in ev:
        e = int(eco_of(np.array(tr["lx"]), np.array(tr["ly"])))
        if rng.random() > ECO_ACC:
            e = int(rng.choice([i for i in range(N_ECO) if i != e]))
        ev["eco"] = e
    return ev


def corrupt_random(ev, k, rng):
    if k == "gnss":
        ev[k] = rng.uniform(-HALF, HALF, 2)
    elif k == "radar":
        ts, _ = ev[k]
        ev[k] = (ts, rng.uniform(-HALF, HALF, (len(ts), 2)))
    elif k == "range":
        ev[k] = rng.uniform(5, 200)
    elif k == "heading":
        ev[k] = rng.uniform(-np.pi, np.pi)
    elif k == "osint":
        ev[k] = rng.uniform(-HALF, HALF, ev[k].shape)
    elif k == "eco":
        ev[k] = int(rng.integers(N_ECO))


def make_decoy(tr, rng):
    d = np.hypot(tr["lx"], tr["ly"])
    a0 = np.arctan2(tr["ly"], tr["lx"])
    da = rng.uniform(np.deg2rad(60), np.deg2rad(180)) * rng.choice([-1, 1])
    return d * np.cos(a0 + da), d * np.sin(a0 + da)


def forge(ev, k, decoy, rng):
    """Coherent forgery pointing to the decoy launch point."""
    dx, dy = decoy
    if k == "gnss":
        ev[k] = np.array([dx, dy]) + SIG_GNSS * rng.standard_normal(2)
    elif k == "osint":
        n = rng.integers(2, 4)
        f = rng.uniform(0.05, 0.95, n)
        pts = np.c_[dx * (1 - f), dy * (1 - f)]
        ev[k] = pts + SIG_OSINT * rng.standard_normal((n, 2))
    elif k == "eco":
        ev[k] = int(eco_of(np.array(dx), np.array(dy)))


# ---------------------------------------------------------- likelihoods
def loglik_arrays(ev, W_obs, wp, Vs):
    """Return {source: (logL[NM, M, NC], logq)} for present sources."""
    s, h = wp
    out = {k: np.empty((NM, M_WP, NC), dtype=np.float32) for k in ev}
    logq = {}
    lx, ly = CX[None, :], CY[None, :]
    for m in range(NM):
        V = Vs[m]
        g = path_geometry(lx, ly, s[:, None], h[:, None], V, W_obs)
        for k in ev:
            o = ev[k]
            if k == "gnss":
                if GNSS_INT:
                    from scipy.special import ndtr
                    h_ = CELL / 2
                    px_ = ndtr((lx + h_ - o[0]) / SIG_GNSS) - ndtr((lx - h_ - o[0]) / SIG_GNSS)
                    py_ = ndtr((ly + h_ - o[1]) / SIG_GNSS) - ndtr((ly - h_ - o[1]) / SIG_GNSS)
                    ll = np.log(px_ * py_ + 1e-300) - np.log(CELL ** 2)
                else:
                    r2 = (lx - o[0]) ** 2 + (ly - o[1]) ** 2
                    ll = -r2 / (2 * SIG_GNSS ** 2) - np.log(2 * np.pi * SIG_GNSS ** 2)
                ll = np.broadcast_to(ll, (M_WP, NC))
                logq[k] = -np.log(AREA)
            elif k == "radar":
                ts, pts = o
                ll = np.zeros((M_WP, NC))
                for t, p in zip(ts, pts):
                    x, y, before = pos_at(g, lx, ly, t)
                    r2 = (x - p[0]) ** 2 + (y - p[1]) ** 2
                    ll += -r2 / (2 * SIG_RADAR ** 2) - np.log(2 * np.pi * SIG_RADAR ** 2)
                    ll -= 30.0 * before
                logq[k] = -len(ts) * np.log(AREA)
            elif k == "range":
                sd = RANGE_REL * o
                ll = -(g["Dair"] - o) ** 2 / (2 * sd ** 2) - np.log(np.sqrt(2 * np.pi) * sd)
                ll = np.where(g["Dair"] > CLASSES[m]["R"], -60.0, ll)
                logq[k] = -np.log(200.0)
            elif k == "heading":
                th = np.arctan2(g["u2y"], g["u2x"])
                from scipy.special import i0e
                ll = KAPPA_HEAD * (np.cos(th - o) - 1) - np.log(2 * np.pi * i0e(KAPPA_HEAD))
                logq[k] = -np.log(2 * np.pi)
            elif k == "osint":
                Ltot = g["L1"] + g["L2"]
                ll = np.zeros((M_WP, NC))
                for p in o:
                    d1 = dist_point_seg(p[0], p[1], lx, ly, g["wx"], g["wy"])
                    d2 = dist_point_seg(p[0], p[1], g["wx"], g["wy"], 0.0, 0.0)
                    d = np.minimum(d1, d2)
                    ll += -d ** 2 / (2 * SIG_OSINT ** 2) - np.log(np.sqrt(2 * np.pi) * SIG_OSINT * Ltot)
                logq[k] = -len(o) * np.log(AREA)
            elif k == "eco":
                ll = np.where(ECO_CELL == o, np.log(ECO_ACC), np.log((1 - ECO_ACC) / (N_ECO - 1)))
                ll = np.broadcast_to(ll, (M_WP, NC))
                logq[k] = -np.log(N_ECO)
            out[k][m] = ll
    return out, logq


# --------------------------------------------------------------- fusion
def fuse(LL, logq, logpm, keys, mode="trace", priors=None, iters=15, tol=0.01):
    """Return cell posterior, r_hat, gamma for sources in keys.

    mode: 'trace' (robust + EM), 'fixed' (robust, r = prior mean),
          'naive' (r = 1).
    """
    priors = priors or PRIORS
    a = np.array([priors[k][0] for k in keys], float)
    b = np.array([priors[k][1] for k in keys], float)
    r = a / (a + b) if mode != "naive" else np.ones(len(keys))
    base = logpm[:, None, None] * np.ones((1, 1, NC), np.float32)   # broadcasts over waypoint nodes
    gam = np.zeros(len(keys))
    for it in range(iters if mode == "trace" else 1):
        terms = []
        tot = base.copy()
        for i, k in enumerate(keys):
            if mode == "naive":
                t = LL[k]
            else:
                t = np.logaddexp(np.log(r[i]) + LL[k], np.log1p(-r[i]) + logq[k])
            terms.append(t)
            tot = tot + t
        mx = tot.max()
        w = np.exp(tot - mx)
        w /= w.sum()
        if mode != "trace":
            break
        new = r.copy()
        for i, k in enumerate(keys):
            resp = np.exp(np.log(r[i]) + LL[k] - terms[i])
            gam[i] = float((w * resp).sum())
            new[i] = np.clip((a[i] - 1 + gam[i]) / (a[i] + b[i] - 1), 1e-3, 1 - 1e-3)
        done = np.max(np.abs(new - r)) < tol
        r = new
        if done:
            break
    post = w.sum(axis=(0, 1))
    return post / post.sum(), r, gam


def murphy(LL, logpm, keys):
    maps = []
    for k in keys:
        t = logpm[:, None, None] + LL[k]
        w = np.exp(t - t.max()).sum(axis=(0, 1))
        maps.append(w / w.sum())
    avg = np.mean(maps, axis=0)
    lp = len(keys) * np.log(avg + 1e-300)
    p = np.exp(lp - lp.max())
    return p / p.sum()


# -------------------------------------------------------------- metrics
LEVELS = [round(0.80 + 0.005 * i, 3) for i in range(40)] + [0.999]

def hpd(post, level=0.9):
    o = np.argsort(-post)
    c = np.cumsum(post[o])
    n = int(np.searchsorted(c, level) + 1)
    s = np.zeros(NC, bool)
    s[o[:n]] = True
    return s


def cell_of(x, y):
    i = int(np.clip((x + HALF) // CELL, 0, len(XS) - 1))
    j = int(np.clip((y + HALF) // CELL, 0, len(XS) - 1))
    return j * len(XS) + i


def disk(x, y, rad=20.0):
    return (CX - x) ** 2 + (CY - y) ** 2 <= rad ** 2


def lr_of(post, A):
    P = np.clip(post[A].sum(), 1e-12, 1 - 1e-12)
    p0 = A.sum() / NC
    return float((P / (1 - P)) / (p0 / (1 - p0))), float(P)


def evaluate(post, tr, rng_false):
    tc = cell_of(tr["lx"], tr["ly"])
    S90 = hpd(post, 0.9)
    S50 = hpd(post, 0.5)
    A_t = disk(tr["lx"], tr["ly"])
    d = rng_false.uniform(50, 150)
    a = rng_false.uniform(0, 2 * np.pi)
    fx = np.clip(tr["lx"] + d * np.cos(a), -HALF + 20, HALF - 20)
    fy = np.clip(tr["ly"] + d * np.sin(a), -HALF + 20, HALF - 20)
    A_f = disk(fx, fy)
    lrt, pt = lr_of(post, A_t)
    lrf, pf = lr_of(post, A_f)
    mx = np.argmax(post)
    # conformity score: posterior mass of cells at least as probable as the true cell
    hpd_mass = float(post[post >= post[tc]].sum())
    # area of the HPD region at a grid of levels, for conformal recalibration
    srt = np.cumsum(np.sort(post)[::-1])
    area_lv = [float((np.searchsorted(srt, lv) + 1) * CELL ** 2) for lv in LEVELS]
    return dict(cov90=bool(S90[tc]), cov50=bool(S50[tc]), hpd_mass=hpd_mass, area_lv=area_lv,
                area90=float(S90.sum() * CELL ** 2),
                logscore=float(np.log(post[tc] + 1e-300)),
                err_km=float(np.hypot(CX[mx] - tr["lx"], CY[mx] - tr["ly"])),
                lr_true=lrt, lr_false=lrf, p_true=pt, p_false=pf)


def breakdown(LL, logq, logpm, keys, A):
    for n in range(1, min(len(keys), 4)):
        for rem in combinations(keys, n):
            sub = [k for k in keys if k not in rem]
            p, _, _ = fuse(LL, logq, logpm, sub, "trace")
            if p[A].sum() < 0.5:
                return n, list(rem)
    return 4, []  # B(A) >= 4


# ---------------------------------------------------------------- trial
def run_trial(args):
    seed, exp, level = args
    rng = np.random.default_rng(seed)
    tr = make_truth(rng)
    force = ()
    if exp == "deception":
        force = ("gnss", "osint", "eco")
    ev = gen_evidence(tr, rng, force=force)
    corrupted = {k: False for k in ev}
    decoy = None
    if exp == "random":
        for k in list(ev):
            if rng.random() < level:
                corrupt_random(ev, k, rng)
                corrupted[k] = True
    elif exp == "deception":
        decoy = make_decoy(tr, rng)
        for k in ["gnss", "osint", "eco"][:level]:
            forge(ev, k, decoy, rng)
            corrupted[k] = True
    keys = [k for k in SRC if k in ev]
    pm = np.full(NM, 0.1)
    pm[tr["m"]] = 0.8
    logpm = np.log(pm)
    W_obs = tr["W"] + 3.6 * rng.standard_normal(2)
    Vs = [c["V"] for c in CLASSES]
    wp = waypoint_set(rng)
    LL, logq = loglik_arrays(ev, W_obs, wp, Vs)
    res = dict(seed=seed, exp=exp, level=level, m=tr["m"], keys=keys,
               corrupted=[corrupted[k] for k in keys])
    flat = {k: (1, 1) for k in SRC}
    for name, mode, pri in [("trace", "trace", None), ("flat", "trace", flat),
                            ("fixed", "fixed", None), ("naive", "naive", None)]:
        post, r, gam = fuse(LL, logq, logpm, keys, mode, priors=pri)
        res[name] = evaluate(post, tr, np.random.default_rng(seed + 7))
        if name == "trace":
            res["r_post"] = list(map(float, r))
            res["gamma"] = list(map(float, gam))
            post_trace = post
    res["murphy"] = evaluate(murphy(LL, logpm, keys), tr, np.random.default_rng(seed + 7))
    # best single source (oracle choice of the source with highest log score)
    best = None
    for k in keys:
        p, _, _ = fuse(LL, logq, logpm, [k], "naive")
        e = evaluate(p, tr, np.random.default_rng(seed + 7))
        if best is None or e["logscore"] > best["logscore"]:
            best = e
    res["single"] = best
    if exp == "deception":
        mx = int(np.argmax(post_trace))
        A = disk(CX[mx], CY[mx])
        bc, rem = breakdown(LL, logq, logpm, keys, A)
        tc = cell_of(tr["lx"], tr["ly"])
        res["breakdown"] = bc
        res["breakdown_removed"] = rem
        res["finding_correct"] = bool(A[tc])
        res["decoy_sep_km"] = float(np.hypot(decoy[0] - tr["lx"], decoy[1] - tr["ly"]))
    return res


def main():
    out = sys.argv[1]
    quick = "--quick" in sys.argv
    if "--clean" in sys.argv:
        jobs = [(100000 + i, "random", 0.0) for i in range(int(sys.argv[sys.argv.index("--clean") + 1]))]
        with Pool(4) as pool:
            res = pool.map(run_trial, jobs, chunksize=2)
        for m in ["trace", "naive", "single"]:
            print(m, "cov90", np.mean([r[m]["cov90"] for r in res]), "cov50", np.mean([r[m]["cov50"] for r in res]))
        return
    if "--calib" in sys.argv:
        # held-out calibration incidents for the conformal HPD level (seeds disjoint from the main run)
        n = int(sys.argv[sys.argv.index("--calib") + 1])
        levs = [0.0, 0.1, 0.25, 0.4]
        jobs = [(5000000 + i, "random", levs[i % 4]) for i in range(n)]
        t0 = time.time()
        with Pool(4) as pool:
            res = pool.map(run_trial, jobs, chunksize=2)
        with open(out + "/calib.json", "w") as f:
            json.dump(dict(meta=dict(n=n, runtime_s=time.time() - t0), trials=res), f)
        print("calib done", len(res), round(time.time() - t0, 1), "s")
        return
    n_rand = 6 if quick else 200
    n_dec = 4 if quick else 100
    jobs = []
    for li, lev in enumerate([0.0, 0.1, 0.25, 0.4]):
        jobs += [(100000 * (li + 1) + i, "random", lev) for i in range(n_rand)]
    for nf in [1, 2, 3]:
        jobs += [(900000 + 10000 * nf + i, "deception", nf) for i in range(n_dec)]
    t0 = time.time()
    with Pool(4) as pool:
        res = pool.map(run_trial, jobs, chunksize=2)
    meta = dict(cell_km=CELL, domain_km=2 * HALF, n_cells=NC, m_waypoints=M_WP,
                n_random_per_level=n_rand, n_deception_per_level=n_dec,
                runtime_s=time.time() - t0)
    with open(out + "/results.json", "w") as f:
        json.dump(dict(meta=meta, trials=res), f)
    print("done", len(res), "trials in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
