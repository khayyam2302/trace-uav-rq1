"""Tier-2 real-log replay on public PX4 Flight Review logs.

Each real fixed-wing or VTOL mission flight becomes one incident:
  launch  = recorded home position,
  terminal point z = the point of the flight farthest from home
          (the flight is treated as if it ended there),
  evidence is derived from the real track up to z:
    radar   : 3 real positions in the middle 70% of the flight time, plus noise,
    range   : real air distance (integrated true airspeed) with 10% error,
    heading : real ground course over the last 10 s before z, plus 15 deg noise,
    OSINT   : 1-3 real positions with noise,
    GNSS    : the recorded home position with noise (the onboard log), or absent.
The environmental trace is not used (no real ecoregion data).

The inference model is unchanged (two-segment path, constant wind), so the
real tracks test it under model error. The grid is scaled to each flight:
80 x 80 cells over a square of half-width 2.5 d (d = launch distance), and
noise levels keep the Tier-1 ratios to the cell size.

Usage: python3 real_replay.py NPZ_DIR OUT.json
"""
import glob
import json
import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np

import trace_sim as T

SRC_R = ["gnss", "radar", "range", "heading", "osint"]
NGRID = 80
CONDS = ["log_intact", "no_log", "forged_log", "random25"]


def enu(lat, lon, lat0, lon0):
    R = 6371.0
    return np.radians(lon - lon0) * R * np.cos(np.radians(lat0)), np.radians(lat - lat0) * R


def load_incident(path):
    z = np.load(path)
    if not np.isfinite(z["home"]).all():
        return None
    lat0, lon0 = z["home"]
    x, y = enu(z["lat"], z["lon"], lat0, lon0)
    d = np.hypot(x, y)
    i = int(np.argmax(d))
    if d[i] < 1.0 or i < 120:
        return None
    k0 = int(np.argmax(d > 0.05))                      # first sample 50 m from home (take-off)
    k0 = max(0, k0 - 5)
    if i - k0 < 120:
        return None
    lx, ly = float(-x[i]), float(-y[i])                 # launch (home) relative to z
    sl = slice(k0, i + 1)
    t = z["t"][sl] / 3600.0                             # hours
    x, y = x[sl] - x[i], y[sl] - y[i]                   # z at the origin
    tas = z["tas"][sl]
    if not np.isfinite(tas).all() or np.nanmedian(tas) < 8:
        return None
    path_len = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
    dair = float(np.sum(tas[1:] * np.diff(t * 3600.0)) / 1000.0)   # km
    w = z["wind"] * 3.6 if np.isfinite(z["wind"]).all() else np.zeros(2)
    W = np.array([w[1], w[0]])                          # east, north in km/h
    return dict(id=os.path.basename(path)[:-4], t=t, x=x, y=y, lx=lx, ly=ly,
                d=float(np.hypot(lx, ly)), V=float(np.median(tas) * 3.6),
                dair=dair, tort=path_len / float(np.hypot(lx, ly)), W=W,
                T=float(t[-1] - t[0]), mav=str(z["mav"]))


def set_grid(inc):
    half = 2.5 * inc["d"]
    cell = 2 * half / NGRID
    T.CELL, T.HALF = cell, half
    T.XS = np.arange(-half + cell / 2, half, cell)
    cx, cy = np.meshgrid(T.XS, T.XS)
    T.CX, T.CY = cx.ravel(), cy.ravel()
    T.NC = T.CX.size
    T.AREA = (2 * half) ** 2
    T.SIG_GNSS = T.SIG_RADAR = 0.25 * cell
    T.SIG_OSINT = 0.75 * cell
    V = inc["V"]
    T.CLASSES = [dict(name="slow", V=0.6 * V, R=0.6 * V * 1.5),
                 dict(name="nominal", V=V, R=V * 1.5),
                 dict(name="fast", V=1.6 * V, R=1.6 * V * 1.5)]
    T.NM = 3
    return cell


def gen_evidence(inc, rng, cond):
    tt = inc["t"][-1] - inc["t"]                        # hours before impact
    n = len(tt)
    ev = {}
    if cond != "no_log" and (cond == "forged_log" or rng.random() < 0.6):
        ev["gnss"] = (inc["lx"] + T.SIG_GNSS * rng.standard_normal(), inc["ly"] + T.SIG_GNSS * rng.standard_normal())
    if rng.random() < 0.6 or cond == "forged_log":
        idx = np.sort(rng.integers(int(0.15 * n), int(0.85 * n), 3))
        ev["radar"] = (list(tt[idx]), [(inc["x"][j] + T.SIG_RADAR * rng.standard_normal(),
                                        inc["y"][j] + T.SIG_RADAR * rng.standard_normal()) for j in idx])
    ev["range"] = inc["dair"] * (1 + 0.10 * rng.standard_normal())
    if rng.random() < 0.9:
        k = max(0, n - 11)
        th = np.arctan2(inc["y"][-1] - inc["y"][k], inc["x"][-1] - inc["x"][k])
        ev["heading"] = float(th + np.deg2rad(15) * rng.standard_normal())
    if rng.random() < 0.8:
        idx = rng.integers(0, n, rng.integers(1, 4))
        ev["osint"] = [(inc["x"][j] + T.SIG_OSINT * rng.standard_normal(),
                        inc["y"][j] + T.SIG_OSINT * rng.standard_normal()) for j in idx]
    return ev


def corrupt(ev, k, rng):
    h = T.HALF
    if k == "gnss":
        ev[k] = tuple(rng.uniform(-h, h, 2))
    elif k == "radar":
        ts, pts = ev[k]
        ev[k] = (ts, [tuple(rng.uniform(-h, h, 2)) for _ in pts])
    elif k == "range":
        ev[k] = float(rng.uniform(0.05, 1.0) * max(c["R"] for c in T.CLASSES))
    elif k == "heading":
        ev[k] = float(rng.uniform(-np.pi, np.pi))
    elif k == "osint":
        ev[k] = [tuple(rng.uniform(-h, h, 2)) for _ in ev[k]]


DETOUR = os.environ.get("TRACE_DETOUR", "1") == "1"
LAMBDAS = [1.0, 1.5, 2.25, 3.4, 5.1]    # detour factor nodes (equal prior weight)
RADAR_TF = os.environ.get("TRACE_RADAR_TF", "0") == "1"   # time-free radar likelihood


def loglik_detour(ev, W_obs, wp, lams):
    """Likelihood arrays with a latent detour factor lambda >= 1.

    The aircraft follows the two-segment route but takes lambda times longer and
    flies lambda times the air distance (loiter, survey or indirect routing).
    Timing uses ground speed g/lambda; the range evidence is compared with
    lambda * D_air. Lambda nodes are stacked on the waypoint axis.
    """
    Vs = [c["V"] for c in T.CLASSES]
    drop = ("range", "radar") if RADAR_TF else ("range",)
    ev_nr = {k: v for k, v in ev.items() if k not in drop}
    parts, logq = [], {}
    for lam in lams:
        LL, lq = T.loglik_arrays(ev_nr, W_obs / lam, wp, [v / lam for v in Vs]) if ev_nr else ({}, {})
        LL = dict(LL)
        logq.update(lq)
        if RADAR_TF and "radar" in ev:
            # time-free radar: each fix is near the route, at an unknown time
            _, pts = ev["radar"]
            s_, h_ = wp
            rad_ll = np.empty((T.NM, T.M_WP, T.NC), np.float32)
            lx, ly = T.CX[None, :], T.CY[None, :]
            g = T.path_geometry(lx, ly, s_[:, None], h_[:, None], Vs[0], W_obs)
            Ltot = g["L1"] + g["L2"]
            ll = np.zeros((T.M_WP, T.NC))
            for pnt in pts:
                d1 = T.dist_point_seg(pnt[0], pnt[1], lx, ly, g["wx"], g["wy"])
                d2 = T.dist_point_seg(pnt[0], pnt[1], g["wx"], g["wy"], 0.0, 0.0)
                d = np.minimum(d1, d2)
                ll += -d ** 2 / (2 * T.SIG_RADAR ** 2) - np.log(np.sqrt(2 * np.pi) * T.SIG_RADAR * Ltot)
            rad_ll[:] = ll[None]
            LL["radar"] = rad_ll
            logq["radar"] = -len(pts) * np.log(T.AREA)
        if "range" in ev:
            o = ev["range"]
            sd = T.RANGE_REL * o
            rng_ll = np.empty((T.NM, T.M_WP, T.NC), np.float32)
            s_, h_ = wp
            for m in range(T.NM):
                g = T.path_geometry(T.CX[None, :], T.CY[None, :], s_[:, None], h_[:, None], Vs[m], W_obs)
                D = lam * g["Dair"]
                ll = -(D - o) ** 2 / (2 * sd ** 2) - np.log(np.sqrt(2 * np.pi) * sd)
                rng_ll[m] = np.where(D > T.CLASSES[m]["R"], -60.0, ll)
            LL["range"] = rng_ll
            logq["range"] = -np.log(max(c["R"] for c in T.CLASSES))
        parts.append(LL)
    keys = parts[0].keys()
    LLc = {k: np.concatenate([p[k] for p in parts], axis=1) for k in keys}
    return LLc, logq


def evaluate(post, inc, rng):
    cell = T.CELL
    ci = int(np.clip((inc["lx"] + T.HALF) // cell, 0, NGRID - 1))
    cj = int(np.clip((inc["ly"] + T.HALF) // cell, 0, NGRID - 1))
    tc = cj * NGRID + ci
    srt = np.cumsum(np.sort(post)[::-1])
    hpd_mass = float(post[post >= post[tc]].sum())
    area_lv = [float((np.searchsorted(srt, lv) + 1)) for lv in T.LEVELS]   # in cells
    rad = 5 * cell
    A_t = (T.CX - inc["lx"]) ** 2 + (T.CY - inc["ly"]) ** 2 <= rad ** 2
    dd = rng.uniform(12.5, 37.5) * cell
    a = rng.uniform(0, 2 * np.pi)
    fx = np.clip(inc["lx"] + dd * np.cos(a), -T.HALF + rad, T.HALF - rad)
    fy = np.clip(inc["ly"] + dd * np.sin(a), -T.HALF + rad, T.HALF - rad)
    A_f = (T.CX - fx) ** 2 + (T.CY - fy) ** 2 <= rad ** 2
    lrt, _ = T.lr_of(post, A_t)
    lrf, _ = T.lr_of(post, A_f)
    mx = int(np.argmax(post))
    S90 = T.hpd(post, 0.9)
    return dict(cov90=bool(S90[tc]), hpd_mass=hpd_mass, area90_cells=int(S90.sum()),
                area_lv_cells=area_lv, err_rel=float(np.hypot(T.CX[mx] - inc["lx"], T.CY[mx] - inc["ly"]) / inc["d"]),
                lr_true=lrt, lr_false=lrf)


def run(path):
    inc = load_incident(path)
    if inc is None:
        return None
    set_grid(inc)
    out = dict(id=inc["id"], d_km=inc["d"], tort=inc["tort"], V_kmh=inc["V"], dair_km=inc["dair"],
               mav=inc["mav"], cell_km=T.CELL, res={})
    seed = zlib.crc32(inc["id"].encode())
    for ci, cond in enumerate(CONDS):
        rng = np.random.default_rng([seed, ci])
        ev = gen_evidence(inc, rng, cond)
        if cond == "forged_log":
            rot = rng.uniform(np.pi / 3, np.pi) * rng.choice([-1, 1])
            c, s = np.cos(rot), np.sin(rot)
            dx, dy = c * inc["lx"] - s * inc["ly"], s * inc["lx"] + c * inc["ly"]
            ev["gnss"] = (dx + T.SIG_GNSS * rng.standard_normal(), dy + T.SIG_GNSS * rng.standard_normal())
        if cond == "random25":
            for k in list(ev):
                if rng.random() < 0.25:
                    corrupt(ev, k, rng)
        keys = [k for k in SRC_R if k in ev]
        logpm = np.log(np.array([0.1, 0.8, 0.1]))
        W_obs = inc["W"] + 3.6 * rng.standard_normal(2)
        wp = T.waypoint_set(rng)
        LL, logq = loglik_detour(ev, W_obs, wp, LAMBDAS if DETOUR else [1.0])
        r = dict(keys=keys)
        flat = {k: (1, 1) for k in T.SRC}
        for name, mode, pri in [("trace", "trace", None), ("flat", "trace", flat),
                                ("fixed", "fixed", None), ("naive", "naive", None)]:
            post, rr, _ = T.fuse(LL, logq, logpm, keys, mode, priors=pri)
            r[name] = evaluate(post, inc, np.random.default_rng([seed, ci, 7]))
            if name == "trace":
                r["r_post"] = dict(zip(keys, map(float, rr)))
        r["murphy"] = evaluate(T.murphy(LL, logpm, keys), inc, np.random.default_rng([seed, ci, 7]))
        out["res"][cond] = r
    return out


def main():
    files = sorted(glob.glob(os.path.join(sys.argv[1], "*.npz")))
    with Pool(4) as pool:
        res = [r for r in pool.map(run, files, chunksize=1) if r is not None]
    json.dump(dict(meta=dict(n_files=len(files), n_incidents=len(res), ngrid=NGRID,
                             levels=T.LEVELS), incidents=res), open(sys.argv[2], "w"))
    print("incidents", len(res), "of", len(files))


if __name__ == "__main__":
    main()
