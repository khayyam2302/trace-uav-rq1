"""Download and parse the public PX4 Flight Review logs used in Tier 2.

Reads the list of log ids in a candidates file (sim/revision/px4_candidates.json),
downloads each ULog from the public Flight Review CDN and writes one compact
NPZ per log with:
  t     : time in seconds from log start, resampled to 1 Hz
  lat, lon : GNSS position (deg), from vehicle_gps_position
  tas   : true airspeed (m/s), from airspeed_validated
  wind  : median estimated wind (north, east) in m/s, from wind / wind_estimate
  home  : first home position (lat, lon) from home_position, or NaN if absent
  mav   : vehicle type string ("Fixed Wing" or "VTOL")

Usage: python3 fetch_px4_logs.py CANDIDATES.json OUT_DIR
Requires: numpy, pyulog.
"""
import json
import os
import sys
import tempfile
import urllib.request

import numpy as np
from pyulog import ULog

URL = "https://cdn.logs.px4.io/{}.ulg"
TOPICS = ["vehicle_gps_position", "airspeed_validated", "wind", "wind_estimate", "home_position"]


def topic(ulog, name):
    for d in ulog.data_list:
        if d.name == name and d.multi_id == 0:
            return d.data
    return None


def parse(path, mav):
    ulog = ULog(path, TOPICS)
    gps = topic(ulog, "vehicle_gps_position")
    if gps is None:
        return None
    if "latitude_deg" in gps:
        la, lo = gps["latitude_deg"], gps["longitude_deg"]
    else:                                              # older logs store 1e-7 deg integers
        la, lo = gps["lat"] * 1e-7, gps["lon"] * 1e-7
    ts = gps["timestamp"].astype(float)
    t = np.arange(0.0, np.floor((ts[-1] - ts[0]) / 1e6) + 1.0)
    T = ts[0] + t * 1e6                                # 1 Hz grid in log time (us)
    lat, lon = np.interp(T, ts, la), np.interp(T, ts, lo)
    asv = topic(ulog, "airspeed_validated")
    tas = np.full_like(t, np.nan)
    if asv is not None:
        tas = np.interp(T, asv["timestamp"].astype(float), asv["true_airspeed_m_s"])
    wind = np.full(2, np.nan)
    for name in ("wind", "wind_estimate"):
        w = topic(ulog, name)
        if w is not None:
            wind = np.array([np.nanmedian(w["windspeed_north"]), np.nanmedian(w["windspeed_east"])])
            break
    hp = topic(ulog, "home_position")
    home = np.full(2, np.nan)
    if hp is not None and "lat" in hp:
        home = np.array([hp["lat"][0], hp["lon"][0]])
    return dict(t=t, lat=lat, lon=lon, tas=tas, wind=wind, home=home, mav=np.array(mav))


def main():
    cands = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for c in cands:
        dst = os.path.join(out, c["log_id"] + ".npz")
        if os.path.exists(dst):
            continue
        mav = "VTOL" if "VTOL" in c.get("mav_type", "") else "Fixed Wing"
        with tempfile.NamedTemporaryFile(suffix=".ulg") as f:
            try:
                urllib.request.urlretrieve(URL.format(c["log_id"]), f.name)
                r = parse(f.name, mav)
            except Exception as e:  # skip unreadable logs, as in the paper (399 of 400 parsed)
                print(c["log_id"], "failed:", type(e).__name__)
                continue
        if r is not None:
            np.savez_compressed(dst, **r)


if __name__ == "__main__":
    main()
