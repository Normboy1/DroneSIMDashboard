#!/usr/bin/env python3
"""Convert UIUC Propeller Data Site wind-tunnel files into flightsim propeller tables.

Source: J.B. Brandt, R.W. Deters, G.K. Ananda, O.D. Dantsker and M.S. Selig,
"UIUC Propeller Database", Vols 1-4, University of Illinois at Urbana-Champaign,
https://m-selig.ae.illinois.edu/props/propDB.html  (mirror used: github.com/amr120/UIUC_Propellers)

Each UIUC prop has a static test (CT, CP vs RPM at J = 0) and several advance-ratio sweeps
at fixed RPM (CT, CP vs J; the sweep is often split over two files at the same nominal RPM,
a low-J and a high-J run, which are merged here).

Usage:
    python tools/props/build_prop_tables.py <UIUC-propDB dir>
"""

import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "flightsim", "assets", "props"))
INCH = 0.0254

PROPS = {
    # name in flightsim       UIUC file stem       volume      diameter, pitch (in)  description
    "apce_13x6.5": ("apce_13x65", "volume-4", 13.0, 6.5,
                    "APC Thin Electric 13x6.5 (rigid, 2-blade). Closest measured UIUC prop to the "
                    "13x4.5 props of the Holybro X500 / PX4 x500 model."),
    "apcsf_10x4.7": ("apcsf_10x4.7", "volume-1", 10.0, 4.7,
                     "APC Slow Flyer 10x4.7 (rigid, 2-blade); typical F450-class quad prop."),
}


def read_table(path):
    rows = []
    with open(path) as f:
        for line in f:
            v = line.split()
            try:
                rows.append([float(x) for x in v])
            except ValueError:
                continue                 # header lines ("J CT CP eta", "RPM average = ...")
    return [r for r in rows if r]


def build(root, name, stem, vol, dia, pitch, desc):
    data = os.path.join(root, vol, "data")
    static = sorted(read_table(glob.glob(os.path.join(data, f"{stem}_static_*.txt"))[0]))
    sweeps = {}
    for p in sorted(glob.glob(os.path.join(data, f"{stem}_*_*.txt"))):
        m = re.search(r"_(\d{3,5})\.txt$", p)
        if "static" in p or "geom" in p or not m:
            continue
        rpm = int(m.group(1))
        key = round(rpm / 500) * 500            # merge low-J / high-J runs at the same nominal RPM
        for r in read_table(p):
            sweeps.setdefault(key, {})[round(r[0], 4)] = (r[1], r[2], rpm)
    sw = []
    for key in sorted(sweeps):
        pts = sorted(sweeps[key].items())
        rpms = [v[2] for _, v in pts]
        sw.append({"rpm": round(sum(rpms) / len(rpms)),
                   "J": [j for j, _ in pts], "CT": [v[0] for _, v in pts], "CP": [v[1] for _, v in pts]})
    return {
        "name": name, "description": desc,
        "diameter_m": round(dia * INCH, 4), "pitch_m": round(pitch * INCH, 4),
        "source": "UIUC Propeller Data Site (Brandt, Deters, Ananda, Dantsker, Selig), "
                  f"{vol}, files {stem}_*.txt; https://m-selig.ae.illinois.edu/props/propDB.html",
        "definitions": "J = V/(n D); CT = T/(rho n^2 D^4); CP = P/(rho n^3 D^5); n in rev/s",
        "static": {"rpm": [r[0] for r in static], "CT": [r[1] for r in static], "CP": [r[2] for r in static]},
        "sweeps": sw,
    }


def main():
    root = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    for name, spec in PROPS.items():
        t = build(root, name, *spec)
        with open(os.path.join(OUT, f"{name}.json"), "w") as f:
            json.dump(t, f, indent=1)
        print(f"{name}: static {len(t['static']['rpm'])} pts, sweeps at",
              [s["rpm"] for s in t["sweeps"]], "rpm")


if __name__ == "__main__":
    main()
