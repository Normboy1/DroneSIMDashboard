"""Pictures of the RL racing environment (needs matplotlib).

    python -m flightsim.rl.render runs/race --out runs/race/pictures
"""

from __future__ import annotations

import argparse
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection  # noqa: E402

from .ppo import Policy  # noqa: E402
from .train import evaluate  # noqa: E402
from .validate import fly  # noqa: E402

BG, PANEL, FG, DIM, ACC = "#0b0d12", "#12151c", "#d6dbe3", "#7d8696", "#19b3ff"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": "#2a303b", "axes.labelcolor": FG,
                     "xtick.color": DIM, "ytick.color": DIM, "text.color": FG, "axes.titlecolor": FG,
                     "axes.titleweight": "bold", "grid.color": "#232833"})


def gate_corners(g):
    y = math.radians(g.yaw_deg)
    lat = np.array([-math.sin(y), math.cos(y), 0.0])
    up = np.array([0, 0, 1.0])
    c = np.array([g.pos[0], g.pos[1], -g.pos[2]])
    w, h = g.width / 2, g.height / 2
    return np.array([c - w * lat - h * up, c + w * lat - h * up, c + w * lat + h * up, c - w * lat + h * up, c - w * lat - h * up])


def parse_log(path):
    rows = []
    pat = re.compile(r"it\s+(\d+)\s+steps\s+([\d.]+)M.*?level ([\d.]+)\s+return\s+([-\d.]+)\s+gates ([\d.]+)\s+success ([\d.]+)\s+crash ([\d.]+)"
                     r"(?:.*eval fig8 success ([\d.]+))?")
    for line in open(path):
        m = pat.search(line)
        if m:
            rows.append([float(x) if x is not None else np.nan for x in m.groups()])
    return np.array(rows)


def training_curves(log, out):
    d = parse_log(log)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ax[0].plot(d[:, 1], d[:, 3], color=ACC)
    ax[0].set_title("Mean episode return"); ax[0].set_xlabel("environment steps (millions)")
    ax[1].plot(d[:, 1], d[:, 5], color="#5aff7a", label="training episodes finished")
    ax[1].plot(d[:, 1], d[:, 6], color="#ff5a5a", label="training episodes crashed")
    ev = ~np.isnan(d[:, 7])
    ax[1].plot(d[ev, 1], d[ev, 7], "o-", color="#ffd24a", ms=3, label="figure-8 benchmark (2 laps)")
    ax[1].set_ylim(0, 1); ax[1].set_title("Success and crash rate"); ax[1].legend(facecolor=PANEL, edgecolor="#2a303b", fontsize=9)
    ax[1].set_xlabel("environment steps (millions)")
    ax[2].plot(d[:, 1], d[:, 2], color="#c88cff"); ax[2].set_ylim(-0.05, 1.05)
    ax[2].set_title("Curriculum: domain-randomisation level"); ax[2].set_xlabel("environment steps (millions)")
    for a in ax:
        a.grid(True, lw=0.5)
    fig.suptitle(f"PPO training, 256 parallel randomised drones: {d[-1, 1]:.1f} M steps on 4 CPU cores",
                 fontsize=14, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=100, facecolor=BG)
    plt.close(fig)


def hifi_flight(policy, out):
    res = fly(policy, "figure8", laps=2, wind=(2.0, 1.5, 0.0), turbulence=0.5, seed=3)
    tr, p, v = res["track"], res["trajectory"], res["speed"]
    fig = plt.figure(figsize=(17, 8))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.set_facecolor(BG)
    pts = np.column_stack([p[:, 0], p[:, 1], -p[:, 2]])
    lc = Line3DCollection(np.stack([pts[:-1], pts[1:]], 1), cmap="plasma", linewidths=2.2)
    lc.set_array(v[:-1]); ax.add_collection3d(lc)
    for i, g in enumerate(tr.gates):
        c = gate_corners(g)
        ax.plot(c[:, 0], c[:, 1], c[:, 2], color="#19e0ff" if i else "#ffd24a", lw=2.5)
        ax.plot([c[0, 0], c[0, 0]], [c[0, 1], c[0, 1]], [0, c[0, 2]], color="#333a46", lw=1)
        ax.plot([c[1, 0], c[1, 0]], [c[1, 1], c[1, 1]], [0, c[1, 2]], color="#333a46", lw=1)
        ax.text(*(c[2] + [0, 0, 0.6]), str(i + 1), color=FG, fontsize=10, weight="bold")
    ax.set_xlim(-16, 16); ax.set_ylim(-9, 9); ax.set_zlim(0, 6); ax.set_box_aspect((32, 18, 6), zoom=1.2)
    ax.view_init(elev=35, azim=-120); ax.invert_yaxis(); ax.set_axis_off()
    ax.set_title(f"Trained policy in full-fidelity flightsim X500: {res['result']}, {res['gates_passed']} gates, {res['time']:.1f} s",
                 fontsize=11)
    cb = fig.colorbar(lc, ax=ax, shrink=0.5); cb.set_label("speed (m/s)")
    # parallel randomised worlds
    ev = evaluate(policy, ["random"], episodes=9, level=1.0, laps=1, seed=11, record=True, random_start=False)
    for j in range(9):
        a = fig.add_axes([0.53 + (j % 3) * 0.155, 0.62 - (j // 3) * 0.27, 0.145, 0.24])
        a.set_facecolor(PANEL); a.set_xticks([]); a.set_yticks([])
        trk = ev["tracks"][j]
        for g in trk.gates:
            y = math.radians(g.yaw_deg); lat = np.array([-math.sin(y), math.cos(y)]) * g.width / 2
            a.plot([g.pos[1] - lat[1], g.pos[1] + lat[1]], [g.pos[0] - lat[0], g.pos[0] + lat[0]], color="#19e0ff", lw=2.5)
        t = ev["trajectories"][j]
        ok = ev["per_episode"]["success"][j]
        a.plot(t[:, 1], t[:, 0], color="#5aff7a" if ok else "#ff5a5a", lw=1.3)
        w = ev["wind"][j]
        a.set_title(f"wind {np.hypot(w[0], w[1]):.1f} m/s, mass {ev['mass'][j]:.2f} kg", fontsize=8, color=DIM)
        a.set_aspect("equal")
    fig.text(0.76, 0.9, "Unseen random courses, full domain randomisation (green = finished)", ha="center", fontsize=11,
             weight="bold")
    fig.suptitle("Shield-AI-style pipeline: train in fast parallel sim, then validate in the high-fidelity model", fontsize=14,
                 weight="bold")
    fig.savefig(out, dpi=100, facecolor=BG)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m flightsim.rl.render")
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.run_dir, "pictures")
    os.makedirs(out, exist_ok=True)
    pol = Policy.load(os.path.join(a.run_dir, "policy.npz"))
    log = os.path.join(a.run_dir, "train.log")
    if os.path.exists(log):
        training_curves(log, os.path.join(out, "training_curves.png"))
    hifi_flight(pol, os.path.join(out, "validation_flight.png"))
    print("wrote", out)


if __name__ == "__main__":
    main()
