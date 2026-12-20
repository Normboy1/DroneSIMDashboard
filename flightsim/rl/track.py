"""Gate racing tracks.

A track is an ordered list of gates flown for one or more laps.  Coordinates are
NED like the rest of flightsim (``d`` is negative above the ground), so a gate at
``[10, 0, -3]`` is 10 m north and 3 m up.

Each gate is a square-ish frame.  ``yaw_deg`` is the direction the drone must fly
*through* it (0 = north, 90 = east).  ``width`` / ``height`` are the inner opening;
``frame`` is the border thickness that the drone can hit.

Tracks come from three places:

* built-ins (:data:`BUILTIN_TRACKS`): ``oval``, ``figure8``, ``slalom``, ``split_s``
* TOML files (``tracks/*.toml`` in the repository, see :func:`load_track`)
* the procedural generator :func:`random_track`, used for track randomisation
  during training so the policy learns to race *any* course, not one memorised line.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field


@dataclass
class Gate:
    pos: tuple                  # NED centre, m
    yaw_deg: float              # fly-through direction, deg from north
    width: float = 2.4          # inner opening, m (sized for an X500-class 0.8 m drone)
    height: float = 2.4
    frame: float = 0.25         # border thickness, m

    @property
    def normal(self):
        y = math.radians(self.yaw_deg)
        return (math.cos(y), math.sin(y), 0.0)


@dataclass
class Track:
    name: str
    gates: list = field(default_factory=list)
    laps: int = 2
    start_pos: tuple | None = None      # NED; default: 4 m before gate 0
    start_yaw_deg: float | None = None

    def start(self):
        g = self.gates[0]
        if self.start_pos is not None:
            pos = tuple(self.start_pos)
        else:
            n = g.normal
            pos = (g.pos[0] - 4.0 * n[0], g.pos[1] - 4.0 * n[1], g.pos[2])
        yaw = g.yaw_deg if self.start_yaw_deg is None else self.start_yaw_deg
        return pos, math.radians(yaw)

    @property
    def n_gates(self):
        return len(self.gates)

    def length(self):
        """Centre-line length of one lap, m."""
        pts = [g.pos for g in self.gates]
        return sum(math.dist(a, b) for a, b in zip(pts, pts[1:] + pts[:1]))

    def to_dict(self):
        return {"name": self.name, "laps": self.laps,
                "gates": [{"pos": list(g.pos), "yaw_deg": g.yaw_deg, "width": g.width,
                           "height": g.height, "frame": g.frame} for g in self.gates]}


def _loop_gates(points, width=2.4, height=2.4):
    """Gates at ``points`` facing along the loop's tangent (centred difference)."""
    n = len(points)
    gates = []
    for i, p in enumerate(points):
        a, b = points[i - 1], points[(i + 1) % n]
        yaw = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        gates.append(Gate(tuple(round(c, 3) for c in p), round(yaw, 2), width, height))
    return gates


def oval():
    pts = []
    for k in range(6):
        t = 2 * math.pi * k / 6
        pts.append((12 * math.cos(t), 7 * math.sin(t), -3.0))
    return Track("oval", _loop_gates(pts))


def figure8():
    """Lemniscate course: 8 gates; the two lobes cross at the origin with a 2 m height split."""
    pts = []
    for k in range(8):
        t = 2 * math.pi * (k + 0.5) / 8
        s = math.sin(t)
        n = 14 * math.cos(t) / (1 + s * s)
        e = 14 * math.sin(t) * math.cos(t) / (1 + s * s)
        d = -3.0 - 1.0 * math.sin(t)
        pts.append((n, e, d))
    return Track("figure8", _loop_gates(pts))


def slalom():
    pts = [(0, 0, -2.5), (8, 3, -3.5), (16, -3, -2.5), (24, 3, -3.5), (30, 0, -4.0),
           (24, -5, -2.5), (16, 1, -3.5), (8, -5, -2.5)]
    return Track("slalom", _loop_gates(pts))


def split_s():
    """Stacked gates: the drone dives from a high gate to one directly below it."""
    pts = [(0, 0, -3.0), (12, 4, -5.5), (20, 0, -6.0), (12, -4, -2.5), (4, -8, -2.0), (-6, -4, -3.0)]
    return Track("split_s", _loop_gates(pts))


BUILTIN_TRACKS = {"oval": oval, "figure8": figure8, "slalom": slalom, "split_s": split_s}


def random_track(rng, n_gates=None, radius=(7.0, 14.0), alt=(2.0, 5.0), name="random"):
    """Procedural closed course: gates scattered around a loop with random radius and height.

    ``rng`` is a :class:`random.Random` or a numpy Generator (anything with ``uniform``).
    """
    if n_gates is None:
        n_gates = int(rng.uniform(5, 9))
    base = [2 * math.pi * k / n_gates for k in range(n_gates)]
    jitter = math.pi / n_gates * 0.6
    sx, sy = rng.uniform(0.7, 1.3), rng.uniform(0.7, 1.3)
    rot = rng.uniform(-math.pi, math.pi)
    pts = []
    for t in base:
        t = t + rng.uniform(-jitter, jitter)
        r = rng.uniform(*radius)
        x, y = r * sx * math.cos(t), r * sy * math.sin(t)
        pts.append((x * math.cos(rot) - y * math.sin(rot), x * math.sin(rot) + y * math.cos(rot),
                    -rng.uniform(*alt)))
    if rng.uniform(0, 1) < 0.5:
        pts.reverse()
    return Track(name, _loop_gates(pts))


def load_track(spec) -> Track:
    """Built-in name, path to a ``.toml`` track file, or a dict.

    TOML format::

        name = "my_track"
        laps = 2
        [[gates]]
        pos = [0.0, 0.0, -3.0]     # NED, m
        yaw_deg = 0.0              # fly-through heading; omit to use the loop tangent
        width = 2.4                # optional
        height = 2.4               # optional
    """
    if isinstance(spec, Track):
        return spec
    if isinstance(spec, str) and spec in BUILTIN_TRACKS:
        return BUILTIN_TRACKS[spec]()
    if isinstance(spec, str):
        with open(spec, "rb") as f:
            spec = tomllib.load(f)
    gates_in = spec.get("gates") or []
    if len(gates_in) < 2:
        raise ValueError("a track needs at least two gates")
    pts = [tuple(float(c) for c in g["pos"]) for g in gates_in]
    tangent = _loop_gates(pts)
    gates = []
    for g, t in zip(gates_in, tangent):
        if len(g["pos"]) != 3:
            raise ValueError("gate pos must be [n, e, d]")
        if float(g["pos"][2]) >= 0:
            raise ValueError("gate centre must be above the ground (d < 0, NED)")
        gates.append(Gate(tuple(float(c) for c in g["pos"]), float(g.get("yaw_deg", t.yaw_deg)),
                          float(g.get("width", 2.4)), float(g.get("height", 2.4)),
                          float(g.get("frame", 0.25))))
    return Track(spec.get("name", "custom"), gates, int(spec.get("laps", 2)),
                 tuple(spec["start_pos"]) if "start_pos" in spec else None, spec.get("start_yaw_deg"))
