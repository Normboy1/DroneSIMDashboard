"""Propeller performance from measured wind-tunnel data.

Tables live in ``flightsim/assets/props/<name>.json`` (built from the UIUC Propeller
Data Site by ``tools/props/build_prop_tables.py``).  The model:

* static coefficients ``CT0(rpm)``, ``CP0(rpm)`` interpolated from the static test;
* the advance-ratio dependence ``CT(J) - CT(0)`` taken from the measured J-sweeps,
  interpolated in RPM between sweeps (Reynolds-number effects);
* between J = 0 and the first measured sweep point the curve is blended linearly from the
  static value; beyond the last point it is extrapolated linearly (windmilling side);
* ``J < 0`` (descending into the rotor's own wake) uses the static value: vortex-ring
  state is **not** modelled.

Forces: ``T = CT rho n^2 D^4``, shaft power ``P = CP rho n^3 D^5``,
reaction torque ``Q = P / omega = CP rho n^2 D^5 / (2 pi)`` (n in rev/s).
"""

from __future__ import annotations

import bisect
import json
import math
import os

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
_CACHE: dict = {}


def asset_path(kind: str, name: str) -> str:
    """Resolve an asset name (``apce_13x6.5``) or an explicit path to a file."""
    if os.path.sep in name or name.endswith(".json"):
        return name
    if kind == "props":
        return os.path.join(ASSETS, "props", f"{name}.json")
    return os.path.join(ASSETS, name, f"{name}_{kind}.json")


def _interp(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, x)
    x0, x1 = xs[i - 1], xs[i]
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - x0) / (x1 - x0)


class PropTable:
    def __init__(self, data: dict):
        self.name = data["name"]
        self.diameter = data["diameter_m"]
        self.source = data.get("source", "")
        st = data["static"]
        self.s_rpm, self.s_ct, self.s_cp = st["rpm"], st["CT"], st["CP"]
        self.sweeps = []
        for s in sorted(data["sweeps"], key=lambda s: s["rpm"]):
            ct0 = _interp(self.s_rpm, self.s_ct, s["rpm"])
            cp0 = _interp(self.s_rpm, self.s_cp, s["rpm"])
            J = [0.0] + list(s["J"])
            dct = [0.0] + [c - ct0 for c in s["CT"]]
            dcp = [0.0] + [c - cp0 for c in s["CP"]]
            self.sweeps.append((s["rpm"], J, dct, dcp))
        self.sweep_rpm = [s[0] for s in self.sweeps]

    @classmethod
    def load(cls, name: str) -> "PropTable":
        path = asset_path("props", name)
        if path not in _CACHE:
            with open(path) as f:
                _CACHE[path] = cls(json.load(f))
        return _CACHE[path]

    @staticmethod
    def _delta(sweep, J):
        _, js, dct, dcp = sweep
        if J <= js[-1]:
            return _interp(js, dct, J), _interp(js, dcp, J)
        # linear extrapolation past the last measured advance ratio
        k = (J - js[-1]) / (js[-1] - js[-2])
        return dct[-1] + k * (dct[-1] - dct[-2]), dcp[-1] + k * (dcp[-1] - dcp[-2])

    def coeffs(self, J: float, rpm: float):
        """Return (CT, CP) at advance ratio J and rotational speed rpm."""
        ct = _interp(self.s_rpm, self.s_ct, rpm)
        cp = _interp(self.s_rpm, self.s_cp, rpm)
        if J <= 0.0 or not self.sweeps:
            return ct, cp
        rs = self.sweep_rpm
        if rpm <= rs[0] or len(rs) == 1:
            dct, dcp = self._delta(self.sweeps[0], J)
        elif rpm >= rs[-1]:
            dct, dcp = self._delta(self.sweeps[-1], J)
        else:
            i = bisect.bisect_right(rs, rpm)
            a, b = self._delta(self.sweeps[i - 1], J), self._delta(self.sweeps[i], J)
            f = (rpm - rs[i - 1]) / (rs[i] - rs[i - 1])
            dct, dcp = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
        return max(-0.1, ct + dct), max(-0.05, cp + dcp)

    def performance(self, omega: float, v_axial: float, rho: float):
        """Thrust (N), reaction torque (N m) and shaft power (W) at rotor speed omega (rad/s)
        with axial inflow v_axial (m/s, positive = air flowing through the disk from the front,
        i.e. climbing)."""
        if omega <= 1e-6:
            return 0.0, 0.0, 0.0
        n = omega / (2.0 * math.pi)
        D = self.diameter
        ct, cp = self.coeffs(v_axial / (n * D), n * 60.0)
        rn2 = rho * n * n
        thrust = ct * rn2 * D ** 4
        power = cp * rn2 * n * D ** 5
        return thrust, power / omega, power

    def static_thrust(self, omega: float, rho: float = 1.225) -> float:
        return self.performance(omega, 0.0, rho)[0]

    def omega_for_thrust(self, thrust: float, rho: float = 1.225) -> float:
        """Static rotor speed (rad/s) producing ``thrust`` (bisection)."""
        lo, hi = 0.0, 5000.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self.static_thrust(mid, rho) < thrust:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


class BodyAero:
    """Airframe force/moment coefficients over the sphere of relative-wind directions,
    from a CFD sweep (``tools/cfd/x500_aero_sweep.py``).  F = q CF(d), M = q CM(d) with d
    the unit air velocity relative to the body (FRD) and q = rho |v|^2 / 2."""

    def __init__(self, data: dict):
        self.source = data.get("solver", "")
        grid = {}
        for s in data["samples"]:
            dx, dy, dz = s["direction"]
            el = round(math.degrees(math.asin(max(-1.0, min(1.0, dz)))))
            az = round(math.degrees(math.atan2(dy, dx))) if abs(el) < 89 else None
            grid[(el, az)] = (tuple(s["CF"]), tuple(s["CM"]))
        self.els = sorted({k[0] for k in grid})
        self.azs = sorted({k[1] for k in grid if k[1] is not None})
        self.grid = grid

    @classmethod
    def load(cls, name: str) -> "BodyAero":
        path = asset_path("aero", name)
        if path not in _CACHE:
            with open(path) as f:
                _CACHE[path] = cls(json.load(f))
        return _CACHE[path]

    def _at(self, el, az):
        if (el, None) in self.grid:
            return self.grid[(el, None)]
        azs = self.azs
        if az <= azs[0]:
            return self.grid[(el, azs[0])]
        if az >= azs[-1]:
            return self.grid[(el, azs[-1])]
        i = bisect.bisect_right(azs, az)
        f = (az - azs[i - 1]) / (azs[i] - azs[i - 1])
        a, b = self.grid[(el, azs[i - 1])], self.grid[(el, azs[i])]
        return tuple(tuple(x + f * (y - x) for x, y in zip(a[j], b[j])) for j in (0, 1))

    def coeffs(self, d):
        """(CF, CM) for unit direction d (air velocity relative to body, FRD)."""
        dx, dy, dz = d
        sx = -1.0 if dx < 0.0 else 1.0
        sy = -1.0 if dy < 0.0 else 1.0
        el = math.degrees(math.asin(max(-1.0, min(1.0, dz))))
        az = math.degrees(math.atan2(abs(dy), abs(dx)))
        els = self.els
        if el <= els[0]:
            cf, cm = self._at(els[0], az)
        elif el >= els[-1]:
            cf, cm = self._at(els[-1], az)
        else:
            i = bisect.bisect_right(els, el)
            f = (el - els[i - 1]) / (els[i] - els[i - 1])
            a, b = self._at(els[i - 1], az), self._at(els[i], az)
            cf = tuple(x + f * (y - x) for x, y in zip(a[0], b[0]))
            cm = tuple(x + f * (y - x) for x, y in zip(a[1], b[1]))
        # mirror symmetry: reflecting x (or y) flips that force component; moments are
        # pseudo-vectors, so the *other* two components flip.
        return ((sx * cf[0], sy * cf[1], cf[2]), (sy * cm[0], sx * cm[1], sx * sy * cm[2]))

    def wrench(self, v_air_body, rho):
        """Force and moment (body FRD) for air velocity relative to the body."""
        vx, vy, vz = v_air_body
        v2 = vx * vx + vy * vy + vz * vz
        if v2 < 1e-8:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        v = math.sqrt(v2)
        cf, cm = self.coeffs((vx / v, vy / v, vz / v))
        q = 0.5 * rho * v2
        return (q * cf[0], q * cf[1], q * cf[2]), (q * cm[0], q * cm[1], q * cm[2])
