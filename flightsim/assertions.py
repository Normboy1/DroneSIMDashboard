"""Pass/fail checks evaluated against ground truth while the simulation runs.

Assertions are streaming: ``update`` is called every controller tick and
records the *first* violation time, so a failing report points straight at
the moment things went wrong.  ``finalize`` produces the verdict.
"""

from __future__ import annotations

import math


class Assertion:
    type = "base"
    required: tuple = ()

    def __init__(self, spec: dict):
        self.spec = spec
        for r in self.required:
            if r not in spec:
                raise ValueError(f"assertion '{self.type}' requires '{r}'")
        self.name = spec.get("name") or self.default_name()
        self.start = float(spec.get("start", spec.get("after", 0.0)))
        self.end = float(spec.get("end", math.inf))
        self.failed_at = None
        self.message = ""

    def default_name(self):
        return self.type

    def in_window(self, t):
        return self.start - 1e-9 <= t <= self.end + 1e-9

    def fail(self, t, message):
        if self.failed_at is None:
            self.failed_at = t
            self.message = message

    def update(self, sim, t):
        pass

    def finalize(self, sim):
        return self.result(self.failed_at is None, self.message or "ok")

    def result(self, passed, message):
        return {"name": self.name, "type": self.type, "passed": bool(passed), "message": message,
                "t_fail": None if passed else self.failed_at, "spec": self.spec}


def _alt(sim):
    return -sim.vehicle.state.pos[2]


class NoCrash(Assertion):
    type = "no_crash"

    def update(self, sim, t):
        if sim.vehicle.crashed:
            self.fail(t, f"vehicle crashed: {sim.vehicle.crash_reason}")


class FswHealthy(Assertion):
    """No FSW crash/hang/exception, and no invalid actuator outputs."""
    type = "fsw_healthy"

    def update(self, sim, t):
        if sim.fsw_error is not None:
            self.fail(t, f"{sim.fsw_error.kind}: {str(sim.fsw_error).splitlines()[0]}")
        allowed = int(self.spec.get("max_invalid_outputs", 0))
        if sim.invalid_output_count > allowed:
            self.fail(t, f"invalid actuator output: {sim.first_invalid_output}")


class MaxTilt(Assertion):
    type = "max_tilt"
    required = ("limit_deg",)

    def default_name(self):
        return f"max_tilt<={self.spec['limit_deg']}deg"

    def update(self, sim, t):
        if self.in_window(t):
            tilt = math.degrees(sim.vehicle.state.tilt())
            if tilt > self.spec["limit_deg"]:
                self.fail(t, f"tilt {tilt:.1f} deg exceeded {self.spec['limit_deg']} deg")


class AltitudeRange(Assertion):
    type = "altitude_range"

    def default_name(self):
        return f"altitude_range[{self.spec.get('min', '-')},{self.spec.get('max', '-')}]"

    def update(self, sim, t):
        if not self.in_window(t):
            return
        a = _alt(sim)
        if "min" in self.spec and a < self.spec["min"]:
            self.fail(t, f"altitude {a:.2f} m below minimum {self.spec['min']} m")
        if "max" in self.spec and a > self.spec["max"]:
            self.fail(t, f"altitude {a:.2f} m above maximum {self.spec['max']} m")


class MaxSpeed(Assertion):
    type = "max_speed"
    required = ("limit",)

    def default_name(self):
        return f"max_speed<={self.spec['limit']}m/s"

    def update(self, sim, t):
        if self.in_window(t):
            v = sim.vehicle.state.vel
            s = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
            if s > self.spec["limit"]:
                self.fail(t, f"speed {s:.2f} m/s exceeded {self.spec['limit']} m/s")


class Geofence(Assertion):
    type = "geofence"
    required = ("radius",)

    def default_name(self):
        return f"geofence(r={self.spec['radius']}m)"

    def update(self, sim, t):
        c = self.spec.get("center", [0.0, 0.0])
        p = sim.vehicle.state.pos
        r = math.hypot(p[0] - c[0], p[1] - c[1])
        if r > self.spec["radius"]:
            self.fail(t, f"left geofence: {r:.1f} m from centre (limit {self.spec['radius']} m)")
        if "max_alt" in self.spec and _alt(sim) > self.spec["max_alt"]:
            self.fail(t, f"above geofence ceiling: {_alt(sim):.1f} m (limit {self.spec['max_alt']} m)")


def _dist_to(sim, target):
    p = sim.vehicle.state.pos
    return math.sqrt((p[0] - target[0]) ** 2 + (p[1] - target[1]) ** 2 + (-p[2] - target[2]) ** 2)


class Reach(Assertion):
    """Vehicle comes within ``tolerance`` of ``target`` [n, e, alt] before ``by``."""
    type = "reach"
    required = ("target",)

    def __init__(self, spec):
        super().__init__(spec)
        self.reached_at = None
        self.closest = math.inf

    def default_name(self):
        return f"reach{list(self.spec['target'])}"

    def update(self, sim, t):
        if self.reached_at is not None or t < self.start:
            return
        d = _dist_to(sim, self.spec["target"])
        self.closest = min(self.closest, d)
        if d <= self.spec.get("tolerance", 1.0):
            self.reached_at = t
        elif t > self.spec.get("by", math.inf):
            self.fail(t, f"did not reach target by t={self.spec['by']}s (closest {self.closest:.2f} m)")

    def finalize(self, sim):
        if self.reached_at is not None:
            return self.result(True, f"reached at t={self.reached_at:.2f}s")
        if self.failed_at is None:
            self.failed_at = sim.t
            self.message = f"never reached target (closest {self.closest:.2f} m)"
        return self.result(False, self.message)


class HoldPosition(Assertion):
    """Vehicle stays within ``tolerance`` of ``target`` during [start, end]."""
    type = "hold_position"
    required = ("target", "start", "end")

    def __init__(self, spec):
        super().__init__(spec)
        self.max_err = 0.0

    def default_name(self):
        return f"hold{list(self.spec['target'])}@[{self.spec['start']},{self.spec['end']}]"

    def update(self, sim, t):
        if self.in_window(t):
            d = _dist_to(sim, self.spec["target"])
            self.max_err = max(self.max_err, d)
            if d > self.spec.get("tolerance", 1.0):
                self.fail(t, f"position error {d:.2f} m exceeded {self.spec.get('tolerance', 1.0)} m")

    def finalize(self, sim):
        if sim.t < self.end and self.failed_at is None:
            self.fail(sim.t, f"simulation ended at {sim.t:.1f}s before hold window closed")
        if self.failed_at is None:
            return self.result(True, f"max error {self.max_err:.2f} m")
        return self.result(False, self.message)


class Landed(Assertion):
    """On the ground (not crashed), motors near idle, optionally near a point."""
    type = "landed"

    def __init__(self, spec):
        super().__init__(spec)
        self.checked = False

    def _check(self, sim, t):
        self.checked = True
        st = sim.vehicle.state
        if sim.vehicle.crashed:
            return self.fail(t, "vehicle crashed")
        if not st.on_ground:
            return self.fail(t, f"still airborne at t={t:.1f}s (altitude {-st.pos[2]:.2f} m)")
        if max(sim.motor_cmd) > self.spec.get("max_motor", 0.2):
            return self.fail(t, f"motors still spinning (max command {max(sim.motor_cmd):.2f})")
        if "near" in self.spec:
            n, e = self.spec["near"][:2]
            d = math.hypot(st.pos[0] - n, st.pos[1] - e)
            if d > self.spec.get("tolerance", 2.0):
                self.fail(t, f"landed {d:.2f} m from expected point (tolerance {self.spec.get('tolerance', 2.0)} m)")

    def update(self, sim, t):
        if not self.checked and "by" in self.spec and t >= self.spec["by"]:
            self._check(sim, t)

    def finalize(self, sim):
        if not self.checked:
            self._check(sim, sim.t)
        return super().finalize(sim)


class BatteryMin(Assertion):
    type = "battery_min"
    required = ("limit",)

    def update(self, sim, t):
        if sim.battery.soc < self.spec["limit"]:
            self.fail(t, f"battery {sim.battery.soc * 100:.1f}% below {self.spec['limit'] * 100:.0f}%")


class EventEmitted(Assertion):
    """FSW reports event ``name`` (within [after, by])."""
    type = "event"
    required = ("name",)

    def default_name(self):
        return f"event:{self.spec['name']}"

    def finalize(self, sim):
        times = [e["t"] for e in sim.events if e["kind"] == "fsw_event" and e["name"] == self.spec["name"]]
        times = [t for t in times if self.start - 1e-9 <= t <= self.spec.get("by", math.inf) + 1e-9]
        if times:
            return self.result(True, f"emitted at t={times[0]:.2f}s")
        self.failed_at = self.spec.get("by", sim.t)
        return self.result(False, f"event '{self.spec['name']}' not emitted"
                           + (f" by t={self.spec['by']}s" if "by" in self.spec else ""))


class NoEvent(Assertion):
    type = "no_event"
    required = ("name",)

    def default_name(self):
        return f"no_event:{self.spec['name']}"

    def finalize(self, sim):
        for e in sim.events:
            if e["kind"] == "fsw_event" and e["name"] == self.spec["name"] and self.in_window(e["t"]):
                self.failed_at = e["t"]
                return self.result(False, f"event '{self.spec['name']}' emitted at t={e['t']:.2f}s")
        return self.result(True, "ok")


class ModeReached(Assertion):
    type = "mode"
    required = ("mode",)

    def default_name(self):
        return f"mode:{self.spec['mode']}"

    def finalize(self, sim):
        for e in sim.events:
            if e["kind"] == "mode" and e["name"] == self.spec["mode"] and \
                    self.start - 1e-9 <= e["t"] <= self.spec.get("by", math.inf) + 1e-9:
                return self.result(True, f"entered at t={e['t']:.2f}s")
        self.failed_at = self.spec.get("by", sim.t)
        return self.result(False, f"mode '{self.spec['mode']}' never entered")


class MaxCompute(Assertion):
    """Wall-clock FSW step time budget (not deterministic: host dependent)."""
    type = "max_compute_ms"
    required = ("limit",)

    def finalize(self, sim):
        ts = sorted(sim.compute_times)
        if not ts:
            return self.result(True, "no samples")
        pct = float(self.spec.get("percentile", 99.0))
        v = ts[min(len(ts) - 1, int(len(ts) * pct / 100.0))] * 1000.0
        if v > self.spec["limit"]:
            self.failed_at = sim.t
            return self.result(False, f"p{pct:g} step time {v:.3f} ms > {self.spec['limit']} ms")
        return self.result(True, f"p{pct:g} step time {v:.3f} ms")


ASSERTION_TYPES = {cls.type: cls for cls in (
    NoCrash, FswHealthy, MaxTilt, AltitudeRange, MaxSpeed, Geofence, Reach, HoldPosition, Landed,
    BatteryMin, EventEmitted, NoEvent, ModeReached, MaxCompute)}


def build_assertion(spec: dict) -> Assertion:
    t = spec.get("type")
    if t not in ASSERTION_TYPES:
        raise ValueError(f"unknown assertion type '{t}' (known: {', '.join(sorted(ASSERTION_TYPES))})")
    return ASSERTION_TYPES[t](spec)
