"""Scheduled fault injection.

A fault is declared in a scenario as::

    [[faults]]
    t = 20.0            # start time, s
    duration = 5.0      # optional; omitted = permanent
    type = "gps_dropout"

Every fault has ``activate`` and ``deactivate`` hooks operating on the live
simulation, so faults compose (e.g. a GPS glitch during a wind gust).
"""

from __future__ import annotations

from .sensors import CHANNELS


def _sensor_list(spec):
    s = spec.get("sensor")
    if s is None:
        raise ValueError(f"fault '{spec['type']}' requires 'sensor'")
    names = ["gyro", "accel"] if s == "imu" else [s]
    for n in names:
        if n not in CHANNELS:
            raise ValueError(f"unknown sensor '{s}' (expected one of imu, {', '.join(CHANNELS)})")
    return names


class Fault:
    type = "base"
    required: tuple = ()

    def __init__(self, spec: dict):
        self.spec = spec
        self.t = float(spec.get("t", 0.0))
        self.duration = spec.get("duration")
        self.end = None if self.duration is None else self.t + float(self.duration)
        self.active = False
        self.done = False
        for r in self.required:
            if r not in spec:
                raise ValueError(f"fault '{self.type}' requires '{r}'")

    def describe(self):
        extra = {k: v for k, v in self.spec.items() if k not in ("t", "type", "duration")}
        args = ", ".join(f"{k}={v}" for k, v in extra.items())
        dur = f" for {self.duration}s" if self.duration is not None else ""
        return f"{self.type}({args}){dur}"

    def activate(self, sim): ...

    def deactivate(self, sim): ...


class MotorFailure(Fault):
    """Motor loses thrust. ``efficiency`` 0 = dead motor, 0.7 = damaged prop."""
    type = "motor_failure"
    required = ("motor",)

    def activate(self, sim):
        m = int(self.spec["motor"])
        self._prev = sim.vehicle.motor_efficiency[m]
        sim.vehicle.motor_efficiency[m] = float(self.spec.get("efficiency", 0.0))

    def deactivate(self, sim):
        sim.vehicle.motor_efficiency[int(self.spec["motor"])] = self._prev


class SensorDropout(Fault):
    type = "sensor_dropout"

    def activate(self, sim):
        for n in _sensor_list(self.spec):
            sim.sensors.faults[n].dropout = True

    def deactivate(self, sim):
        for n in _sensor_list(self.spec):
            sim.sensors.faults[n].dropout = False


class GpsDropout(SensorDropout):
    type = "gps_dropout"

    def __init__(self, spec):
        super().__init__({**spec, "sensor": "gps"})


class SensorStuck(Fault):
    type = "sensor_stuck"

    def activate(self, sim):
        for n in _sensor_list(self.spec):
            sim.sensors.faults[n].stuck = True

    def deactivate(self, sim):
        for n in _sensor_list(self.spec):
            sim.sensors.faults[n].stuck = False


class SensorBias(Fault):
    """Additive offset: scalar or per-axis list (gps: NED metres)."""
    type = "sensor_bias"
    required = ("bias",)

    def activate(self, sim):
        for n in _sensor_list(self.spec):
            sim.sensors.faults[n].bias = self.spec["bias"]

    def deactivate(self, sim):
        for n in _sensor_list(self.spec):
            sim.sensors.faults[n].bias = None


class GpsGlitch(SensorBias):
    """Sudden GNSS position jump (multipath / spoofing)."""
    type = "gps_glitch"
    required = ("offset",)

    def __init__(self, spec):
        super().__init__({**spec, "sensor": "gps", "bias": spec.get("offset")})


class SensorNoise(Fault):
    type = "sensor_noise"
    required = ("scale",)

    def activate(self, sim):
        for n in _sensor_list(self.spec):
            sim.sensors.faults[n].noise_scale = float(self.spec["scale"])

    def deactivate(self, sim):
        for n in _sensor_list(self.spec):
            sim.sensors.faults[n].noise_scale = 1.0


class WindGust(Fault):
    type = "wind_gust"
    required = ("velocity",)

    def activate(self, sim):
        sim.wind.gust = tuple(float(v) for v in self.spec["velocity"])

    def deactivate(self, sim):
        sim.wind.gust = (0.0, 0.0, 0.0)


class BatteryDrop(Fault):
    """Sudden loss of charge (cell failure). ``soc`` = new state of charge."""
    type = "battery_drop"
    required = ("soc",)

    def activate(self, sim):
        sim.battery.soc = min(sim.battery.soc, float(self.spec["soc"]))


class PayloadChange(Fault):
    """Mass change in flight, e.g. payload release (negative) or pickup."""
    type = "payload_change"
    required = ("mass_delta",)

    def activate(self, sim):
        sim.vehicle.mass_delta += float(self.spec["mass_delta"])

    def deactivate(self, sim):
        sim.vehicle.mass_delta -= float(self.spec["mass_delta"])


class ActuatorFreeze(Fault):
    """Actuator bus failure: ESCs keep the last command, FSW output ignored."""
    type = "actuator_freeze"

    def activate(self, sim):
        sim.actuators_frozen = True

    def deactivate(self, sim):
        sim.actuators_frozen = False


class ActuatorDelay(Fault):
    """Extra transport delay between FSW output and ESCs (ms)."""
    type = "actuator_delay"
    required = ("ms",)

    def activate(self, sim):
        self._prev = sim.actuator_delay_ticks
        sim.actuator_delay_ticks = max(0, round(float(self.spec["ms"]) / 1000.0 * sim.controller_rate))

    def deactivate(self, sim):
        sim.actuator_delay_ticks = self._prev


class ExternalForce(Fault):
    """Constant world-frame force (N), e.g. tether pull or collision push."""
    type = "external_force"
    required = ("force",)

    def activate(self, sim):
        sim.extra_force = tuple(float(v) for v in self.spec["force"])

    def deactivate(self, sim):
        sim.extra_force = (0.0, 0.0, 0.0)


FAULT_TYPES = {cls.type: cls for cls in (
    MotorFailure, SensorDropout, GpsDropout, SensorStuck, SensorBias, GpsGlitch, SensorNoise,
    WindGust, BatteryDrop, PayloadChange, ActuatorFreeze, ActuatorDelay, ExternalForce)}


def build_fault(spec: dict) -> Fault:
    t = spec.get("type")
    if t not in FAULT_TYPES:
        raise ValueError(f"unknown fault type '{t}' (known: {', '.join(sorted(FAULT_TYPES))})")
    return FAULT_TYPES[t](spec)


class FaultSchedule:
    def __init__(self, specs):
        self.faults = [build_fault(s) for s in specs]

    def update(self, sim, t):
        """Activate/deactivate faults; returns list of (event, fault) transitions."""
        events = []
        for f in self.faults:
            if not f.active and not f.done and t + 1e-9 >= f.t:
                f.active = True
                f.activate(sim)
                events.append(("fault_start", f))
            if f.active and f.end is not None and t + 1e-9 >= f.end:
                f.active = False
                f.done = True
                f.deactivate(sim)
                events.append(("fault_end", f))
        return events

    def active_names(self):
        return [f.type for f in self.faults if f.active]
