"""Sensor models: IMU, barometer, magnetometer, GNSS and battery monitor.

Each model has its own update rate, white noise, turn-on bias, bias random
walk and (for GNSS) correlated position error and latency.  Every channel
also carries a :class:`ChannelFault` that fault injection manipulates:
dropout, stuck-at-last-value, additive bias and noise scaling.

Sensor samples are delivered to flight software as plain dicts (see
``docs/protocol.md``).  A sensor appears in a step message only when it has
produced a new sample since the previous controller tick.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, fields

from .mathutil import (GRAVITY, derive_rng, isa_pressure, ned_to_geodetic,
                       q_rotate_inv)

CHANNELS = ("gyro", "accel", "baro", "mag", "gps", "battery")


@dataclass
class SensorParams:
    # IMU (delivered once per controller tick, averaged over the interval)
    gyro_noise_density: float = 0.0005      # rad/s/sqrt(Hz)  (incl. vibration)
    gyro_bias_sigma: float = 0.003          # rad/s turn-on bias
    gyro_bias_walk: float = 2e-5            # rad/s/sqrt(s)
    accel_noise_density: float = 0.01       # m/s^2/sqrt(Hz)
    accel_bias_sigma: float = 0.05          # m/s^2
    accel_bias_walk: float = 2e-4           # m/s^2/sqrt(s)
    accel_range: float = 16 * GRAVITY       # saturation
    gyro_range: float = math.radians(2000)
    # Barometer
    baro_rate: float = 50.0
    baro_noise: float = 0.12                # m
    baro_bias_walk: float = 0.02            # m/sqrt(s)
    # Magnetometer
    mag_rate: float = 50.0
    mag_noise: float = 0.004                # gauss
    mag_hard_iron: tuple = (0.0, 0.0, 0.0)  # gauss, body frame
    # GNSS
    gps_rate: float = 10.0
    gps_latency: float = 0.1                # s
    gps_noise_h: float = 0.3                # m, white
    gps_noise_v: float = 0.6                # m, white
    gps_drift_h: float = 0.8                # m, Gauss-Markov sigma
    gps_drift_tau: float = 60.0             # s
    gps_vel_noise: float = 0.08             # m/s
    gps_sats: int = 14
    # Battery monitor
    battery_rate: float = 10.0
    battery_voltage_noise: float = 0.02
    battery_current_noise: float = 0.15

    @classmethod
    def from_dict(cls, d: dict | None) -> "SensorParams":
        p = cls()
        for k, v in (d or {}).items():
            if not hasattr(p, k):
                raise ValueError(f"unknown sensor parameter '{k}'")
            setattr(p, k, tuple(v) if isinstance(v, list) else v)
        return p

    def to_dict(self):
        return {f.name: (list(getattr(self, f.name)) if isinstance(getattr(self, f.name), tuple)
                         else getattr(self, f.name)) for f in fields(self)}


class ChannelFault:
    __slots__ = ("dropout", "stuck", "bias", "noise_scale")

    def __init__(self):
        self.dropout = False
        self.stuck = False
        self.bias = None
        self.noise_scale = 1.0

    def apply_bias(self, values):
        if self.bias is None:
            return values
        b = self.bias
        if isinstance(b, (int, float)):
            return [v + b for v in values]
        return [v + bb for v, bb in zip(values, b)]


def _r(x, nd=6):
    return round(x, nd)


class SensorSuite:
    def __init__(self, params: SensorParams, env, seed: int, controller_rate: float):
        self.p = params
        self.env = env
        self.ctrl_rate = controller_rate
        self.faults = {c: ChannelFault() for c in CHANNELS}
        rng = {name: derive_rng(seed, "sensor." + name) for name in
               ("gyro", "accel", "baro", "mag", "gps", "battery")}
        self.rng = rng
        g = rng["gyro"].gauss
        a = rng["accel"].gauss
        self.gyro_bias = [g(0, params.gyro_bias_sigma) for _ in range(3)]
        self.accel_bias = [a(0, params.accel_bias_sigma) for _ in range(3)]
        self.baro_bias = 0.0
        self.gps_drift = [0.0, 0.0]
        # IMU accumulator (true values averaged over controller interval)
        self._acc_gyro = [0.0, 0.0, 0.0]
        self._acc_accel = [0.0, 0.0, 0.0]
        self._acc_n = 0
        self._next = {"baro": 0.0, "mag": 0.0, "gps": 0.0, "battery": 0.0}
        self._gps_queue = deque()
        self._last = {}
        self.latest = {}   # last delivered sample per sensor (for telemetry)

    # ------------------------------------------------------------- per physics step
    def accumulate(self, state, dt):
        """Integrate true inertial quantities at physics rate (anti-aliasing)."""
        acc = state.accel
        f_world = (acc[0], acc[1], acc[2] - GRAVITY)
        f_body = q_rotate_inv(state.q, f_world)
        w = state.omega
        ag, aa = self._acc_gyro, self._acc_accel
        for i in range(3):
            ag[i] += w[i]
            aa[i] += f_body[i]
        self._acc_n += 1
        # bias random walks
        p = self.p
        sq = math.sqrt(dt)
        gg, ga = self.rng["gyro"].gauss, self.rng["accel"].gauss
        for i in range(3):
            self.gyro_bias[i] += gg(0, p.gyro_bias_walk * sq)
            self.accel_bias[i] += ga(0, p.accel_bias_walk * sq)
        self.baro_bias += self.rng["baro"].gauss(0, p.baro_bias_walk * sq)
        if p.gps_drift_tau > 0:
            k = math.sqrt(2 * dt / p.gps_drift_tau) * p.gps_drift_h
            gr = self.rng["gps"].gauss
            for i in range(2):
                self.gps_drift[i] += -self.gps_drift[i] / p.gps_drift_tau * dt + k * gr(0, 1)

    # ------------------------------------------------------------- per controller tick
    def sample(self, t, state, battery):
        out = {}
        imu = self._sample_imu(t, state)
        if imu is not None:
            out["imu"] = imu
        for name, fn in (("baro", self._sample_baro), ("mag", self._sample_mag),
                         ("battery", self._sample_battery)):
            rate = getattr(self.p, name + "_rate")
            if t + 1e-9 >= self._next[name]:
                self._next[name] += 1.0 / rate
                s = fn(t, state, battery)
                if s is not None:
                    out[name] = s
        # GNSS: measured at its rate, delivered after latency
        if t + 1e-9 >= self._next["gps"]:
            self._next["gps"] += 1.0 / self.p.gps_rate
            self._gps_queue.append((t + self.p.gps_latency, self._measure_gps(t, state)))
        gps = None
        while self._gps_queue and self._gps_queue[0][0] <= t + 1e-9:
            gps = self._gps_queue.popleft()[1]
        if gps is not None:
            gps = self._apply_gps_faults(gps)
            if gps is not None:
                out["gps"] = gps
        self.latest.update(out)
        return out

    def _stuck_or(self, name, sample):
        f = self.faults[name]
        if f.stuck and name in self._last:
            s = dict(self._last[name])
            s["t"] = sample["t"]
            return s
        self._last[name] = sample
        return sample

    def _sample_imu(self, t, state):
        n = max(1, self._acc_n)
        gyro_true = [v / n for v in self._acc_gyro]
        accel_true = [v / n for v in self._acc_accel]
        if self._acc_n == 0:
            gyro_true = list(state.omega)
            accel_true = list(q_rotate_inv(state.q, (0.0, 0.0, -GRAVITY)))
        self._acc_gyro = [0.0, 0.0, 0.0]
        self._acc_accel = [0.0, 0.0, 0.0]
        self._acc_n = 0
        fg, fa = self.faults["gyro"], self.faults["accel"]
        if fg.dropout or fa.dropout:
            return None
        p = self.p
        sqf = math.sqrt(self.ctrl_rate)
        gg, ga = self.rng["gyro"].gauss, self.rng["accel"].gauss
        gyro = [gyro_true[i] + self.gyro_bias[i] + gg(0, p.gyro_noise_density * sqf * fg.noise_scale)
                for i in range(3)]
        accel = [accel_true[i] + self.accel_bias[i] + ga(0, p.accel_noise_density * sqf * fa.noise_scale)
                 for i in range(3)]
        gyro = [max(-p.gyro_range, min(p.gyro_range, v)) for v in fg.apply_bias(gyro)]
        accel = [max(-p.accel_range, min(p.accel_range, v)) for v in fa.apply_bias(accel)]
        if fg.stuck and "gyro" in self._last:
            gyro = self._last["gyro"]
        if fa.stuck and "accel" in self._last:
            accel = self._last["accel"]
        self._last["gyro"], self._last["accel"] = gyro, accel
        return {"t": _r(t), "gyro": [_r(v) for v in gyro], "accel": [_r(v) for v in accel]}

    def _sample_baro(self, t, state, battery):
        f = self.faults["baro"]
        if f.dropout:
            return None
        alt = self.env.home_alt - state.pos[2] + self.baro_bias + \
            self.rng["baro"].gauss(0, self.p.baro_noise * f.noise_scale)
        alt = f.apply_bias([alt])[0]
        s = {"t": _r(t), "alt": _r(alt, 3), "pressure": _r(isa_pressure(alt), 2), "temperature": 20.0}
        return self._stuck_or("baro", s)

    def _sample_mag(self, t, state, battery):
        f = self.faults["mag"]
        if f.dropout:
            return None
        b = q_rotate_inv(state.q, self.env.mag_field)
        g = self.rng["mag"].gauss
        hi = self.p.mag_hard_iron
        m = [b[i] + hi[i] + g(0, self.p.mag_noise * f.noise_scale) for i in range(3)]
        m = f.apply_bias(m)
        return self._stuck_or("mag", {"t": _r(t), "field": [_r(v) for v in m]})

    def _sample_battery(self, t, state, battery):
        f = self.faults["battery"]
        if f.dropout:
            return None
        g = self.rng["battery"].gauss
        v = battery.voltage + g(0, self.p.battery_voltage_noise * f.noise_scale)
        i = battery.current + g(0, self.p.battery_current_noise * f.noise_scale)
        v, i = f.apply_bias([v, i])
        s = {"t": _r(t), "voltage": _r(v, 3), "current": _r(max(0.0, i), 3),
             "remaining": _r(battery.soc, 4)}
        return self._stuck_or("battery", s)

    def _measure_gps(self, t, state):
        p = self.p
        g = self.rng["gps"].gauss
        n = state.pos[0] + self.gps_drift[0] + g(0, p.gps_noise_h)
        e = state.pos[1] + self.gps_drift[1] + g(0, p.gps_noise_h)
        d = state.pos[2] + g(0, p.gps_noise_v)
        vel = [state.vel[i] + g(0, p.gps_vel_noise) for i in range(3)]
        return {"t": t, "ned": [n, e, d], "vel": vel}

    def _apply_gps_faults(self, m):
        f = self.faults["gps"]
        env = self.env
        if f.dropout:
            return {"t": _r(m["t"]), "fix": 0, "sats": 2, "lat": None, "lon": None, "alt": None,
                    "vel": None, "eph": 99.0, "epv": 99.0}
        ned = m["ned"]
        if f.noise_scale != 1.0:
            g = self.rng["gps"].gauss
            extra = math.sqrt(max(0.0, f.noise_scale ** 2 - 1.0))
            ned = [ned[0] + g(0, self.p.gps_noise_h * extra), ned[1] + g(0, self.p.gps_noise_h * extra),
                   ned[2] + g(0, self.p.gps_noise_v * extra)]
        ned = f.apply_bias(ned)
        lat, lon, alt = ned_to_geodetic(ned[0], ned[1], ned[2], env.home_lat, env.home_lon, env.home_alt)
        s = {"t": _r(m["t"]), "fix": 3, "sats": self.p.gps_sats,
             "lat": _r(lat, 9), "lon": _r(lon, 9), "alt": _r(alt, 3),
             "vel": [_r(v, 4) for v in m["vel"]],
             "eph": _r(self.p.gps_noise_h * 1.5 * f.noise_scale, 2),
             "epv": _r(self.p.gps_noise_v * 1.5 * f.noise_scale, 2)}
        return self._stuck_or("gps", s)
