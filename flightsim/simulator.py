"""The lockstep simulation loop."""

from __future__ import annotations

import math
import time
from collections import deque

from . import __version__
from .assertions import build_assertion
from .environment import Battery, BatteryParams, EnvironmentParams, Wind
from .faults import FaultSchedule
from .fsw import PROTOCOL_VERSION, FSWAdapter, FSWError, validate_actuators
from .mathutil import geodetic_to_ned, q_to_euler
from .scenario import DEFAULT_SIM, scenario_seed
from .sensors import SensorParams, SensorSuite
from .telemetry import Recorder
from .vehicle import Quadrotor, VehicleParams

DEFAULT_ASSERTIONS = ({"type": "no_crash"}, {"type": "fsw_healthy"})


class Simulation:
    def __init__(self, scenario: dict, fsw: FSWAdapter, seed: int | None = None, randomized: dict | None = None):
        self.scenario = scenario
        self.fsw = fsw
        self.seed = scenario_seed(scenario) if seed is None else int(seed)
        self.randomized = randomized or {}
        meta = scenario.get("scenario", {})
        self.name = meta.get("name", "unnamed")
        self.duration = float(meta.get("duration", 30.0))

        cfg = {**DEFAULT_SIM, **scenario.get("sim", {})}
        self.cfg = cfg
        self.physics_rate = int(cfg["physics_rate"])
        self.controller_rate = int(cfg["controller_rate"])
        self.log_rate = int(cfg["log_rate"])
        self.dt = 1.0 / self.physics_rate
        self.ctrl_every = self.physics_rate // self.controller_rate
        self.log_every = self.physics_rate // self.log_rate

        self.vparams = VehicleParams.from_dict(scenario.get("vehicle"))
        self.env = EnvironmentParams.from_dict(scenario.get("environment"))
        self.bparams = BatteryParams.from_dict(scenario.get("battery"))
        self.sparams = SensorParams.from_dict(scenario.get("sensors"))
        # What the FSW is *told* about the airframe (pre-randomisation nominal values)
        self.nominal_vehicle = scenario.get("_nominal_vehicle") or self.vparams.to_dict()

        init = scenario.get("initial", {})
        n, e, alt = (list(init.get("pos", [0.0, 0.0, 0.0])) + [0.0, 0.0, 0.0])[:3]
        self.vehicle = Quadrotor(self.vparams, math.radians(init.get("yaw_deg", 0.0)), (n, e, -alt))
        self.wind = Wind(self.env, self.seed)
        self.vehicle.air_density = self.env.air_density
        self.battery = Battery(self.bparams, self.vparams.prop_diameter, self.env.air_density)
        self.sensors = SensorSuite(self.sparams, self.env, self.seed, self.controller_rate)
        self.faults = FaultSchedule(scenario.get("faults", []))
        self.commands = deque(sorted(scenario.get("commands", []), key=lambda c: c["t"]))

        specs = list(scenario.get("assert", []))
        if meta.get("default_asserts", True):
            present = {s["type"] for s in specs}
            specs = [dict(d) for d in DEFAULT_ASSERTIONS if d["type"] not in present] + specs
        self.assertions = [build_assertion(s) for s in specs]

        # actuator path
        self.motor_cmd = [0.0, 0.0, 0.0, 0.0]
        self.actuator_delay_ticks = round(cfg["actuator_delay_ms"] / 1000.0 * self.controller_rate)
        self._act_queue = deque()
        self.actuators_frozen = False
        self.extra_force = (0.0, 0.0, 0.0)

        # FSW bookkeeping
        self.fsw_info = {}
        self.fsw_error: FSWError | None = None
        self.invalid_output_count = 0
        self.first_invalid_output = None
        self.compute_times: list[float] = []
        self.fsw_log: dict = {}
        self.fsw_mode = None
        self.fsw_output: list = []

        self.events: list = []
        self.telemetry = Recorder()
        self.t = 0.0
        self.stop_at = None
        self.wall_time = 0.0
        self._crash_logged = False

    # ------------------------------------------------------------------ helpers
    def event(self, kind, name, detail=""):
        self.events.append({"t": round(self.t, 4), "kind": kind, "name": name, "detail": detail})

    def _init_message(self):
        return {
            "type": "init",
            "protocol": PROTOCOL_VERSION,
            "simulator": f"flightsim {__version__}",
            "scenario": self.name,
            "seed": self.seed,
            "controller_rate": self.controller_rate,
            "home": {"lat": self.env.home_lat, "lon": self.env.home_lon, "alt": self.env.home_alt},
            "vehicle": self.nominal_vehicle,
            "battery": {"cells": self.bparams.cells, "capacity_mah": self.bparams.capacity_mah},
            "motors": {"count": 4, "layout": "quad_x",
                       "order": ["front_right_ccw", "rear_left_ccw", "front_left_cw", "rear_right_cw"]},
            "params": self.scenario.get("fsw", {}).get("params", {}),
        }

    def _fsw_failed(self, err: FSWError):
        self.fsw_error = err
        self.event("fsw_error", err.kind, str(err)[:2000])
        # ESC signal-loss behaviour: motors stop.
        self.motor_cmd = [0.0, 0.0, 0.0, 0.0]
        self._act_queue.clear()
        self.stop_at = min(self.stop_at or math.inf, self.t + 3.0)

    def _collect_output(self):
        for line in self.fsw.drain_output():
            self.fsw_output.append([round(self.t, 4), line])

    # ------------------------------------------------------------------ controller tick
    def _controller_tick(self, seq):
        t = self.t
        sensors = self.sensors.sample(t, self.vehicle.state, self.battery)
        cmds = []
        while self.commands and self.commands[0]["t"] <= t + 1e-9:
            c = dict(self.commands.popleft())
            c.pop("t", None)
            cmds.append(c)
            detail = ", ".join(f"{k}={v}" for k, v in c.items() if k != "cmd")
            self.event("command", c["cmd"], detail)
        if self.fsw_error is not None:
            return
        msg = {"type": "step", "seq": seq, "t": round(t, 6), "sensors": sensors, "commands": cmds}
        if self.cfg["provide_truth"]:
            st = self.vehicle.state
            msg["truth"] = {"pos": list(st.pos), "vel": list(st.vel), "q": list(st.q),
                            "omega": list(st.omega), "on_ground": st.on_ground}
        t0 = time.perf_counter()
        try:
            reply = self.fsw.step(msg)
        except FSWError as err:
            self._collect_output()
            self._fsw_failed(err)
            return
        self.compute_times.append(time.perf_counter() - t0)
        self._collect_output()
        self._handle_reply(reply)

    def _handle_reply(self, reply):
        motors, problems = validate_actuators(reply)
        if problems:
            self.invalid_output_count += 1
            if self.first_invalid_output is None:
                self.first_invalid_output = f"t={self.t:.3f}s: " + "; ".join(problems)
            if self.invalid_output_count <= 20:
                self.event("invalid_output", "actuators", "; ".join(problems))
        if motors is not None and not self.actuators_frozen:
            self._act_queue.append(motors)
        while len(self._act_queue) > self.actuator_delay_ticks:
            self.motor_cmd = self._act_queue.popleft()
        if not isinstance(reply, dict):
            return
        mode = reply.get("mode")
        if mode is not None and mode != self.fsw_mode:
            self.fsw_mode = mode
            self.event("mode", str(mode))
        for ev in reply.get("events") or []:
            self.event("fsw_event", str(ev))
        for txt in reply.get("text") or []:
            self.event("fsw_text", str(txt)[:500])
        log = reply.get("log")
        if isinstance(log, dict):
            flat = {}
            for k, v in log.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    flat[k] = float(v)
                elif isinstance(v, bool):
                    flat[k] = float(v)
                elif isinstance(v, list):
                    for i, x in enumerate(v[:16]):
                        if isinstance(x, (int, float)):
                            flat[f"{k}[{i}]"] = float(x)
            self.fsw_log = flat

    # ------------------------------------------------------------------ logging
    def _log(self):
        st = self.vehicle.state
        roll, pitch, yaw = q_to_euler(st.q)
        v = st.vel
        w = self.wind.velocity
        d = math.degrees
        row = {
            "t": round(self.t, 4),
            "pos_n": st.pos[0], "pos_e": st.pos[1], "alt": -st.pos[2],
            "vel_n": v[0], "vel_e": v[1], "vel_d": v[2],
            "speed": math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2),
            "roll": d(roll), "pitch": d(pitch), "yaw": d(yaw), "tilt": d(st.tilt()),
            "rate_p": d(st.omega[0]), "rate_q": d(st.omega[1]), "rate_r": d(st.omega[2]),
            "motor_cmd[0]": self.motor_cmd[0], "motor_cmd[1]": self.motor_cmd[1],
            "motor_cmd[2]": self.motor_cmd[2], "motor_cmd[3]": self.motor_cmd[3],
            "thrust[0]": self.vehicle.thrusts[0], "thrust[1]": self.vehicle.thrusts[1],
            "thrust[2]": self.vehicle.thrusts[2], "thrust[3]": self.vehicle.thrusts[3],
            "battery_v": self.battery.voltage, "battery_a": self.battery.current,
            "battery_soc": self.battery.soc,
            "wind_n": w[0], "wind_e": w[1], "wind_d": w[2],
            "on_ground": st.on_ground,
            "fsw_step_ms": self.compute_times[-1] * 1000.0 if self.compute_times else None,
            "faults_active": len(self.faults.active_names()),
        }
        gps = self.sensors.latest.get("gps")
        if gps and gps.get("lat") is not None:
            gn, ge, gd = geodetic_to_ned(gps["lat"], gps["lon"], gps["alt"],
                                         self.env.home_lat, self.env.home_lon, self.env.home_alt)
            row.update({"sensor.gps_n": gn, "sensor.gps_e": ge, "sensor.gps_alt": -gd})
        else:
            row.update({"sensor.gps_n": None, "sensor.gps_e": None, "sensor.gps_alt": None})
        baro = self.sensors.latest.get("baro")
        if baro:
            row["sensor.baro_alt"] = baro["alt"] - self.env.home_alt
        for k, val in self.fsw_log.items():
            row["fsw." + k] = val
        self.telemetry.record(row)

    # ------------------------------------------------------------------ main loop
    def run(self) -> dict:
        wall0 = time.perf_counter()
        try:
            try:
                ready = self.fsw.start(self._init_message())
                self.fsw_info = ready if isinstance(ready, dict) else {}
                self.event("fsw_start", str(self.fsw_info.get("name", self.fsw.name)),
                           str(self.fsw_info.get("version", "")))
            except FSWError as err:
                self._fsw_failed(err)
            self._collect_output()
            self._loop()
        finally:
            try:
                self.fsw.close()
            finally:
                self._collect_output()
        self.wall_time = time.perf_counter() - wall0
        return self.result()

    def _loop(self):
        n_steps = int(round(self.duration * self.physics_rate))
        dt = self.dt
        seq = 0
        veh, wind, battery, sensors = self.vehicle, self.wind, self.battery, self.sensors
        for k in range(n_steps + 1):
            self.t = k * dt
            for kind, f in self.faults.update(self, self.t):
                self.event(kind, f.type, f.describe())
            if k % self.ctrl_every == 0:
                self._controller_tick(seq)
                seq += 1
                for a in self.assertions:
                    a.update(self, self.t)
            if k % self.log_every == 0:
                self._log()
            if veh.crashed and not self._crash_logged:
                self._crash_logged = True
                self.event("crash", "crash", veh.crash_reason)
                self.stop_at = min(self.stop_at or math.inf, self.t + float(self.cfg["stop_after_crash"]))
            if battery.brownout and not getattr(self, "_brownout_logged", False):
                self._brownout_logged = True
                self.event("battery", "brownout", f"voltage {battery.voltage:.2f} V, soc {battery.soc:.3f}")
            if self.stop_at is not None and self.t >= self.stop_at:
                break
            if k == n_steps:
                break
            # ---- physics step
            wind.update(dt)
            veh.update_motors(self.motor_cmd, battery.voltage_factor, dt, wind.velocity)
            veh.step(dt, wind.velocity, self.extra_force)
            battery.update(veh.thrusts, dt, veh.shaft_power)
            sensors.accumulate(veh.state, dt)

    # ------------------------------------------------------------------ results
    def result(self) -> dict:
        results = [a.finalize(self) for a in self.assertions]
        for r in results:
            if not r["passed"] and r["t_fail"] is not None:
                self.events.append({"t": round(r["t_fail"], 4), "kind": "assert_fail", "name": r["name"],
                                    "detail": r["message"]})
        self.events.sort(key=lambda e: e["t"])
        ch = self.telemetry.channels

        def _max(name):
            vals = [v for v in ch.get(name, []) if v is not None]
            return max(vals) if vals else None

        ct = sorted(self.compute_times)
        stats = {
            "sim_time": round(self.t, 4),
            "wall_time": round(self.wall_time, 3),
            "realtime_factor": round(self.t / self.wall_time, 2) if self.wall_time > 0 else None,
            "max_tilt_deg": _max("tilt"),
            "max_speed": _max("speed"),
            "max_alt": _max("alt"),
            "max_impact_speed": round(self.vehicle.max_impact_speed, 3),
            "battery_used_mah": round(self.battery.consumed_mah, 1),
            "battery_final_soc": round(self.battery.soc, 4),
            "fsw_steps": len(ct),
            "fsw_step_ms_p50": round(ct[len(ct) // 2] * 1000, 4) if ct else None,
            "fsw_step_ms_p99": round(ct[min(len(ct) - 1, int(len(ct) * 0.99))] * 1000, 4) if ct else None,
            "fsw_step_ms_max": round(ct[-1] * 1000, 4) if ct else None,
            "invalid_outputs": self.invalid_output_count,
        }
        return {
            "schema": "flightsim.run/1",
            "flightsim_version": __version__,
            "scenario": self.name,
            "description": self.scenario.get("scenario", {}).get("description", ""),
            "scenario_path": self.scenario.get("_path"),
            "seed": self.seed,
            "randomized": self.randomized,
            "fsw": {"spec": self.fsw.spec, "name": self.fsw_info.get("name", self.fsw.name),
                    "version": self.fsw_info.get("version")},
            "passed": all(r["passed"] for r in results),
            "error": None if self.fsw_error is None else {"kind": self.fsw_error.kind, "message": str(self.fsw_error)},
            "crashed": self.vehicle.crashed,
            "assertions": results,
            "events": self.events,
            "stats": stats,
            "config": {"physics_rate": self.physics_rate, "controller_rate": self.controller_rate,
                       "log_rate": self.log_rate, "duration": self.duration,
                       "vehicle": self.vparams.to_dict(), "environment": self.env.to_dict(),
                       "battery": self.bparams.to_dict(), "faults": self.scenario.get("faults", []),
                       "commands": self.scenario.get("commands", [])},
            "fsw_output": self.fsw_output[-5000:],
            "telemetry": self.telemetry.to_dict(),
        }
