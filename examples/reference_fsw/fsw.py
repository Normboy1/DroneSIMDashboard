#!/usr/bin/env python3
"""Reference flight software for flightsim.

A compact but complete multicopter autopilot used to (a) demonstrate the
flightsim protocol and (b) serve as a known-good baseline when you bring up
your own flight software.  It has:

* sensor fusion (Mahony attitude filter, latency-compensated GNSS/baro KF),
* cascaded position/velocity/attitude/rate control with a prioritising mixer,
* a flight-mode state machine (takeoff, hold, goto, mission, RTL, land),
* failsafes (low battery RTL/land, GNSS loss land, land detector).

Run it either in-process::

    flightsim run scenarios/hover.toml --fsw py:examples/reference_fsw/fsw.py:ReferenceFSW

or as a separate process speaking NDJSON over stdio, exactly as a C/C++/Rust
binary would::

    flightsim run scenarios/hover.toml --fsw "cmd:python3 examples/reference_fsw/fsw.py"
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ref_control import Controller  # noqa: E402
from ref_estimator import AttitudeFilter, NavFilter  # noqa: E402
from ref_math import G, clamp, q_to_euler, wrap_pi  # noqa: E402

VERSION = "1.0.0"


class ReferenceFSW:
    def init(self, msg):
        self.params = dict(msg.get("params", {}))
        self.vehicle = msg["vehicle"]
        self.rate = msg["controller_rate"]
        self.dt = 1.0 / self.rate
        self.cells = msg.get("battery", {}).get("cells", 4)
        self.att = AttitudeFilter(declination_deg=self.params.get("mag_declination_deg", 0.0))
        self.nav = NavFilter(msg["home"])
        self.ctl = Controller(self.vehicle, self.params)
        self.mode = "DISARMED"
        self.armed = False
        self.pos_sp = [0.0, 0.0, 0.0]
        self.yaw_sp = 0.0
        self.speed_xy = self.params.get("cruise_speed", 5.0)
        self.home_ned = (0.0, 0.0)
        self.mission = []
        self.mission_idx = 0
        self.mission_end = "hold"
        self.acceptance = self.params.get("acceptance_radius", 1.0)
        self.rtl_alt = self.params.get("rtl_alt", 15.0)
        self.rtl_phase = None
        self.land_timer = 0.0
        self.voltage = 4.2 * self.cells
        self.remaining = 1.0
        self.batt_failsafe = 0
        self.gps_failsafe = False
        self.out_events, self.out_text = [], []
        self.t = 0.0
        self.motors = [0.0, 0.0, 0.0, 0.0]
        self.airborne = False
        return {"type": "ready", "name": "reference-fsw", "version": VERSION}

    # ------------------------------------------------------------------ helpers
    def emit(self, event, text=None):
        self.out_events.append(event)
        if text:
            self.out_text.append(text)

    def say(self, text):
        self.out_text.append(text)

    def set_mode(self, mode, reason=None):
        if mode != self.mode:
            self.mode = mode
            if reason:
                self.say(f"{mode}: {reason}")

    def _hold_here(self):
        p = self.nav.pos
        self.pos_sp = [p[0], p[1], p[2]]

    # ------------------------------------------------------------------ commands
    def handle_command(self, c):
        cmd = c["cmd"]
        if cmd == "arm":
            if self.armed:
                return
            if not self.att.initialized or not self.nav.horizontal_valid(self.t):
                self.emit("arm_rejected", "arm rejected: estimator not ready (no attitude or GNSS)")
                return
            self.armed = True
            self.home_ned = self.nav.pos[:2]
            self.yaw_sp = self.att.euler()[2]
            self.ctl.reset()
            self.set_mode("IDLE", "armed")
            self.emit("armed")
        elif cmd == "disarm":
            if self.airborne and not c.get("force"):
                self.emit("disarm_rejected", "disarm rejected: airborne")
                return
            self._disarm("commanded")
        elif not self.armed:
            self.emit("command_rejected", f"{cmd} rejected: not armed")
        elif self.gps_failsafe and cmd not in ("land",):
            self.emit("command_rejected", f"{cmd} rejected: GNSS failsafe active")
        elif cmd == "takeoff":
            p = self.nav.pos
            self.pos_sp = [p[0], p[1], -float(c.get("alt", 5.0))]
            self.set_mode("TAKEOFF", f"to {c.get('alt', 5.0)} m")
        elif cmd == "goto":
            self.pos_sp = [float(c["n"]), float(c["e"]), -float(c.get("alt", -self.pos_sp[2]))]
            self.speed_xy = float(c.get("speed", self.params.get("cruise_speed", 5.0)))
            if "yaw_deg" in c:
                self.yaw_sp = math.radians(c["yaw_deg"])
            self.set_mode("GOTO", f"to {self.pos_sp}")
        elif cmd == "mission":
            self.mission = [list(map(float, w)) for w in c["waypoints"]]
            self.mission_idx = 0
            self.mission_end = c.get("then", "hold")
            self.speed_xy = float(c.get("speed", self.params.get("cruise_speed", 5.0)))
            self.acceptance = float(c.get("acceptance", self.acceptance))
            self.set_mode("MISSION", f"{len(self.mission)} waypoints")
        elif cmd == "hold":
            self._hold_here()
            self.set_mode("HOLD", "commanded")
        elif cmd == "land":
            self._start_land("commanded")
        elif cmd == "rtl":
            self._start_rtl("commanded")
        elif cmd == "set_param":
            self.params[c["name"]] = c["value"]

    def _start_land(self, why):
        self._hold_here()
        self.land_timer = 0.0
        self.set_mode("LAND", why)

    def _start_rtl(self, why):
        p = self.nav.pos
        self.rtl_phase = "climb"
        self.pos_sp = [p[0], p[1], min(p[2], -self.rtl_alt)]
        self.speed_xy = self.params.get("cruise_speed", 5.0)
        self.set_mode("RTL", why)

    def _disarm(self, why):
        self.armed = False
        self.airborne = False
        self.ctl.reset()
        self.set_mode("DISARMED", why)
        self.emit("disarmed")

    # ------------------------------------------------------------------ main step
    def step(self, msg):
        self.out_events, self.out_text = [], []
        self.t = msg["t"]
        s = msg["sensors"]
        dt = self.dt

        # ---------------- estimation
        if "mag" in s:
            self.att.mag = s["mag"]["field"]
        if "battery" in s:
            self.voltage = s["battery"]["voltage"]
            self.remaining = s["battery"]["remaining"]
        on_ground = not self.airborne
        if "imu" in s:
            imu = s["imu"]
            self.att.update(imu["gyro"], imu["accel"], dt, self.airborne, self.nav.acc_ref(self.t))
            if self.att.initialized:
                self.nav.predict(self.t, self.att.q, imu["accel"], dt, on_ground)
        if "baro" in s:
            self.nav.baro(s["baro"])
        if "gps" in s:
            r = self.nav.gps(self.t, s["gps"])
            if r == "rejected" and self.nav.gps_rejects == 1:
                self.emit("gps_rejected", "GNSS measurement rejected by innovation gate")

        for c in msg.get("commands", []):
            self.handle_command(c)

        if not self.att.initialized:
            return self._reply([0.0] * 4)

        self._failsafes()
        motors = self._control(dt)
        return self._reply(motors)

    def _failsafes(self):
        if not self.armed or not self.airborne:
            return
        # GNSS loss
        if not self.nav.horizontal_valid(self.t) and not self.gps_failsafe:
            self.gps_failsafe = True
            self.emit("failsafe_gps_lost", "GNSS lost: landing in attitude mode")
            self.land_timer = 0.0
            self.set_mode("FAILSAFE_LAND")
        # battery
        v_cell = self.voltage / self.cells
        if self.remaining < self.params.get("battery_land_level", 0.10) and self.batt_failsafe < 2:
            self.batt_failsafe = 2
            self.emit("failsafe_battery_land", f"battery critical ({self.remaining * 100:.0f}%): landing")
            if self.mode != "FAILSAFE_LAND":
                self._start_land("battery critical")
        elif (self.remaining < self.params.get("battery_rtl_level", 0.25) or v_cell < 3.45) \
                and self.batt_failsafe < 1:
            self.batt_failsafe = 1
            self.emit("failsafe_battery_rtl", f"battery low ({self.remaining * 100:.0f}%): returning home")
            if self.mode not in ("LAND", "FAILSAFE_LAND"):
                self._start_rtl("battery low")

    def _control(self, dt):
        ctl = self.ctl
        if not self.armed:
            return [0.0] * 4
        if self.mode == "IDLE":
            ctl.reset()
            return [ctl.idle] * 4

        pos, vel = self.nav.pos, self.nav.vel
        q = self.att.q
        max_xy = self.speed_xy

        # -------- mode logic -> velocity setpoint
        if self.mode == "TAKEOFF":
            if abs(pos[2] - self.pos_sp[2]) < 0.3:
                self.set_mode("HOLD", "takeoff complete")
                self.emit("takeoff_complete")
        elif self.mode == "GOTO":
            if self._dist3(pos, self.pos_sp) < self.acceptance:
                self.set_mode("HOLD", "arrived")
                self.emit("goto_reached")
        elif self.mode == "MISSION":
            wp = self.mission[self.mission_idx]
            self.pos_sp = [wp[0], wp[1], -wp[2]]
            if self._dist3(pos, self.pos_sp) < self.acceptance:
                self.say(f"waypoint {self.mission_idx} reached")
                self.emit("waypoint_reached")
                self.mission_idx += 1
                if self.mission_idx >= len(self.mission):
                    self.emit("mission_complete")
                    if self.mission_end == "land":
                        self._start_land("mission complete")
                    elif self.mission_end == "rtl":
                        self._start_rtl("mission complete")
                    else:
                        self.set_mode("HOLD", "mission complete")
        elif self.mode == "RTL":
            if self.rtl_phase == "climb" and abs(pos[2] - self.pos_sp[2]) < 0.5:
                self.rtl_phase = "return"
                self.pos_sp = [self.home_ned[0], self.home_ned[1], self.pos_sp[2]]
            elif self.rtl_phase == "return" and math.hypot(pos[0] - self.home_ned[0], pos[1] - self.home_ned[1]) < 1.0:
                self._start_land("over home")
                self.pos_sp[0], self.pos_sp[1] = self.home_ned

        if self.mode in ("LAND", "FAILSAFE_LAND"):
            alt = -pos[2]
            vz = self.params.get("land_speed", 0.7) if alt < 4.0 else 1.5
            if self.mode == "LAND" and self.nav.horizontal_valid(self.t):
                vsp = ctl.position(pos, self.pos_sp, max_xy)
                vsp[2] = vz
                vsp = ctl.slew(vsp, vel, dt)
                acc = ctl.velocity(vel, vsp, dt)
            else:
                # no horizontal reference: level attitude, damp using last estimate only on z
                vsp = ctl.slew([0.0, 0.0, vz], vel, dt)
                vsp[0] = vsp[1] = 0.0
                acc = ctl.velocity((0.0, 0.0, vel[2]), vsp, dt)
                acc[0] = acc[1] = 0.0
            self._land_detector(dt, vel)
        else:
            vsp = ctl.position(pos, self.pos_sp, max_xy, vel, dt)
            acc = ctl.velocity(vel, vsp, dt)
        self.vel_sp = vsp

        if not self.armed:
            return [0.0] * 4
        thrust, q_sp = ctl.thrust_and_attitude(q, acc, self.yaw_sp)
        if not self.airborne and thrust > 0.8 * self.vehicle["mass"] * G:
            self.airborne = True
            self.emit("liftoff")
        rate_sp = ctl.attitude(q, q_sp)
        tau = ctl.rates(self.att.rate, rate_sp, dt, integrate=self.airborne)
        motors, sat = ctl.mix(thrust, tau, self.voltage / (4.2 * self.cells))
        self.saturated = sat
        return motors

    def _land_detector(self, dt, vel):
        hover = self.vehicle["mass"] * G
        if abs(vel[2]) < 0.3 and self.ctl.thrust_sp < 0.75 * hover:
            self.land_timer += dt
        else:
            self.land_timer = 0.0
        if self.land_timer > 1.0:
            self.emit("landed", "landed")
            self._disarm("landed")

    @staticmethod
    def _dist3(a, b):
        return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))

    def _reply(self, motors):
        self.motors = motors
        log = {}
        if self.att.initialized:
            r, p, y = self.att.euler()
            pos, vel = self.nav.pos, self.nav.vel
            ctl = self.ctl
            rs, ps, ys = q_to_euler(ctl.q_sp)
            log = {
                "est_n": pos[0], "est_e": pos[1], "est_alt": -pos[2],
                "est_vn": vel[0], "est_ve": vel[1], "est_vd": vel[2],
                "est_roll": math.degrees(r), "est_pitch": math.degrees(p), "est_yaw": math.degrees(y),
                "sp_n": self.pos_sp[0], "sp_e": self.pos_sp[1], "sp_alt": -self.pos_sp[2],
                "sp_roll": math.degrees(rs), "sp_pitch": math.degrees(ps), "sp_yaw": math.degrees(ys),
                "thrust_sp": ctl.thrust_sp,
                "gyro_bias": [math.degrees(b) for b in self.att.bias],
                "vel_int": list(ctl.vel.i),
                "gps_ok": 1.0 if self.nav.horizontal_valid(self.t) else 0.0,
                "armed": 1.0 if self.armed else 0.0,
                "mixer_saturated": 1.0 if getattr(self, "saturated", False) else 0.0,
            }
        return {"type": "actuators", "motors": [round(m, 5) for m in motors], "mode": self.mode,
                "events": self.out_events, "text": self.out_text, "log": log}


def main():
    """NDJSON stdio loop - the same protocol any compiled FSW implements."""
    fsw = ReferenceFSW()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "init":
            out = fsw.init(msg)
        elif kind == "step":
            out = fsw.step(msg)
        elif kind == "shutdown":
            break
        else:
            out = {"type": "error", "message": f"unknown message type {kind}"}
        sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
