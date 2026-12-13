"""Quadrotor 6-DOF rigid-body model with first-order motor dynamics.

Motor layout (PX4 "quad X" convention, body FRD, viewed from above)::

        2 (FL, CW)     0 (FR, CCW)
                 \\   /
                  [  ]      x forward
                 /   \\
        1 (RL, CCW)    3 (RR, CW)

Motor command ``u`` in [0, 1] maps linearly to rotor speed
``w = u * w_max * (V_batt / V_full)``; thrust ``T = k_T w^2``,
reaction torque ``Q = k_Q w^2``.  Thrust is therefore quadratic in the
command, as with real ESC/prop combinations - flight software has to
linearise it, just like on hardware.

``rotor_model = "measured"`` replaces the ideal k_T / k_Q law with measured
wind-tunnel propeller data (thrust, torque and shaft power vs advance ratio and
RPM, see :mod:`flightsim.rotor`), ``rotor_drag_coeff`` adds the in-plane rotor
H-force (blade flapping / induced drag, as in PX4's Gazebo motor model) and
``body_aero`` replaces the generic linear/quadratic drag with an airframe force
and moment table from CFD.  ``preset = "x500"`` loads a complete real airframe
(:mod:`flightsim.presets`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

from .mathutil import GRAVITY, q_normalize, q_from_euler, q_to_euler, q_tilt
from .rotor import BodyAero, PropTable

# Motor geometry signs: roll torque = -y*T, pitch torque = x*T, yaw = spin*kQ*w^2
MOTOR_X_SIGN = (1, -1, 1, -1)      # forward position sign (FR, RL, FL, RR)
MOTOR_Y_SIGN = (1, -1, -1, 1)      # right position sign
MOTOR_SPIN = (1, 1, -1, -1)        # +1 = CCW propeller -> +yaw reaction torque


@dataclass
class VehicleParams:
    mass: float = 1.5                    # kg
    arm_length: float = 0.225            # m, centre to motor
    ixx: float = 0.029                   # kg m^2
    iyy: float = 0.029
    izz: float = 0.055
    max_thrust_per_motor: float = 8.0    # N at full battery and u = 1
    max_rotor_speed: float = 1000.0      # rad/s at full battery and u = 1
    torque_coeff: float = 0.016          # k_Q / k_T  (m)
    motor_time_constant: float = 0.03    # s
    prop_diameter: float = 0.254         # m (10")
    drag_linear: tuple = (0.25, 0.25, 0.35)   # N/(m/s), body-agnostic approximation
    drag_quadratic: float = 0.02         # N/(m/s)^2
    angular_damping: float = 0.004       # N m /(rad/s)
    crash_vertical_speed: float = 3.0    # m/s ground impact that destroys the vehicle
    crash_tilt_deg: float = 60.0         # touching ground beyond this tilt = rollover
    preset: str = ""                     # airframe preset the values were loaded from
    rotor_model: str = "ideal"           # "ideal" (k_T w^2) | "measured" (propeller table)
    propeller: str = ""                  # propeller table name (flightsim/assets/props)
    motor_time_constant_down: float = 0.0   # s, spin-down time constant (0 = same as up)
    rotor_drag_coeff: float = 0.0        # N/((m/s)(rad/s)): in-plane H-force -k w v_perp
    rotor_z: float = 0.0                 # m, rotor hub height in body z (FRD, negative = above CoG)
    body_aero: str = ""                  # CFD body force/moment table (replaces drag_*)

    @classmethod
    def from_dict(cls, d: dict | None) -> "VehicleParams":
        p = cls()
        d = dict(d or {})
        if d.get("preset"):
            from .presets import vehicle_preset
            base = vehicle_preset(d["preset"])
            base.update(d)
            d = base
        for k, v in d.items():
            if not hasattr(p, k):
                raise ValueError(f"unknown vehicle parameter '{k}'")
            setattr(p, k, tuple(v) if isinstance(v, list) else v)
        return p

    def to_dict(self) -> dict:
        return {f.name: (list(getattr(self, f.name)) if isinstance(getattr(self, f.name), tuple)
                         else getattr(self, f.name)) for f in fields(self)}

    @property
    def kT(self):
        return self.max_thrust_per_motor / self.max_rotor_speed ** 2

    @property
    def kQ(self):
        return self.kT * self.torque_coeff

    @property
    def arm_d(self):
        return self.arm_length / math.sqrt(2.0)


@dataclass
class RigidBodyState:
    pos: tuple = (0.0, 0.0, 0.0)          # NED, m
    vel: tuple = (0.0, 0.0, 0.0)          # NED, m/s
    q: tuple = (1.0, 0.0, 0.0, 0.0)       # body -> world
    omega: tuple = (0.0, 0.0, 0.0)        # body rates, rad/s
    accel: tuple = (0.0, 0.0, 0.0)        # last world acceleration (for IMU)
    on_ground: bool = True

    def euler(self):
        return q_to_euler(self.q)

    def tilt(self):
        return q_tilt(self.q)


class Quadrotor:
    """Physical vehicle: rigid body + motors. Pure physics, no control logic."""

    def __init__(self, params: VehicleParams, initial_yaw: float = 0.0, initial_pos=(0.0, 0.0, 0.0)):
        self.p = params
        self.state = RigidBodyState(pos=tuple(initial_pos), q=q_from_euler(0.0, 0.0, initial_yaw),
                                    on_ground=initial_pos[2] >= -1e-6)
        self.rotor_speed = [0.0, 0.0, 0.0, 0.0]
        self.motor_efficiency = [1.0, 1.0, 1.0, 1.0]   # fault-injection hook
        self.mass_delta = 0.0                           # payload drop / pickup
        self.crashed = False
        self.crash_reason = None
        self.max_impact_speed = 0.0
        self.thrusts = [0.0, 0.0, 0.0, 0.0]
        self.rotor_torques = [0.0, 0.0, 0.0, 0.0]   # reaction torque magnitudes (N m)
        self.shaft_power = None                     # W, set by the measured rotor model
        self.air_density = 1.225
        self.air_vel_body = (0.0, 0.0, 0.0)         # air velocity relative to body, FRD
        self.prop = PropTable.load(params.propeller) if params.rotor_model == "measured" else None
        if params.rotor_model not in ("ideal", "measured"):
            raise ValueError(f"unknown rotor_model '{params.rotor_model}'")
        if params.rotor_model == "measured" and not params.propeller:
            raise ValueError("rotor_model 'measured' needs vehicle.propeller")
        self.aero = BodyAero.load(params.body_aero) if params.body_aero else None
        d = params.arm_d
        self.hubs = tuple((MOTOR_X_SIGN[i] * d, MOTOR_Y_SIGN[i] * d, params.rotor_z) for i in range(4))

    @property
    def mass(self):
        return max(0.05, self.p.mass + self.mass_delta)

    # ------------------------------------------------------------------ motors
    def update_motors(self, commands, voltage_factor, dt, wind=(0.0, 0.0, 0.0)):
        p = self.p
        alpha_up = 1.0 - math.exp(-dt / p.motor_time_constant)
        tau_dn = p.motor_time_constant_down or p.motor_time_constant
        alpha_dn = 1.0 - math.exp(-dt / tau_dn)
        wmax = p.max_rotor_speed * voltage_factor
        for i in range(4):
            u = commands[i]
            target = (0.0 if u <= 0.0 else 1.0 if u >= 1.0 else u) * wmax
            err = target - self.rotor_speed[i]
            self.rotor_speed[i] += err * (alpha_up if err >= 0.0 else alpha_dn)
        self.air_vel_body = self._air_vel_body(self.state.vel, self.state.q, wind)
        if self.prop is None:
            kT, cq = p.kT, p.torque_coeff
            for i in range(4):
                w = self.rotor_speed[i]
                self.thrusts[i] = self.motor_efficiency[i] * kT * w * w
                self.rotor_torques[i] = cq * self.thrusts[i]
            return
        # Measured propeller: thrust acts along -z body, so axial inflow through the disk
        # (climbing) is air moving along +z relative to the vehicle.
        v_axial = self.air_vel_body[2]
        power = 0.0
        for i in range(4):
            t, q, pw = self.prop.performance(self.rotor_speed[i], v_axial, self.air_density)
            eff = self.motor_efficiency[i]
            self.thrusts[i] = eff * t
            self.rotor_torques[i] = eff * q
            power += eff * pw
        self.shaft_power = power

    @staticmethod
    def _air_vel_body(vel, q, wind):
        """Air velocity relative to the vehicle, in body axes (R^T (wind - vel))."""
        w, x, y, z = q
        a, b, c = wind[0] - vel[0], wind[1] - vel[1], wind[2] - vel[2]
        return (a * (1 - 2 * (y * y + z * z)) + b * 2 * (x * y + w * z) + c * 2 * (x * z - w * y),
                a * 2 * (x * y - w * z) + b * (1 - 2 * (x * x + z * z)) + c * 2 * (y * z + w * x),
                a * 2 * (x * z + w * y) + b * 2 * (y * z - w * x) + c * (1 - 2 * (x * x + y * y)))

    def body_wrench(self):
        """Total thrust (N, along -z body) and body torque (N m) from rotors."""
        p = self.p
        d = p.arm_d
        cq = p.torque_coeff
        t = self.thrusts
        total = t[0] + t[1] + t[2] + t[3]
        tx = -d * (MOTOR_Y_SIGN[0] * t[0] + MOTOR_Y_SIGN[1] * t[1] + MOTOR_Y_SIGN[2] * t[2] + MOTOR_Y_SIGN[3] * t[3])
        ty = d * (MOTOR_X_SIGN[0] * t[0] + MOTOR_X_SIGN[1] * t[1] + MOTOR_X_SIGN[2] * t[2] + MOTOR_X_SIGN[3] * t[3])
        if self.prop is None:
            tz = cq * (MOTOR_SPIN[0] * t[0] + MOTOR_SPIN[1] * t[1] + MOTOR_SPIN[2] * t[2] + MOTOR_SPIN[3] * t[3])
        else:
            q = self.rotor_torques
            tz = MOTOR_SPIN[0] * q[0] + MOTOR_SPIN[1] * q[1] + MOTOR_SPIN[2] * q[2] + MOTOR_SPIN[3] * q[3]
        return total, (tx, ty, tz)

    def _aero_body(self, vel, q, wind):
        """Body-frame aerodynamic force and moment from the CFD table and rotor H-forces."""
        va = self._air_vel_body(vel, q, wind)
        fx = fy = fz = mx = my = mz = 0.0
        if self.aero is not None:
            (fx, fy, fz), (mx, my, mz) = self.aero.wrench(va, self.air_density)
        kd = self.p.rotor_drag_coeff
        if kd > 0.0:
            for i in range(4):
                k = kd * self.rotor_speed[i]
                hx, hy = k * va[0], k * va[1]          # H-force along the in-plane apparent wind
                rx, ry, rz = self.hubs[i]
                fx += hx
                fy += hy
                mx += -rz * hy
                my += rz * hx
                mz += rx * hy - ry * hx
        return (fx, fy, fz), (mx, my, mz)

    # ------------------------------------------------------------------ dynamics
    def _deriv(self, s, thrust, torque, wind, extra_force):
        p = self.p
        m = self.mass
        vn, ve, vd = s[3], s[4], s[5]
        w, x, y, z = s[6], s[7], s[8], s[9]
        pr, qr, rr = s[10], s[11], s[12]

        # thrust along body -z, rotated to world: -T * third column of R
        fx = -thrust * 2.0 * (x * z + w * y)
        fy = -thrust * 2.0 * (y * z - w * x)
        fz = -thrust * (1.0 - 2.0 * (x * x + y * y))

        fx += extra_force[0]
        fy += extra_force[1]
        fz += extra_force[2]
        if self.aero is None:
            # generic drag relative to the air mass
            rn, re, rd = vn - wind[0], ve - wind[1], vd - wind[2]
            rs = math.sqrt(rn * rn + re * re + rd * rd)
            dl = p.drag_linear
            dq = p.drag_quadratic * rs
            fx += -dl[0] * rn - dq * rn
            fy += -dl[1] * re - dq * re
            fz += -dl[2] * rd - dq * rd
        if self.aero is not None or p.rotor_drag_coeff > 0.0:
            (bx, by, bz), am = self._aero_body((vn, ve, vd), (w, x, y, z), wind)
            # body -> world
            fx += bx * (1 - 2 * (y * y + z * z)) + by * 2 * (x * y - w * z) + bz * 2 * (x * z + w * y)
            fy += bx * 2 * (x * y + w * z) + by * (1 - 2 * (x * x + z * z)) + bz * 2 * (y * z - w * x)
            fz += bx * 2 * (x * z - w * y) + by * 2 * (y * z + w * x) + bz * (1 - 2 * (x * x + y * y))
            torque = (torque[0] + am[0], torque[1] + am[1], torque[2] + am[2])

        an, ae, ad = fx / m, fy / m, fz / m + GRAVITY

        qw = 0.5 * (-x * pr - y * qr - z * rr)
        qx = 0.5 * (w * pr + y * rr - z * qr)
        qy = 0.5 * (w * qr + z * pr - x * rr)
        qz = 0.5 * (w * rr + x * qr - y * pr)

        ix, iy, iz = p.ixx, p.iyy, p.izz
        c = p.angular_damping
        dp = (torque[0] - c * pr - qr * rr * (iz - iy)) / ix
        dqr = (torque[1] - c * qr - rr * pr * (ix - iz)) / iy
        dr = (torque[2] - c * rr - pr * qr * (iy - ix)) / iz
        return (vn, ve, vd, an, ae, ad, qw, qx, qy, qz, dp, dqr, dr)

    def step(self, dt, wind=(0.0, 0.0, 0.0), extra_force=(0.0, 0.0, 0.0)):
        """Advance rigid body by ``dt`` with RK4 (rotor thrusts held constant)."""
        if self.crashed:
            self.state.vel = (0.0, 0.0, 0.0)
            self.state.omega = (0.0, 0.0, 0.0)
            self.state.accel = (0.0, 0.0, 0.0)
            return
        st = self.state
        thrust, torque = self.body_wrench()
        s0 = (*st.pos, *st.vel, *st.q, *st.omega)
        v_before = st.vel

        # Resting on the ground and not producing enough lift: skip integration.
        if st.on_ground and thrust < self.mass * GRAVITY * 0.98:
            st.vel = (0.0, 0.0, 0.0)
            st.omega = (0.0, 0.0, 0.0)
            st.accel = (0.0, 0.0, 0.0)
            return

        d = self._deriv
        k1 = d(s0, thrust, torque, wind, extra_force)
        s1 = tuple(a + 0.5 * dt * b for a, b in zip(s0, k1))
        k2 = d(s1, thrust, torque, wind, extra_force)
        s2 = tuple(a + 0.5 * dt * b for a, b in zip(s0, k2))
        k3 = d(s2, thrust, torque, wind, extra_force)
        s3 = tuple(a + dt * b for a, b in zip(s0, k3))
        k4 = d(s3, thrust, torque, wind, extra_force)
        s = tuple(a + dt / 6.0 * (b + 2 * c + 2 * e + f) for a, b, c, e, f in zip(s0, k1, k2, k3, k4))

        pos = (s[0], s[1], s[2])
        vel = (s[3], s[4], s[5])
        q = q_normalize((s[6], s[7], s[8], s[9]))
        omega = (s[10], s[11], s[12])
        on_ground = False

        # ---- ground contact (flat ground at d = 0)
        if pos[2] >= 0.0:
            impact = vel[2]
            tilt_deg = math.degrees(q_tilt(q))
            self.max_impact_speed = max(self.max_impact_speed, impact)
            if impact > self.p.crash_vertical_speed:
                self._crash(f"ground impact at {impact:.1f} m/s")
            elif tilt_deg > self.p.crash_tilt_deg:
                self._crash(f"rolled over on ground contact (tilt {tilt_deg:.0f} deg)")
            pos = (pos[0], pos[1], 0.0)
            roll, pitch, yaw = q_to_euler(q)
            q = q_from_euler(0.0, 0.0, yaw)    # landing gear settles the airframe level
            vel = (0.0, 0.0, 0.0)
            omega = (0.0, 0.0, 0.0)
            on_ground = True

        st.accel = tuple((a - b) / dt for a, b in zip(vel, v_before))
        st.pos, st.vel, st.q, st.omega, st.on_ground = pos, vel, q, omega, on_ground

    def _crash(self, reason):
        if not self.crashed:
            self.crashed = True
            self.crash_reason = reason
