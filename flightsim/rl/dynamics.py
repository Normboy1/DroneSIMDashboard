"""Batched (vectorised) quadrotor dynamics for reinforcement learning.

This is :class:`flightsim.vehicle.Quadrotor` with the ideal rotor law
(``T = k_T w^2``, ``Q = c_Q T``), first-order motor lag with separate spin-up/down
time constants, linear + quadratic drag relative to the air mass and the same
RK4 rigid-body integrator, rewritten in numpy so that thousands of vehicles step
in one call.  Every vehicle has its own parameters, which is what domain
randomisation needs.  ``tests/test_rl.py`` checks that one batch row flies the same
trajectory as the scalar :class:`~flightsim.vehicle.Quadrotor`.

The high-fidelity parts of flightsim (measured UIUC propeller tables, OpenFOAM
body-aero table, battery sag) are deliberately left out of the training model and
used only in :mod:`flightsim.rl.validate`, so the gap between training and
validation behaves like a sim-to-real gap.

Also here: the policy's inner loop.  The policy commands collective thrust and
body rates (the "CTBR" interface used in learned drone racing); a body-rate
P controller with gyroscopic feed-forward and an exact inverse mixer turn that
into the four motor commands, using *nominal* vehicle parameters, the way real
flight software only knows the nominal airframe.
"""

from __future__ import annotations

import math

import numpy as np

from ..mathutil import GRAVITY
from ..vehicle import MOTOR_SPIN, MOTOR_X_SIGN, MOTOR_Y_SIGN, VehicleParams

_X = np.array(MOTOR_X_SIGN, dtype=float)
_Y = np.array(MOTOR_Y_SIGN, dtype=float)
_S = np.array(MOTOR_SPIN, dtype=float)

# Fields that can be randomised per vehicle.  Shapes are (N,) or (N, 3) / (N, 4).
PARAM_FIELDS = ("mass", "inertia", "max_thrust", "max_rotor_speed", "torque_coeff", "arm_d",
                "tau_up", "tau_down", "drag_linear", "drag_quadratic", "angular_damping",
                "motor_eff", "voltage_factor")


def nominal_params(vp: VehicleParams) -> dict:
    """Scalar nominal parameter dict from a flightsim :class:`VehicleParams`."""
    return {
        "mass": vp.mass,
        "inertia": (vp.ixx, vp.iyy, vp.izz),
        "max_thrust": vp.max_thrust_per_motor,
        "max_rotor_speed": vp.max_rotor_speed,
        "torque_coeff": vp.torque_coeff,
        "arm_d": vp.arm_d,
        "tau_up": vp.motor_time_constant,
        "tau_down": vp.motor_time_constant_down or vp.motor_time_constant,
        "drag_linear": tuple(vp.drag_linear),
        "drag_quadratic": vp.drag_quadratic,
        "angular_damping": vp.angular_damping,
        "motor_eff": (1.0, 1.0, 1.0, 1.0),
        "voltage_factor": 1.0,
    }


def broadcast_params(nom: dict, n: int) -> dict:
    out = {}
    for k in PARAM_FIELDS:
        v = np.asarray(nom[k], dtype=float)
        out[k] = np.broadcast_to(v, (n,) + v.shape).copy()
    return out


def quat_from_yaw(yaw):
    yaw = np.asarray(yaw, dtype=float)
    q = np.zeros(yaw.shape + (4,))
    q[..., 0] = np.cos(yaw / 2)
    q[..., 3] = np.sin(yaw / 2)
    return q


def quat_from_euler(roll, pitch, yaw):
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], axis=-1)


def quat_to_rot(q):
    """Body -> world rotation matrices, shape (N, 3, 3)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r = np.empty((q.shape[0], 3, 3))
    r[:, 0, 0] = 1 - 2 * (y * y + z * z)
    r[:, 0, 1] = 2 * (x * y - w * z)
    r[:, 0, 2] = 2 * (x * z + w * y)
    r[:, 1, 0] = 2 * (x * y + w * z)
    r[:, 1, 1] = 1 - 2 * (x * x + z * z)
    r[:, 1, 2] = 2 * (y * z - w * x)
    r[:, 2, 0] = 2 * (x * z - w * y)
    r[:, 2, 1] = 2 * (y * z + w * x)
    r[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return r


class BatchQuadrotor:
    """N independent quadrotors.  State arrays are public and NED like flightsim."""

    def __init__(self, n: int, params: dict):
        self.n = n
        self.p = params
        self.pos = np.zeros((n, 3))
        self.vel = np.zeros((n, 3))
        self.q = np.zeros((n, 4))
        self.q[:, 0] = 1.0
        self.omega = np.zeros((n, 3))
        self.rotor_speed = np.zeros((n, 4))
        self.thrusts = np.zeros((n, 4))

    # ----------------------------------------------------------------- reset
    def reset_rows(self, idx, pos, vel, q, omega=None, hover=True):
        self.pos[idx] = pos
        self.vel[idx] = vel
        self.q[idx] = q
        self.omega[idx] = 0.0 if omega is None else omega
        if hover:
            p = self.p
            t = p["mass"][idx] * GRAVITY / 4.0
            frac = np.sqrt(np.clip(t / (p["max_thrust"][idx] * p["motor_eff"][idx].mean(axis=1)), 0, 1))
            self.rotor_speed[idx] = (frac * p["max_rotor_speed"][idx])[:, None]
        else:
            self.rotor_speed[idx] = 0.0

    # ----------------------------------------------------------------- motors
    def update_motors(self, u, dt):
        p = self.p
        a_up = 1.0 - np.exp(-dt / p["tau_up"])[:, None]
        a_dn = 1.0 - np.exp(-dt / p["tau_down"])[:, None]
        target = np.clip(u, 0.0, 1.0) * (p["max_rotor_speed"] * p["voltage_factor"])[:, None]
        err = target - self.rotor_speed
        self.rotor_speed += err * np.where(err >= 0.0, a_up, a_dn)
        kT = (p["max_thrust"] / p["max_rotor_speed"] ** 2)[:, None]
        self.thrusts = p["motor_eff"] * kT * self.rotor_speed ** 2

    def wrench(self):
        p = self.p
        t = self.thrusts
        d = p["arm_d"]
        total = t.sum(axis=1)
        tau = np.stack([-d * (t @ _Y), d * (t @ _X), p["torque_coeff"] * (t @ _S)], axis=1)
        return total, tau

    # ----------------------------------------------------------------- dynamics
    def _deriv(self, vel, q, om, thrust, tau, wind, ext):
        p = self.p
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        f = np.empty_like(vel)
        f[:, 0] = -thrust * 2.0 * (x * z + w * y)
        f[:, 1] = -thrust * 2.0 * (y * z - w * x)
        f[:, 2] = -thrust * (1.0 - 2.0 * (x * x + y * y))
        rel = vel - wind
        rs = np.sqrt((rel * rel).sum(axis=1))
        f += -p["drag_linear"] * rel - (p["drag_quadratic"] * rs)[:, None] * rel + ext
        acc = f / p["mass"][:, None]
        acc[:, 2] += GRAVITY
        pr, qr, rr = om[:, 0], om[:, 1], om[:, 2]
        qd = 0.5 * np.stack([-x * pr - y * qr - z * rr, w * pr + y * rr - z * qr,
                             w * qr + z * pr - x * rr, w * rr + x * qr - y * pr], axis=1)
        inertia = p["inertia"]
        ix, iy, iz = inertia[:, 0], inertia[:, 1], inertia[:, 2]
        c = p["angular_damping"]
        od = np.stack([(tau[:, 0] - c * pr - qr * rr * (iz - iy)) / ix,
                       (tau[:, 1] - c * qr - rr * pr * (ix - iz)) / iy,
                       (tau[:, 2] - c * rr - pr * qr * (iy - ix)) / iz], axis=1)
        return vel, acc, qd, od

    def step(self, dt, wind, ext=None):
        """RK4 step with rotor thrusts held constant (same scheme as the scalar model)."""
        if ext is None:
            ext = 0.0
        thrust, tau = self.wrench()
        p0, v0, q0, w0 = self.pos, self.vel, self.q, self.omega
        d = self._deriv
        k1 = d(v0, q0, w0, thrust, tau, wind, ext)
        h = 0.5 * dt
        k2 = d(v0 + h * k1[1], q0 + h * k1[2], w0 + h * k1[3], thrust, tau, wind, ext)
        k3 = d(v0 + h * k2[1], q0 + h * k2[2], w0 + h * k2[3], thrust, tau, wind, ext)
        k4 = d(v0 + dt * k3[1], q0 + dt * k3[2], w0 + dt * k3[3], thrust, tau, wind, ext)
        s = dt / 6.0
        self.pos = p0 + s * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        self.vel = v0 + s * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        q = q0 + s * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        self.q = q / np.linalg.norm(q, axis=1, keepdims=True)
        self.omega = w0 + s * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])


class RateController:
    """Collective-thrust + body-rate inner loop and inverse mixer (nominal parameters).

    ``thrust`` is total thrust in N, ``rate_sp`` body rates in rad/s.  Returns motor
    commands in [0, 1].  Works on any batch size, including 1 (used by validation
    against the scalar simulator).
    """

    def __init__(self, nominal: dict, kp=(18.0, 18.0, 8.0)):
        self.inertia = np.asarray(nominal["inertia"], dtype=float)
        self.kp = np.asarray(kp, dtype=float)
        self.tmax = float(nominal["max_thrust"])
        d, cq = float(nominal["arm_d"]), float(nominal["torque_coeff"])
        alloc = np.stack([np.ones(4), -d * _Y, d * _X, cq * _S])      # [F, tx, ty, tz] = A T
        self.alloc_inv = np.linalg.inv(alloc)

    def __call__(self, thrust, rate_sp, omega, voltage_factor=1.0):
        i = self.inertia
        tau = i * self.kp * (rate_sp - omega) + np.cross(omega, omega * i)
        wrench = np.concatenate([thrust[:, None], tau], axis=1)
        t = wrench @ self.alloc_inv.T
        tmax = self.tmax * np.asarray(voltage_factor) ** 2
        tmax = tmax[:, None] if np.ndim(tmax) else tmax
        t = np.clip(t, 0.0, tmax)
        return np.sqrt(t / tmax)


def hover_thrust(nominal: dict) -> float:
    return nominal["mass"] * GRAVITY


def max_total_thrust(nominal: dict) -> float:
    return 4.0 * nominal["max_thrust"]


def yaw_of(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def tilt_of(q):
    x, y = q[:, 1], q[:, 2]
    return np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))


__all__ = ["BatchQuadrotor", "RateController", "nominal_params", "broadcast_params", "quat_from_yaw",
           "quat_from_euler", "quat_to_rot", "yaw_of", "tilt_of", "hover_thrust", "max_total_thrust",
           "PARAM_FIELDS"]
