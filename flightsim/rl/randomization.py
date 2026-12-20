"""Domain randomisation: every training episode flies a slightly different world.

Physics (mass, inertia, thrust, motor lag, drag), wind and turbulence, sensor
noise, actuator latency and in-flight motor faults are drawn per vehicle at each
reset.  ``level`` in [0, 1] scales every range, so a curriculum can start in a
calm, nominal world and widen the distribution as the policy improves
(automatic domain randomisation).  At ``level = 0`` everything is nominal.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np


@dataclass
class DomainRandomization:
    mass: float = 0.15              # +-15 % of nominal
    inertia: float = 0.20           # +-20 % per axis
    max_thrust: float = 0.10        # +-10 % rotor thrust coefficient
    motor_eff: float = 0.06         # each motor 0..-6 % efficiency
    motor_tau: float = 0.5          # motor time constant x [1-0.5*.., 1+..]
    drag: float = 0.6               # drag coefficients x [1-0.6, 1+0.6]
    voltage_sag: float = 0.10       # battery voltage factor 1..0.9
    wind_speed: float = 4.0         # mean horizontal wind up to 4 m/s, random direction
    wind_vertical: float = 0.5      # m/s
    turbulence: float = 1.0         # gust sigma up to 1 m/s (Gauss-Markov, tau 2 s)
    obs_pos_noise: float = 0.05     # m (1 sigma)
    obs_vel_noise: float = 0.10     # m/s
    obs_att_noise: float = 0.02     # rotation-matrix entries
    obs_rate_noise: float = 0.05    # rad/s
    latency_prob: float = 0.5       # chance an episode has one control period of latency
    fault_prob: float = 0.2         # chance of a single-motor degradation mid-flight
    fault_severity: float = 0.25    # that motor loses up to 25 % thrust

    @classmethod
    def from_dict(cls, d):
        p = cls()
        for k, v in (d or {}).items():
            if not hasattr(p, k):
                raise ValueError(f"unknown randomization parameter '{k}'")
            setattr(p, k, float(v))
        return p

    @classmethod
    def none(cls):
        return cls(**{f.name: 0.0 for f in fields(cls)})

    def to_dict(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}


def sample_world(dr: DomainRandomization, level: float, nominal: dict, n: int, rng: np.random.Generator,
                 episode_s: float):
    """Draw physics parameters and disturbances for ``n`` vehicles.

    Returns ``(params, world)``: ``params`` is the batched parameter dict for
    :class:`~flightsim.rl.dynamics.BatchQuadrotor`, ``world`` holds wind, noise,
    latency and fault draws.
    """
    L = float(level)
    u = lambda a: rng.uniform(-a * L, a * L, size=n)        # noqa: E731
    one = np.ones(n)
    p = {
        "mass": nominal["mass"] * (1 + u(dr.mass)),
        "inertia": np.asarray(nominal["inertia"])[None, :] * (1 + rng.uniform(-dr.inertia * L, dr.inertia * L, (n, 3))),
        "max_thrust": nominal["max_thrust"] * (1 + u(dr.max_thrust)),
        "max_rotor_speed": nominal["max_rotor_speed"] * one,
        "torque_coeff": nominal["torque_coeff"] * one,
        "arm_d": nominal["arm_d"] * one,
        "tau_up": nominal["tau_up"] * (1 + u(dr.motor_tau)),
        "tau_down": nominal["tau_down"] * (1 + u(dr.motor_tau)),
        "drag_linear": np.asarray(nominal["drag_linear"])[None, :] * (1 + u(dr.drag))[:, None],
        "drag_quadratic": nominal["drag_quadratic"] * (1 + u(dr.drag)),
        "angular_damping": nominal["angular_damping"] * (1 + u(dr.drag)),
        "motor_eff": 1.0 - rng.uniform(0, dr.motor_eff * L, (n, 4)),
        "voltage_factor": 1.0 - rng.uniform(0, dr.voltage_sag * L, n),
    }
    heading = rng.uniform(-np.pi, np.pi, n)
    speed = rng.uniform(0, dr.wind_speed * L, n)
    wind = np.stack([speed * np.cos(heading), speed * np.sin(heading),
                     rng.uniform(-dr.wind_vertical * L, dr.wind_vertical * L, n)], axis=1)
    fault = rng.uniform(0, 1, n) < dr.fault_prob * L
    world = {
        "wind": wind,
        "turbulence": rng.uniform(0, dr.turbulence * L, n),
        "noise": np.stack([rng.uniform(0, s * L, n) for s in
                           (dr.obs_pos_noise, dr.obs_vel_noise, dr.obs_att_noise, dr.obs_rate_noise)], axis=1),
        "latency": rng.uniform(0, 1, n) < dr.latency_prob * L,
        "fault_time": np.where(fault, rng.uniform(1.0, max(1.5, episode_s * 0.7), n), np.inf),
        "fault_motor": rng.integers(0, 4, n),
        "fault_eff": 1.0 - rng.uniform(0.3, 1.0, n) * dr.fault_severity * L,
    }
    return p, world
