"""Vectorised gate-racing environment for training autonomous drone pilots.

:class:`VectorRacingEnv` steps ``num_envs`` quadrotors in lock-step with numpy
(no Python loop over vehicles).  The API follows Gymnasium's vector
environments: ``reset(seed=...) -> (obs, info)`` and
``step(actions) -> (obs, reward, terminated, truncated, info)`` on batched
arrays, with automatic reset of finished episodes.  :class:`RacingEnv` wraps a
single vehicle as a regular ``gymnasium.Env`` when Gymnasium is installed.

Interface
---------
Action (4, in [-1, 1]): collective thrust and body rates (roll, pitch, yaw),
tracked by the inner :class:`~flightsim.rl.dynamics.RateController` at the
physics rate.  ``0`` is hover thrust and zero rates.

Observation (30), in the vehicle's *heading frame* (world NED rotated by the
vehicle's yaw), so the policy sees the course the same way whichever way it
faces: next gate position and fly-through direction (3 + 2), the gate after it
(3 + 2), velocity (3), attitude as a rotation matrix relative to the heading
frame (9), body rates (3), previous action (4) and height above ground (1).
Sensor noise from domain randomisation is added on top.

Reward: progress towards the next gate centre (m), +2 per gate, +10 for
finishing, -10 for a crash, minus small penalties on body rate and on action
changes (smooth, flyable commands).  A crash is ground contact, hitting a gate
frame, flying 40 m away from the next gate or above 25 m.
"""

from __future__ import annotations

import math

import numpy as np

from ..mathutil import GRAVITY
from ..vehicle import VehicleParams
from .dynamics import (BatchQuadrotor, RateController, broadcast_params, nominal_params, quat_from_euler,
                       quat_to_rot, yaw_of)
from .randomization import DomainRandomization, sample_world
from .track import Track, load_track, random_track

OBS_DIM = 30
ACT_DIM = 4
MAX_GATES = 12

CRASH_NONE, CRASH_GROUND, CRASH_GATE, CRASH_LOST = 0, 1, 2, 3
CRASH_NAMES = {CRASH_NONE: "", CRASH_GROUND: "ground", CRASH_GATE: "gate frame", CRASH_LOST: "off course"}


def vehicle_nominal(vehicle) -> dict:
    """Nominal training-model parameters from a preset name, dict or VehicleParams."""
    if isinstance(vehicle, VehicleParams):
        vp = vehicle
    elif isinstance(vehicle, str):
        vp = VehicleParams.from_dict({"preset": vehicle} if vehicle else {})
    else:
        vp = VehicleParams.from_dict(vehicle)
    return nominal_params(vp)


def vehicle_radius(vehicle) -> float:
    if isinstance(vehicle, str) and vehicle:
        vp = VehicleParams.from_dict({"preset": vehicle})
    elif isinstance(vehicle, VehicleParams):
        vp = vehicle
    else:
        vp = VehicleParams.from_dict(vehicle or {})
    return vp.arm_length + vp.prop_diameter / 2.0


class ActionMap:
    """Maps the normalised action to (total thrust N, body rates rad/s)."""

    def __init__(self, nominal, max_rates=(4.0, 4.0, 2.0)):
        self.hover = nominal["mass"] * GRAVITY
        self.tmax = 4.0 * nominal["max_thrust"]
        self.max_rates = np.asarray(max_rates)

    def __call__(self, a):
        c = a[:, 0]
        thrust = np.where(c >= 0, self.hover + c * (self.tmax - self.hover), self.hover * (1 + c))
        return thrust, a[:, 1:] * self.max_rates


def build_obs(pos, vel, q, omega, last_action, g1, y1, g2, y2):
    """Heading-frame observation (see module docstring).  All inputs batched."""
    psi = yaw_of(q)
    c, s = np.cos(psi), np.sin(psi)

    def h(v):                       # world -> heading frame (rotate by -psi about down)
        return np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], axis=1)

    r = quat_to_rot(q)
    rh = np.empty_like(r)
    rh[:, 0, :] = c[:, None] * r[:, 0, :] + s[:, None] * r[:, 1, :]
    rh[:, 1, :] = -s[:, None] * r[:, 0, :] + c[:, None] * r[:, 1, :]
    rh[:, 2, :] = r[:, 2, :]
    return np.concatenate([
        h(g1 - pos) / 10.0, np.stack([np.cos(y1 - psi), np.sin(y1 - psi)], axis=1),
        h(g2 - pos) / 10.0, np.stack([np.cos(y2 - psi), np.sin(y2 - psi)], axis=1),
        h(vel) / 5.0, rh.reshape(-1, 9), omega / 3.0, last_action, (-pos[:, 2:3]) / 5.0,
    ], axis=1)


class VectorRacingEnv:
    """Batched gate-racing environment.

    Parameters
    ----------
    num_envs : number of vehicles stepped together.
    tracks : list of track specs (built-in names, TOML paths, :class:`Track`) and/or
        ``"random"`` for a fresh procedural course on every reset.
    vehicle : flightsim vehicle preset name or parameter dict (default ``"x500"``).
    randomization : :class:`DomainRandomization`; ``level`` scales it (0 = nominal world).
    random_start : start each episode just before a random gate (helps exploration);
        otherwise from the track start at hover.
    laps : gates to pass per episode = ``laps * n_gates`` (``None``: the track's laps).
    """

    def __init__(self, num_envs=64, tracks=("random",), vehicle="x500", randomization=None, level=1.0,
                 random_start=True, laps=1, physics_rate=200, policy_rate=50, max_episode_s=25.0, seed=0,
                 gate_scale=None):
        self.num_envs = n = int(num_envs)
        self.track_specs = [t if isinstance(t, (Track, str)) else load_track(t) for t in tracks]
        self.fixed_tracks = [load_track(t) for t in self.track_specs if not (isinstance(t, str) and t == "random")]
        self.use_random = any(isinstance(t, str) and t == "random" for t in self.track_specs)
        self.vehicle = vehicle
        self.nominal = vehicle_nominal(vehicle)
        self.radius = vehicle_radius(vehicle)
        self.dr = randomization if randomization is not None else DomainRandomization()
        self.level = float(level)
        self._apply_level()
        self.random_start = random_start
        self.laps = laps
        self.dt = 1.0 / physics_rate
        self.substeps = physics_rate // policy_rate
        self.policy_dt = self.substeps * self.dt
        self.max_steps = int(round(max_episode_s * policy_rate))
        self.max_episode_s = max_episode_s
        self.fixed_gate_scale = gate_scale
        self.gate_scale = 1.0
        self.rng = np.random.default_rng(seed)
        self.ctrl = RateController(self.nominal)
        self.amap = ActionMap(self.nominal)
        self.quad = BatchQuadrotor(n, broadcast_params(self.nominal, n))
        self.observation_shape = (OBS_DIM,)
        self.action_shape = (ACT_DIM,)

        self.gate_pos = np.zeros((n, MAX_GATES, 3))
        self.gate_yaw = np.zeros((n, MAX_GATES))
        self.gate_hw = np.ones((n, MAX_GATES))        # half width of opening
        self.gate_hh = np.ones((n, MAX_GATES))
        self.gate_frame = np.zeros((n, MAX_GATES))
        self.gate_valid = np.zeros((n, MAX_GATES), dtype=bool)
        self.n_gates = np.ones(n, dtype=int)
        self.target = np.zeros(n, dtype=int)
        self.passed = np.zeros(n, dtype=int)
        self.to_pass = np.ones(n, dtype=int)
        self.steps = np.zeros(n, dtype=int)
        self.ep_return = np.zeros(n)
        self.last_action = np.zeros((n, ACT_DIM))
        self.prev_cmd = np.zeros((n, ACT_DIM))
        self.wind_mean = np.zeros((n, 3))
        self.turb = np.zeros((n, 3))
        self.turb_sigma = np.zeros(n)
        self.noise = np.zeros((n, 4))
        self.latency = np.zeros(n, dtype=bool)
        self.fault_time = np.full(n, np.inf)
        self.fault_motor = np.zeros(n, dtype=int)
        self.fault_eff = np.ones(n)
        self.track_names = [""] * n
        self.track_objs = [None] * n
        self._all = np.arange(n)

    # ------------------------------------------------------------------ helpers
    def _pick_track(self):
        if self.use_random and (not self.fixed_tracks or self.rng.uniform() < 0.7):
            return random_track(self.rng, int(self.rng.integers(5, 9)))
        return self.fixed_tracks[int(self.rng.integers(len(self.fixed_tracks)))]

    def _gate(self, idx, k):
        k = k % self.n_gates[idx]
        return self.gate_pos[idx, k], self.gate_yaw[idx, k]

    def _reset_rows(self, idx):
        if len(idx) == 0:
            return
        m = len(idx)
        params, world = sample_world(self.dr, self.level, self.nominal, m, self.rng, self.max_episode_s)
        for k, v in params.items():
            self.quad.p[k][idx] = v
        self.wind_mean[idx] = world["wind"]
        self.turb_sigma[idx] = world["turbulence"]
        self.turb[idx] = self.rng.normal(size=(m, 3)) * world["turbulence"][:, None] * np.array([1, 1, 0.5])
        self.noise[idx] = world["noise"]
        self.latency[idx] = world["latency"]
        self.fault_time[idx] = world["fault_time"]
        self.fault_motor[idx] = world["fault_motor"]
        self.fault_eff[idx] = world["fault_eff"]

        pos = np.zeros((m, 3))
        vel = np.zeros((m, 3))
        roll = np.zeros(m)
        pitch = np.zeros(m)
        yaw = np.zeros(m)
        for j, i in enumerate(idx):
            tr = self._pick_track()
            self.track_names[i] = tr.name
            self.track_objs[i] = tr
            g = len(tr.gates)
            self.n_gates[i] = g
            self.gate_valid[i] = False
            self.gate_valid[i, :g] = True
            for k, gate in enumerate(tr.gates):
                self.gate_pos[i, k] = gate.pos
                self.gate_yaw[i, k] = math.radians(gate.yaw_deg)
                self.gate_hw[i, k] = gate.width * self.gate_scale / 2
                self.gate_hh[i, k] = gate.height * self.gate_scale / 2
                self.gate_frame[i, k] = gate.frame
            laps = self.laps if self.laps is not None else tr.laps
            self.to_pass[i] = laps * g
            r = self.rng
            if self.random_start and r.uniform() < 0.85:
                k = int(r.integers(g))
                gy = self.gate_yaw[i, k]
                nrm = np.array([math.cos(gy), math.sin(gy), 0.0])
                lat = np.array([-math.sin(gy), math.cos(gy), 0.0])
                back = r.uniform(1.5, 6.0)
                pos[j] = (self.gate_pos[i, k] - back * nrm + r.uniform(-0.6, 0.6) * lat
                          + np.array([0, 0, r.uniform(-0.4, 0.4)]))
                vel[j] = nrm * r.uniform(0.0, 3.0)
                yaw[j] = gy + r.uniform(-0.4, 0.4)
                roll[j], pitch[j] = r.uniform(-0.1, 0.1, 2)
                self.target[i] = k
            else:
                p0, y0 = tr.start()
                pos[j] = p0
                yaw[j] = y0
                self.target[i] = 0
        pos[:, 2] = np.minimum(pos[:, 2], -0.8)
        self.quad.reset_rows(idx, pos, vel, quat_from_euler(roll, pitch, yaw))
        self.passed[idx] = 0
        self.steps[idx] = 0
        self.ep_return[idx] = 0.0
        self.last_action[idx] = 0.0
        self.prev_cmd[idx] = 0.0

    def _observe(self):
        q = self.quad
        g1, y1 = self._gate(self._all, self.target)
        g2, y2 = self._gate(self._all, self.target + 1)
        obs = build_obs(q.pos, q.vel, q.q, q.omega, self.last_action, g1, y1, g2, y2)
        if self.level > 0:
            nz = self.noise
            e = self.rng.normal(size=obs.shape)
            obs[:, 0:3] += e[:, 0:3] * nz[:, 0:1] / 10.0
            obs[:, 5:8] += e[:, 5:8] * nz[:, 0:1] / 10.0
            obs[:, 10:13] += e[:, 10:13] * nz[:, 1:2] / 5.0
            obs[:, 13:22] += e[:, 13:22] * nz[:, 2:3]
            obs[:, 22:25] += e[:, 22:25] * nz[:, 3:4] / 3.0
            obs[:, 29] += e[:, 29] * nz[:, 0] / 5.0
        return obs.astype(np.float32)

    # ------------------------------------------------------------------ API
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_rows(self._all)
        return self._observe(), {}

    def set_level(self, level):
        self.level = float(np.clip(level, 0.0, 1.0))
        self._apply_level()

    def _apply_level(self):
        # Curriculum on gate size too: openings start 50 % larger and shrink to true size.
        fs = getattr(self, "fixed_gate_scale", None)
        self.gate_scale = fs if fs is not None else 1.5 - 0.5 * self.level

    def step(self, actions):
        n = self.num_envs
        a = np.clip(np.asarray(actions, dtype=float).reshape(n, ACT_DIM), -1.0, 1.0)
        cmd = np.where(self.latency[:, None], self.prev_cmd, a)
        self.prev_cmd = a
        thrust, rates = self.amap(cmd)
        q = self.quad
        t_now = self.steps * self.policy_dt
        hit = (t_now >= self.fault_time)
        if hit.any():
            rows = np.nonzero(hit)[0]
            q.p["motor_eff"][rows, self.fault_motor[rows]] = np.minimum(
                q.p["motor_eff"][rows, self.fault_motor[rows]], self.fault_eff[rows])
        p_prev = q.pos.copy()
        tg = self.target
        g_old, _ = self._gate(self._all, tg)
        d_prev = np.linalg.norm(p_prev - g_old, axis=1)

        tau_t = 2.0
        for _ in range(self.substeps):
            if self.level > 0:
                k = np.sqrt(2.0 * self.dt / tau_t) * self.turb_sigma[:, None]
                self.turb += -self.turb / tau_t * self.dt + k * self.rng.normal(size=(n, 3)) * np.array([1, 1, 0.5])
            gyro = q.omega
            u = self.ctrl(thrust, rates, gyro)
            q.update_motors(u, self.dt)
            q.step(self.dt, self.wind_mean + self.turb)

        pos = q.pos
        # ---------------------------------------------------- gate crossings
        nrm = np.stack([np.cos(self.gate_yaw), np.sin(self.gate_yaw)], axis=2)       # (n,G,2)
        rel0 = p_prev[:, None, :] - self.gate_pos
        rel1 = pos[:, None, :] - self.gate_pos
        s0 = (rel0[..., :2] * nrm).sum(-1)
        s1 = (rel1[..., :2] * nrm).sum(-1)
        cross = self.gate_valid & (np.sign(s0) != np.sign(s1)) & (s0 != s1)
        frac = np.where(cross, s0 / np.where(cross, s0 - s1, 1.0), 0.0)
        pc = rel0 + frac[..., None] * (rel1 - rel0)
        lat = np.abs(-pc[..., 0] * nrm[..., 1] + pc[..., 1] * nrm[..., 0])
        vert = np.abs(pc[..., 2])
        r = self.radius
        inside = (lat <= self.gate_hw - r) & (vert <= self.gate_hh - r)
        outer = (lat <= self.gate_hw + self.gate_frame + r) & (vert <= self.gate_hh + self.gate_frame + r)
        hit_frame = (cross & outer & ~inside).any(axis=1)
        fwd = cross & inside & (s0 < 0)
        through = fwd[self._all, tg % np.maximum(self.n_gates, 1)]

        crash = np.zeros(n, dtype=int)
        crash[(pos[:, 2] > -0.1)] = CRASH_GROUND
        crash[hit_frame] = CRASH_GATE
        d_now = np.linalg.norm(pos - g_old, axis=1)
        lost = (d_now > 40.0) | (pos[:, 2] < -25.0) | ~np.isfinite(pos).all(axis=1)
        crash[lost & (crash == 0)] = CRASH_LOST

        progress = np.where(np.isfinite(d_now), d_prev - d_now, 0.0)
        reward = progress - 0.01 * np.linalg.norm(q.omega, axis=1) - 0.02 * ((a - self.last_action) ** 2).sum(axis=1)
        reward += 2.0 * through
        self.passed += through
        self.target = np.where(through, (tg + 1) % self.n_gates, tg)
        success = (self.passed >= self.to_pass) & (crash == 0)
        reward += 10.0 * success
        reward -= 10.0 * (crash > 0)
        self.last_action = a
        self.steps += 1
        self.ep_return += reward
        terminated = (crash > 0) | success
        truncated = (self.steps >= self.max_steps) & ~terminated
        done = terminated | truncated

        info = {}
        if done.any():
            rows = np.nonzero(done)[0]
            info = {"done": done.copy(), "ep_return": self.ep_return.copy(), "ep_gates": self.passed.copy(),
                    "ep_to_pass": self.to_pass.copy(), "ep_success": success.copy(), "ep_crash": crash.copy(),
                    "ep_time": self.steps * self.policy_dt, "final_obs": None}
            info["final_obs"] = self._observe()
            self._reset_rows(rows)
        obs = self._observe()
        return obs, reward.astype(np.float32), terminated, truncated, info


def _make_single():
    try:
        import gymnasium as gym
        from gymnasium import spaces
    except ImportError:                                   # pragma: no cover
        return None

    class RacingEnv(gym.Env):
        """Single-vehicle Gymnasium wrapper around :class:`VectorRacingEnv`."""

        metadata = {"render_modes": []}

        def __init__(self, **kwargs):
            kwargs["num_envs"] = 1
            self.venv = VectorRacingEnv(**kwargs)
            self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            obs, _ = self.venv.reset(seed=seed if seed is not None else int(self.np_random.integers(2**31)))
            return obs[0], {"track": self.venv.track_names[0]}

        def step(self, action):
            obs, r, term, trunc, info = self.venv.step(np.asarray(action)[None])
            out = {"gates_passed": int(self.venv.passed[0])}
            if info:
                out = {"gates_passed": int(info["ep_gates"][0]), "success": bool(info["ep_success"][0]),
                       "crash": CRASH_NAMES[int(info["ep_crash"][0])]}
                obs = info["final_obs"]
            return obs[0], float(r[0]), bool(term[0]), bool(trunc[0]), out

    return RacingEnv


RacingEnv = _make_single()
