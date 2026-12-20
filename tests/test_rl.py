"""Tests for the RL racing environment (skipped when numpy is not installed)."""
import math

import pytest

np = pytest.importorskip("numpy")

from flightsim.rl.dynamics import BatchQuadrotor, RateController, broadcast_params, nominal_params, quat_from_yaw  # noqa: E402
from flightsim.rl.env import OBS_DIM, VectorRacingEnv  # noqa: E402
from flightsim.rl.ppo import MLP, PPO, Policy  # noqa: E402
from flightsim.rl.randomization import DomainRandomization, sample_world  # noqa: E402
from flightsim.rl.track import BUILTIN_TRACKS, load_track, random_track  # noqa: E402
from flightsim.vehicle import Quadrotor, VehicleParams  # noqa: E402


def test_batched_dynamics_match_scalar_flightsim():
    vp = VehicleParams()
    b = BatchQuadrotor(1, broadcast_params(nominal_params(vp), 1))
    b.reset_rows([0], [[0, 0, -30]], [[0, 0, 0]], quat_from_yaw([0.3]), hover=False)
    s = Quadrotor(vp, initial_yaw=0.3, initial_pos=(0, 0, -30))
    wind = np.array([[2.0, -1.0, 0.3]])
    for k in range(1500):
        u = np.clip(0.69 + 0.02 * np.sin(k * 0.01 + np.arange(4)), 0, 1)
        s.update_motors(list(u), 1.0, 0.002, tuple(wind[0]))
        s.step(0.002, tuple(wind[0]))
        b.update_motors(u[None], 0.002)
        b.step(0.002, wind)
    assert np.abs(np.array(s.state.pos) - b.pos[0]).max() < 1e-9


def test_rate_controller_holds_hover():
    nom = nominal_params(VehicleParams.from_dict({"preset": "x500"}))
    b = BatchQuadrotor(4, broadcast_params(nom, 4))
    b.reset_rows(np.arange(4), np.tile([0, 0, -10.0], (4, 1)), np.zeros((4, 3)), quat_from_yaw(np.zeros(4)))
    c = RateController(nom)
    thrust = np.full(4, nom["mass"] * 9.80665)
    for _ in range(500):
        b.update_motors(c(thrust, np.zeros((4, 3)), b.omega), 0.002)
        b.step(0.002, np.zeros((4, 3)))
    assert np.abs(b.pos[:, 2] + 10).max() < 0.5
    assert np.abs(b.omega).max() < 1e-6


def test_tracks():
    for name in BUILTIN_TRACKS:
        t = load_track(name)
        assert t.n_gates >= 5 and all(g.pos[2] < 0 for g in t.gates)
    t = random_track(np.random.default_rng(3))
    assert 5 <= t.n_gates <= 8 and t.length() > 20


def test_randomization_levels():
    nom = nominal_params(VehicleParams.from_dict({"preset": "x500"}))
    p0, w0 = sample_world(DomainRandomization(), 0.0, nom, 16, np.random.default_rng(0), 20)
    assert np.allclose(p0["mass"], nom["mass"]) and not w0["latency"].any()
    p1, w1 = sample_world(DomainRandomization(), 1.0, nom, 256, np.random.default_rng(0), 20)
    assert p1["mass"].std() > 0.05 and w1["latency"].any() and np.isfinite(w1["fault_time"]).any()


def test_vector_env_api_and_autoreset():
    env = VectorRacingEnv(32, tracks=["random", "figure8"], seed=1)
    obs, _ = env.reset()
    assert obs.shape == (32, OBS_DIM) and np.isfinite(obs).all()
    done_seen = False
    for _ in range(300):
        obs, r, term, trunc, info = env.step(np.zeros((32, 4)))
        assert r.shape == (32,) and np.isfinite(obs).all()
        if info:
            done_seen = True
            assert info["final_obs"].shape == (32, OBS_DIM)
    assert done_seen


def test_gymnasium_checker():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    from flightsim.rl.env import RacingEnv
    check_env(RacingEnv(tracks=["oval"]), skip_render_check=True)


def test_mlp_gradient():
    rng = np.random.default_rng(0)
    m = MLP([5, 7, 3], rng, out_gain=1.0)
    x, w = rng.normal(size=(4, 5)), rng.normal(size=(4, 3))
    out, acts = m.forward(x)
    g = m.backward(acts, w)
    eps = 1e-6
    m.params[0][1, 2] += eps
    fp = (m.forward(x)[0] * w).sum()
    m.params[0][1, 2] -= 2 * eps
    fm = (m.forward(x)[0] * w).sum()
    assert math.isclose((fp - fm) / (2 * eps), g[0][1, 2], rel_tol=1e-6)


def test_ppo_update_runs(tmp_path):
    pol = Policy(OBS_DIM, 4, hidden=(32, 32))
    ppo = PPO(pol, epochs=1, minibatches=2)
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(256, OBS_DIM))
    a, v, lp = pol.act(obs, rng)
    stats = ppo.update(obs, a, lp, rng.normal(size=256), rng.normal(size=256))
    assert np.isfinite(list(stats.values())).all()
    pol.save(tmp_path / "p.npz")
    p2 = Policy.load(tmp_path / "p.npz")
    assert np.allclose(p2.act(obs, deterministic=True)[0], pol.act(obs, deterministic=True)[0])
