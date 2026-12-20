"""Training loop: massively parallel PPO with an automatic difficulty curriculum.

The loop follows the recipe Shield AI and others describe publicly for training
autonomy in simulation: many simulated vehicles in parallel, reinforcement
learning, randomised worlds, difficulty that rises as the agent improves, and
fixed benchmarks an agent must pass before it moves on to higher-fidelity
validation (:mod:`flightsim.rl.validate`).

    python -m flightsim.rl.train --steps 20e6 --out runs/race
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .env import ACT_DIM, CRASH_NAMES, OBS_DIM, VectorRacingEnv
from .ppo import PPO, Policy
from .randomization import DomainRandomization


class Curriculum:
    """Raise the domain-randomisation level when the success rate clears a bar."""

    def __init__(self, level=0.0, step=0.1, threshold=0.5, min_episodes=200):
        self.level, self.step, self.threshold, self.min_episodes = level, step, threshold, min_episodes
        self.succ = 0
        self.eps = 0

    def record(self, n_success, n_episodes):
        self.succ += n_success
        self.eps += n_episodes
        if self.eps >= self.min_episodes:
            rate = self.succ / self.eps
            self.succ = self.eps = 0
            if rate >= self.threshold and self.level < 1.0:
                self.level = round(min(1.0, self.level + self.step), 3)
                return True
        return False


def evaluate(policy, tracks, episodes=32, level=1.0, laps=2, seed=123, vehicle="x500", record=False,
             max_episode_s=40.0, random_start=False):
    """Deterministic rollouts; each env counts only its first episode."""
    env = VectorRacingEnv(episodes, tracks=tracks, vehicle=vehicle, level=level, laps=laps,
                          random_start=random_start, max_episode_s=max_episode_s, seed=seed)
    obs, _ = env.reset()
    tracks_used = list(env.track_objs)
    active = np.ones(episodes, dtype=bool)
    res = {"success": np.zeros(episodes, bool), "gates": np.zeros(episodes, int), "time": np.zeros(episodes),
           "crash": np.zeros(episodes, int), "to_pass": env.to_pass.copy()}
    trajs = [[env.quad.pos[i].copy()] for i in range(episodes)] if record else None
    speeds = [[0.0] for _ in range(episodes)] if record else None
    winds = env.wind_mean.copy()
    masses = env.quad.p["mass"].copy()
    while active.any():
        a, _, _ = policy.act(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(a)
        if record:
            for i in np.nonzero(active)[0]:
                if not (info and info["done"][i]):
                    trajs[i].append(env.quad.pos[i].copy())
                    speeds[i].append(float(np.linalg.norm(env.quad.vel[i])))
        if info:
            for i in np.nonzero(info["done"] & active)[0]:
                res["success"][i] = info["ep_success"][i]
                res["gates"][i] = info["ep_gates"][i]
                res["time"][i] = info["ep_time"][i]
                res["crash"][i] = info["ep_crash"][i]
                active[i] = False
    out = {
        "episodes": episodes, "level": level,
        "success_rate": float(res["success"].mean()),
        "gate_fraction": float((res["gates"] / res["to_pass"]).mean()),
        "mean_time_success": float(res["time"][res["success"]].mean()) if res["success"].any() else None,
        "crashes": {CRASH_NAMES[c]: int((res["crash"] == c).sum()) for c in (1, 2, 3) if (res["crash"] == c).any()},
    }
    if record:
        out["trajectories"] = [np.array(t) for t in trajs]
        out["speeds"] = [np.array(s) for s in speeds]
        out["tracks"] = tracks_used
        out["per_episode"] = res
        out["wind"] = winds
        out["mass"] = masses
    return out


def train(out="runs/race", steps=20_000_000, num_envs=256, horizon=64, tracks=("random", "figure8", "oval",
          "slalom", "split_s"), vehicle="x500", seed=0, lr=3e-4, start_level=0.0, hidden=(128, 128),
          eval_every=20, log=print, time_limit=None):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    cur = Curriculum(level=start_level)
    env = VectorRacingEnv(num_envs, tracks=list(tracks), vehicle=vehicle, randomization=DomainRandomization(),
                          level=cur.level, seed=seed)
    policy = Policy(OBS_DIM, ACT_DIM, hidden=hidden, seed=seed)
    ppo = PPO(policy, lr=lr, seed=seed)
    obs, _ = env.reset()
    policy.norm.update(obs)
    N, T = num_envs, horizon
    history = []
    total = 0
    it = 0
    t0 = time.time()
    ep_ret, ep_succ, ep_gates, ep_crash = [], [], [], []
    while total < steps:
        if time_limit and time.time() - t0 > time_limit:
            break
        it_t = time.time()
        B_obs = np.zeros((T, N, OBS_DIM))
        B_act = np.zeros((T, N, ACT_DIM))
        B_logp = np.zeros((T, N))
        B_val = np.zeros((T, N))
        B_rew = np.zeros((T, N))
        B_done = np.zeros((T, N))
        for t in range(T):
            a, v, lp = policy.act(obs, rng)
            B_obs[t], B_act[t], B_logp[t], B_val[t] = obs, a, lp, v
            obs, r, term, trunc, info = env.step(a)
            r = r.astype(float)
            if info:
                tr = trunc
                if tr.any():
                    r[tr] += ppo.gamma * policy.value(info["final_obs"][tr])
                d = info["done"]
                ep_ret += list(info["ep_return"][d])
                ep_succ += list(info["ep_success"][d])
                ep_gates += list((info["ep_gates"] / info["ep_to_pass"])[d])
                ep_crash += list(info["ep_crash"][d])
                if cur.record(int(info["ep_success"][d].sum()), int(d.sum())):
                    env.set_level(cur.level)
                    log(f"  curriculum: randomisation level -> {cur.level:.1f}")
            B_rew[t] = r
            B_done[t] = term | trunc
        last_v = policy.value(obs)
        adv, ret = ppo.gae(B_rew, B_val, B_done, last_v)
        flat = lambda x: x.reshape(T * N, *x.shape[2:])          # noqa: E731
        stats = ppo.update(flat(B_obs), flat(B_act), flat(B_logp), flat(adv), flat(ret))
        policy.norm.update(flat(B_obs))
        total += T * N
        it += 1
        sps = T * N / (time.time() - it_t)
        n = len(ep_ret)
        rec = {"iteration": it, "steps": total, "wall_s": round(time.time() - t0, 1), "sps": round(sps),
               "level": env.level, "episodes": n,
               "return": float(np.mean(ep_ret)) if n else None,
               "success_rate": float(np.mean(ep_succ)) if n else None,
               "gate_fraction": float(np.mean(ep_gates)) if n else None,
               "crash_rate": float(np.mean(np.array(ep_crash) > 0)) if n else None,
               "action_std": float(np.exp(policy.log_std).mean()), **stats}
        ep_ret, ep_succ, ep_gates, ep_crash = [], [], [], []
        if it % eval_every == 0:
            ev = evaluate(policy, ["figure8"], episodes=32, level=env.level, laps=2)
            rec["eval_figure8"] = ev
            policy.save(os.path.join(out, "policy.npz"), {"vehicle": vehicle, "steps": total, "level": env.level})
        history.append(rec)
        if it % 5 == 0 or it == 1:
            log(f"it {it:4d}  steps {total/1e6:6.2f}M  {sps:7.0f} sps  level {env.level:.1f}  "
                f"return {rec['return'] if rec['return'] is not None else float('nan'):7.2f}  "
                f"gates {rec['gate_fraction'] or 0:.2f}  success {rec['success_rate'] or 0:.2f}  "
                f"crash {rec['crash_rate'] or 0:.2f}  std {rec['action_std']:.2f}"
                + (f"  | eval fig8 success {rec['eval_figure8']['success_rate']:.2f}" if "eval_figure8" in rec else ""))
    policy.save(os.path.join(out, "policy.npz"), {"vehicle": vehicle, "steps": total, "level": env.level})
    with open(os.path.join(out, "training_log.json"), "w") as f:
        json.dump(history, f, indent=1)
    return policy, history


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m flightsim.rl.train", description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="runs/race")
    ap.add_argument("--steps", type=float, default=20e6)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--vehicle", default="x500")
    ap.add_argument("--tracks", default="random,figure8,oval,slalom,split_s",
                    help="comma-separated built-in names, .toml paths or 'random'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--start-level", type=float, default=0.0)
    ap.add_argument("--time-limit", type=float, default=None, help="stop after this many seconds")
    a = ap.parse_args(argv)
    train(a.out, int(a.steps), a.envs, a.horizon, a.tracks.split(","), a.vehicle, a.seed, a.lr, a.start_level,
          time_limit=a.time_limit)


if __name__ == "__main__":
    main()
