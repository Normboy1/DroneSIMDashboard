"""Proximal Policy Optimisation in plain numpy.

Small, dependency-free PPO (clipped surrogate, GAE(lambda), running observation
normalisation, Adam, global-norm gradient clipping) with hand-written
back-propagation for tanh MLPs.  It is sized for the racing environment: a
policy of a few thousand parameters trains on CPU in minutes.  Swap in any
PyTorch/JAX PPO for large runs; the environment API is the same.
"""

from __future__ import annotations

import json

import numpy as np


class MLP:
    def __init__(self, sizes, rng, out_gain=1.0):
        self.params = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            gain = out_gain if i == len(sizes) - 2 else np.sqrt(2.0)
            w = rng.normal(size=(a, b))
            u, _, vt = np.linalg.svd(w, full_matrices=False)        # orthogonal init
            w = (u if u.shape == (a, b) else vt) * gain
            self.params += [w.astype(np.float64), np.zeros(b)]

    def forward(self, x):
        acts = [x]
        h = x
        n = len(self.params) // 2
        for i in range(n):
            h = h @ self.params[2 * i] + self.params[2 * i + 1]
            if i < n - 1:
                h = np.tanh(h)
            acts.append(h)
        return h, acts

    def backward(self, acts, dout):
        grads = [None] * len(self.params)
        n = len(self.params) // 2
        d = dout
        for i in reversed(range(n)):
            grads[2 * i] = acts[i].T @ d
            grads[2 * i + 1] = d.sum(axis=0)
            if i > 0:
                d = (d @ self.params[2 * i].T) * (1.0 - acts[i] ** 2)
        return grads


class Adam:
    def __init__(self, params, lr=3e-4, b1=0.9, b2=0.999, eps=1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


class RunningNorm:
    def __init__(self, dim):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = 1e-4

    def update(self, x):
        bm, bv, bc = x.mean(axis=0), x.var(axis=0), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10)


class Policy:
    """Gaussian policy + value function with observation normalisation."""

    def __init__(self, obs_dim, act_dim, hidden=(128, 128), seed=0, log_std=-0.7):
        rng = np.random.default_rng(seed)
        self.obs_dim, self.act_dim, self.hidden = obs_dim, act_dim, tuple(hidden)
        self.pi = MLP([obs_dim, *hidden, act_dim], rng, out_gain=0.01)
        self.vf = MLP([obs_dim, *hidden, 1], rng, out_gain=1.0)
        self.log_std = np.full(act_dim, float(log_std))
        self.norm = RunningNorm(obs_dim)

    def act(self, obs, rng=None, deterministic=False):
        x = self.norm(obs)
        mu, _ = self.pi.forward(x)
        v, _ = self.vf.forward(x)
        if deterministic:
            return mu, v[:, 0], None
        std = np.exp(self.log_std)
        a = mu + std * rng.normal(size=mu.shape)
        logp = (-0.5 * ((a - mu) / std) ** 2 - self.log_std - 0.5 * np.log(2 * np.pi)).sum(axis=1)
        return a, v[:, 0], logp

    def value(self, obs):
        return self.vf.forward(self.norm(obs))[0][:, 0]

    # ------------------------------------------------------------ persistence
    def save(self, path, meta=None):
        arrays = {f"pi{i}": p for i, p in enumerate(self.pi.params)}
        arrays.update({f"vf{i}": p for i, p in enumerate(self.vf.params)})
        arrays.update(log_std=self.log_std, norm_mean=self.norm.mean, norm_var=self.norm.var,
                      norm_count=np.array(self.norm.count),
                      meta=np.array(json.dumps({"obs_dim": self.obs_dim, "act_dim": self.act_dim,
                                                "hidden": list(self.hidden), **(meta or {})})))
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        p = cls(meta["obs_dim"], meta["act_dim"], meta["hidden"])
        p.pi.params = [z[f"pi{i}"] for i in range(len(p.pi.params))]
        p.vf.params = [z[f"vf{i}"] for i in range(len(p.vf.params))]
        p.log_std = z["log_std"]
        p.norm.mean, p.norm.var, p.norm.count = z["norm_mean"], z["norm_var"], float(z["norm_count"])
        p.meta = meta
        return p


class PPO:
    def __init__(self, policy: Policy, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, epochs=5, minibatches=4,
                 ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, seed=0):
        self.policy = policy
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.minibatches = epochs, minibatches
        self.ent_coef, self.vf_coef, self.max_grad_norm = ent_coef, vf_coef, max_grad_norm
        self.rng = np.random.default_rng(seed)
        self.pi_params = policy.pi.params + [policy.log_std]
        self.opt_pi = Adam(self.pi_params, lr)
        self.opt_vf = Adam(policy.vf.params, lr)

    def gae(self, rewards, values, dones, last_value):
        T = rewards.shape[0]
        adv = np.zeros_like(rewards)
        last = 0.0
        for t in reversed(range(T)):
            nv = last_value if t == T - 1 else values[t + 1]
            nonterm = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * nv * nonterm - values[t]
            last = delta + self.gamma * self.lam * nonterm * last
            adv[t] = last
        return adv, adv + values

    @staticmethod
    def _clip_grads(grads, max_norm):
        norm = np.sqrt(sum((g * g).sum() for g in grads))
        if norm > max_norm:
            grads = [g * (max_norm / (norm + 1e-8)) for g in grads]
        return grads, norm

    def update(self, obs, actions, logp_old, adv, returns):
        pol = self.policy
        x_all = pol.norm(obs)
        n = x_all.shape[0]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        stats = {"pi_loss": 0.0, "vf_loss": 0.0, "clipfrac": 0.0, "approx_kl": 0.0}
        count = 0
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for mb in np.array_split(perm, self.minibatches):
                x, a, lo, A, R = x_all[mb], actions[mb], logp_old[mb], adv[mb], returns[mb]
                B = len(mb)
                mu, acts = pol.pi.forward(x)
                std = np.exp(pol.log_std)
                z = (a - mu) / std
                logp = (-0.5 * z ** 2 - pol.log_std - 0.5 * np.log(2 * np.pi)).sum(axis=1)
                ratio = np.exp(logp - lo)
                cr = np.clip(ratio, 1 - self.clip, 1 + self.clip)
                unclipped = ratio * A <= cr * A
                dlogp = np.where(unclipped, -A * ratio, 0.0) / B          # dLoss/dlogp
                dmu = dlogp[:, None] * (z / std)
                dlogstd = (dlogp[:, None] * (z ** 2 - 1.0)).sum(axis=0) - self.ent_coef
                g_pi = pol.pi.backward(acts, dmu) + [dlogstd]
                g_pi, _ = self._clip_grads(g_pi, self.max_grad_norm)
                self.opt_pi.step(g_pi)
                np.clip(pol.log_std, -3.0, 0.5, out=pol.log_std)

                v, vacts = pol.vf.forward(x)
                dv = self.vf_coef * (v[:, 0] - R)[:, None] / B
                g_vf, _ = self._clip_grads(pol.vf.backward(vacts, dv), self.max_grad_norm)
                self.opt_vf.step(g_vf)

                stats["pi_loss"] += float(-np.minimum(ratio * A, cr * A).mean())
                stats["vf_loss"] += float(0.5 * ((v[:, 0] - R) ** 2).mean())
                stats["clipfrac"] += float((np.abs(ratio - 1) > self.clip).mean())
                stats["approx_kl"] += float(((ratio - 1) - np.log(ratio)).mean())
                count += 1
        return {k: v / count for k, v in stats.items()}
