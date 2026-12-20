"""Validate a trained racing policy in full-fidelity flightsim.

Training uses the fast batched model (:mod:`flightsim.rl.dynamics`: ideal rotors,
generic drag).  Here the same policy flies flightsim's scalar X500, with the
measured UIUC propeller tables, rotor drag and the OpenFOAM body-aero table, at
500 Hz.  The difference between the two is a stand-in for the sim-to-real gap:
a policy that only works in its training model fails here first.

    python -m flightsim.rl.validate runs/race/policy.npz --track figure8 --runs 20
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from ..environment import EnvironmentParams, Wind
from ..vehicle import Quadrotor, VehicleParams
from .dynamics import RateController
from .env import ActionMap, build_obs, vehicle_nominal, vehicle_radius
from .ppo import Policy
from .track import load_track


def fly(policy, track="figure8", laps=2, wind=(0.0, 0.0, 0.0), turbulence=0.0, seed=0, max_s=45.0,
        physics_rate=500, policy_rate=50, vehicle="x500"):
    """One deterministic flight; returns a dict with the trajectory and race result."""
    tr = load_track(track)
    vp = VehicleParams.from_dict({"preset": vehicle})
    nominal = vehicle_nominal(vehicle)
    start, yaw0 = tr.start()
    quad = Quadrotor(vp, initial_yaw=yaw0, initial_pos=start)
    quad.state.on_ground = False
    if quad.prop is not None:
        w = quad.prop.omega_for_thrust(vp.mass * 9.80665 / 4)
    else:
        w = vp.max_rotor_speed * math.sqrt(vp.mass * 9.80665 / 4 / vp.max_thrust_per_motor)
    quad.rotor_speed = [w] * 4
    ctrl = RateController(nominal)
    amap = ActionMap(nominal)
    env = Wind(EnvironmentParams(wind=tuple(wind), turbulence=turbulence), seed)
    radius = vehicle_radius(vehicle)
    dt = 1.0 / physics_rate
    sub = physics_rate // policy_rate
    gates = tr.gates
    n = len(gates)
    target, passed = 0, 0
    last = np.zeros((1, 4))
    traj, speed, events = [tuple(quad.state.pos)], [0.0], []
    result = "timeout"
    for k in range(int(max_s * policy_rate)):
        s = quad.state
        g1, g2 = gates[target % n], gates[(target + 1) % n]
        obs = build_obs(np.array([s.pos]), np.array([s.vel]), np.array([s.q]), np.array([s.omega]), last,
                        np.array([g1.pos]), np.array([math.radians(g1.yaw_deg)]),
                        np.array([g2.pos]), np.array([math.radians(g2.yaw_deg)]))
        a, _, _ = policy.act(obs, deterministic=True)
        a = np.clip(a, -1, 1)
        thrust, rates = amap(a)
        p0 = np.array(s.pos)
        for _ in range(sub):
            env.update(dt)
            u = ctrl(thrust, rates, np.array([quad.state.omega]))[0]
            quad.update_motors(list(u), 1.0, dt, env.velocity)
            quad.step(dt, env.velocity)
        last = a
        p1 = np.array(quad.state.pos)
        traj.append(tuple(p1))
        speed.append(float(np.linalg.norm(quad.state.vel)))
        # gate logic (same geometry as the training environment)
        for gi, g in enumerate(gates):
            y = math.radians(g.yaw_deg)
            nrm = np.array([math.cos(y), math.sin(y)])
            s0 = float((p0[:2] - g.pos[:2]) @ nrm)
            s1 = float((p1[:2] - g.pos[:2]) @ nrm)
            if (s0 < 0) == (s1 < 0) or s0 == s1:
                continue
            f = s0 / (s0 - s1)
            pc = p0 + f * (p1 - p0) - np.array(g.pos)
            lat = abs(-pc[0] * nrm[1] + pc[1] * nrm[0])
            vert = abs(pc[2])
            inside = lat <= g.width / 2 - radius and vert <= g.height / 2 - radius
            outer = lat <= g.width / 2 + g.frame + radius and vert <= g.height / 2 + g.frame + radius
            if outer and not inside:
                result = f"hit gate {gi} frame"
            elif inside and s0 < 0 and gi == target % n:
                passed += 1
                events.append((k / policy_rate, gi))
                target += 1
        if result.startswith("hit"):
            break
        if quad.crashed or p1[2] > -0.1:
            result = "ground"
            break
        if passed >= n * laps:
            result = "finished"
            break
    return {"trajectory": np.array(traj), "speed": np.array(speed), "result": result, "gates_passed": passed,
            "time": len(traj) / policy_rate, "events": events, "track": tr}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m flightsim.rl.validate", description=__doc__.splitlines()[0])
    ap.add_argument("policy")
    ap.add_argument("--track", default="figure8")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--wind", type=float, default=3.0, help="max mean wind speed (m/s), random direction")
    ap.add_argument("--turbulence", type=float, default=0.5)
    a = ap.parse_args(argv)
    pol = Policy.load(a.policy)
    rng = np.random.default_rng(0)
    ok = 0
    for r in range(a.runs):
        h = rng.uniform(-math.pi, math.pi)
        sp = rng.uniform(0, a.wind)
        res = fly(pol, a.track, wind=(sp * math.cos(h), sp * math.sin(h), 0.0), turbulence=a.turbulence, seed=r)
        ok += res["result"] == "finished"
        print(f"run {r:2d}  wind {sp:4.1f} m/s  {res['result']:>16s}  gates {res['gates_passed']:2d}  {res['time']:5.1f} s")
    print(f"{ok}/{a.runs} finished in full-fidelity flightsim (measured props + CFD body aero)")


if __name__ == "__main__":
    main()
