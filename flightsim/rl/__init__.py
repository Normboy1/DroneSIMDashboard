"""Reinforcement-learning racing environment built on flightsim's dynamics (needs numpy).

* :mod:`.track` - gate courses (built-in, TOML, procedural)
* :mod:`.dynamics` - batched numpy quadrotor (cross-checked against flightsim.vehicle)
* :mod:`.randomization` - domain randomisation of physics, wind, sensors, latency, faults
* :mod:`.env` - vectorised Gymnasium-style environment (+ single-env ``RacingEnv``)
* :mod:`.ppo` - dependency-free PPO
* :mod:`.train` - parallel training with an automatic difficulty curriculum
* :mod:`.validate` - fly a trained policy in full-fidelity flightsim (sim-to-real check)
"""
