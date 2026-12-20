# flightsim: a SITL test harness for flight software

**flightsim** is a deterministic software-in-the-loop (SITL) simulator for testing and debugging
multicopter flight software. Connect your autopilot in any language. flightsim then flies it
through scripted missions while injecting faults, judges every run against pass/fail criteria,
and gives you a reproducible, frame-by-frame debug report for each failure.

```
$ flightsim test scenarios -j 4 --set environment.wind=[7,0,0]      # stress: 7 m/s wind everywhere
...
PASS  actuator_glitch              1/1 (100%)
FAIL  gps_dropout                  0/1 (0%)  geofence(r=25m) x1
PASS  gps_glitch                   1/1 (100%)
FAIL  hover                        0/1 (0%)  max_tilt<=15deg x1
...
PASS  x500_survey                  1/1 (100%)

8/13 runs passed in 9.5s. Summary: runs/index.html
```

(With the default conditions, the bundled reference autopilot passes all 13 scenarios. The stress run shows how
one `--set` turns the suite into a new test campaign: without GNSS, the vehicle drifts out of
the geofence in a 7 m/s wind.)

## Why it is built this way

| Need | What flightsim does |
|---|---|
| **Reproduce any failure exactly** | Lockstep simulation, fixed-step RK4 physics and per-subsystem seeded RNG streams. The same scenario + seed + FSW gives bit-identical telemetry on any machine. Every failure prints a one-line `reproduce:` command. |
| **Test real flight code, not a model of it** | Language-agnostic [protocol](docs/protocol.md): NDJSON over stdio or TCP. C, C++, Rust, Go, Ada and Python all plug in the same way. Attach a debugger and sit on a breakpoint: physics waits. |
| **Catch the failures that matter** | Watchdogs detect FSW hangs, crashes (with exit signal), exceptions, NaN/out-of-range actuator output and compute-budget overruns. |
| **Realistic inputs** | IMU/baro/mag/GNSS models with noise, turn-on bias, bias random walk, correlated GNSS drift, 100 ms GNSS latency, saturation and per-sensor rates. Battery voltage sag feeds back into thrust. |
| **Real hardware data** | `preset = "x500"` flies a Holybro X500 with PX4's SITL mass, inertia and motor lag, measured UIUC wind-tunnel propeller data (thrust, torque and power vs advance ratio and RPM), and an airframe force and moment table computed with OpenFOAM CFD on the real frame geometry. See [docs/real_data.md](docs/real_data.md). |
| **3D replay** | Every report has a WebGL 3D replay of the flight with the X500 mesh (PX4 models, BSD-3) and spinning props, synced to the charts. It works offline, with no CDN. |
| **Fault injection** | 13 fault types on a timeline: motor loss, sensor dropout/stuck/bias/noise, GNSS glitch and jamming, gusts, cell failure, payload release, ESC bus freeze and latency, external forces. |
| **Objective pass/fail** | 14 streaming assertion types evaluated against ground truth, each reporting the first moment of violation. |
| **Statistical confidence** | Monte Carlo campaigns randomise airframe, wind and sensor errors across seeds, run in parallel, and report pass rates per requirement. |
| **CI-native** | Exit codes, JUnit XML, JSON summaries and a self-contained HTML report per run. GitHub Actions workflow included. |
| **Zero dependencies** | Pure Python ≥ 3.11 standard library. The core runs about 35× faster than real time with the reference autopilot. |

## Quick start

```bash
pip install -e .                       # or: python -m flightsim ...
flightsim run scenarios/hover.toml     # flies the bundled reference autopilot
open runs/hover/seed_1/report.html     # interactive debug report
```

Test **your** flight software:

```bash
# any executable speaking the protocol on stdin/stdout
flightsim test scenarios --fsw "cmd:./build/my_autopilot --sitl"

# FSW running elsewhere (QEMU/Renode target, container, HIL bridge)
flightsim test scenarios --fsw tcp:127.0.0.1:5760

# in-process Python
flightsim test scenarios --fsw py:my_fsw.py:Autopilot
```

The protocol fits on one page: read `init`, then for each `step` message (sensors + commands)
reply with four motor commands. See **[docs/protocol.md](docs/protocol.md)** and the C example
in [`examples/c_fsw/hover_fsw.c`](examples/c_fsw/hover_fsw.c).

## Debugging workflow

1. **A run fails in CI.** The JUnit output names the assertion, the time of first violation,
   and a reproduce command:
   ```
   [t=20.32s] hold[0, 0, 10]@[12,38]: position error 2.00 m exceeded 2.0 m
   reproduce: flightsim run scenarios/gps_glitch.toml --seed 5 --fsw 'cmd:./build/autopilot'
   ```
2. **Open the report** (`runs/<scenario>/seed_<n>/report.html`, uploaded as a CI artifact). It
   opens at the failure. It shows the ground track, truth vs. FSW setpoint vs. FSW estimate for
   position and attitude, motor commands, battery, wind, fault windows, mode changes, events and
   the FSW's own stderr, all on one scrubbable timeline. When the estimate diverges from truth
   but the setpoint is tracked, it's an estimator bug. When the estimate is right but tracking is
   poor, it's a controller bug.
3. **Re-run locally under a debugger.** It reproduces bit-for-bit:
   ```bash
   flightsim run scenarios/gps_glitch.toml --seed 5 --timeout 3600 \
       --fsw "cmd:gdbserver :2345 ./build/autopilot --sitl"
   ```
4. **Isolate.** Use `--set sim.provide_truth=true` to feed the controller perfect state,
   `--set environment.turbulence=0` to strip disturbances, and `--set` on any scenario value.
5. **Check robustness.** Use `flightsim test scenarios/montecarlo --runs 200 -j 16` to get
   pass rates per requirement with every failing seed listed.

To get your FSW's internals onto the plots, return a `log` object each step. Keys named
`est_*` and `sp_*` overlay automatically on truth. See
[log conventions](docs/protocol.md#log-naming-convention-automatic-overlays).

## Repository layout

```
flightsim/                 the simulator (stdlib only)
  vehicle.py               6-DOF quadrotor rigid body, motors, ground contact, crash detection
  rotor.py                 measured-propeller rotor model + CFD body-aero table lookup
  presets.py               real airframe presets (Holybro X500)
  assets/                  propeller tables (UIUC), X500 meshes and CFD aero table
  environment.py           wind + turbulence, atmosphere, LiPo battery model
  sensors.py               IMU / baro / mag / GNSS / battery monitor models
  faults.py                fault-injection library
  assertions.py            streaming pass/fail checks
  fsw.py                   FSW adapters (python, subprocess, tcp), watchdog, output validation
  simulator.py             lockstep simulation loop and telemetry
  scenario.py              scenario loading, validation, overrides, Monte Carlo draws
  runner.py, cli.py        suites, parallel campaigns, CLI
  report.py, dashboard/    HTML debug report, JUnit, batch index
scenarios/                 qualification suite (13 scenarios incl. Monte Carlo and X500)
examples/reference_fsw/    full reference autopilot (EKF-lite, cascaded PID, modes, failsafes)
examples/c_fsw/            minimal C autopilot showing the compiled-FSW integration
docs/                      protocol, scenario and real-data reference
tools/                     asset pipeline: PX4 mesh import, UIUC prop tables, OpenFOAM CFD sweep
tests/                     pytest suite (physics, watchdogs, determinism, regression)
```

## Scenario suite

| Scenario | What it qualifies |
|---|---|
| `hover` | takeoff, position hold, landing accuracy |
| `square_mission` | waypoint sequencing, speed/tilt limits, geofence |
| `wind_gusts` | disturbance rejection: 6 m/s wind, turbulence, 5 m/s crosswind gust |
| `gps_dropout` | GNSS-loss detection within 2 s and safe attitude-mode landing |
| `gps_glitch` | innovation gating: must not chase a 15 m multipath jump |
| `low_battery_rtl` | battery failsafe triggers RTL and lands at home |
| `motor_degradation` | 30% thrust loss on one motor mid-flight |
| `payload_drop` | 30% mass change in flight |
| `sensor_faults` | gyro bias step, magnetometer noise, stuck barometer |
| `actuator_glitch` | ESC bus freeze and added actuator latency |
| `x500/x500_survey` | X500 preset: 8 m/s survey legs in a 5 m/s crosswind on measured rotors + CFD aero |
| `x500/x500_climb_descent` | X500 preset: fast 40 m climb where rotor thrust falls off with advance ratio |
| `montecarlo/mission_dispersion` | randomised airframe, wind, sensor errors and heading |

Write your own: see **[docs/scenarios.md](docs/scenarios.md)**.

## Development

```bash
pip install -e ".[dev]"
pytest -q                 # ~35 tests, ~12 s
make -C examples/c_fsw    # build the C example (also exercised by the tests)
```

## Model fidelity and limits

flightsim targets **flight-software logic and control-loop verification**: estimator behaviour,
mode logic, failsafes, robustness to sensor and actuator faults, and timing. It models a
quadrotor with first-order motors and flat-ground contact. Thrust, torque and power come either from an
ideal k·ω² law or from measured propeller data. Body drag is either generic or a CFD force and
moment table. It does not model rotor-wake interaction with the body, vortex-ring state, ground effect,
vibration spectra, terrain or obstacles; [docs/real_data.md](docs/real_data.md) lists the limits of
each data source. For final qualification, pair it with HIL and flight tests.

## Training autonomous racing pilots (`flightsim.rl`)

An RL environment built on flightsim's dynamics, following the publicly described
recipe for training autonomy in simulation: many simulated vehicles in parallel,
reinforcement learning, randomised worlds, difficulty that rises with skill, and a
validation pass in a higher-fidelity model before anything flies.

```bash
pip install -e ".[rl]"                                   # numpy, gymnasium, matplotlib
python -m flightsim.rl.train --steps 20e6 --out runs/race      # ~25 min on 4 CPU cores
python -m flightsim.rl.validate runs/race/policy.npz --track figure8 --runs 20
python -m flightsim.rl.render runs/race
```

* **Environment** (`flightsim.rl.env.VectorRacingEnv`): N quadrotors stepped together in
  numpy, Gymnasium vector-env API, automatic reset; `RacingEnv` is a single-vehicle
  `gymnasium.Env`. Action: collective thrust + body rates (tracked by an inner rate loop at
  200 Hz); observation: next two gates, velocity, attitude, rates in the heading frame.
* **Physics**: the batched model reproduces `flightsim.vehicle.Quadrotor` to machine
  precision (`tests/test_rl.py`), X500 parameters by default.
* **Domain randomisation**: mass, inertia, thrust, motor lag, drag, battery sag, wind and
  turbulence, sensor noise, one-step latency and mid-flight motor degradation; a curriculum
  widens the ranges (and shrinks the gates to true size) as the success rate rises.
* **Tracks**: `oval`, `figure8`, `slalom`, `split_s` (also as TOML in `tracks/`, edit or add
  your own) plus a procedural generator so the policy learns courses, not one memorised line.
* **Validation**: `flightsim.rl.validate` flies the policy in full flightsim (measured UIUC
  props, rotor drag, CFD body aero, 500 Hz). A 22.6 M-step policy finished 10 of 10 two-lap
  figure-8 runs there in up to 3 m/s wind, 5/5 oval, 5/5 split-S and 3/5 slalom.
