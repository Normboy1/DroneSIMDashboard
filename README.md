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
PASS  low_battery_rtl              1/1 (100%)
...
6/11 runs passed in 5.1s. Summary: runs/index.html
```

(With the default conditions, the bundled reference autopilot passes all 11 scenarios. The stress run shows how
one `--set` turns the suite into a new test campaign: without GNSS, the vehicle drifts out of
the geofence in a 7 m/s wind.)

## Why it is built this way

| Need | What flightsim does |
|---|---|
| **Reproduce any failure exactly** | Lockstep simulation, fixed-step RK4 physics and per-subsystem seeded RNG streams. The same scenario + seed + FSW gives bit-identical telemetry on any machine. Every failure prints a one-line `reproduce:` command. |
| **Test real flight code, not a model of it** | Language-agnostic [protocol](docs/protocol.md): NDJSON over stdio or TCP. C, C++, Rust, Go, Ada and Python all plug in the same way. Attach a debugger and sit on a breakpoint: physics waits. |
| **Catch the failures that matter** | Watchdogs detect FSW hangs, crashes (with exit signal), exceptions, NaN/out-of-range actuator output and compute-budget overruns. |
| **Realistic inputs** | IMU/baro/mag/GNSS models with noise, turn-on bias, bias random walk, correlated GNSS drift, 100 ms GNSS latency, saturation and per-sensor rates. Battery voltage sag feeds back into thrust. |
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
  environment.py           wind + turbulence, atmosphere, LiPo battery model
  sensors.py               IMU / baro / mag / GNSS / battery monitor models
  faults.py                fault-injection library
  assertions.py            streaming pass/fail checks
  fsw.py                   FSW adapters (python, subprocess, tcp), watchdog, output validation
  simulator.py             lockstep simulation loop and telemetry
  scenario.py              scenario loading, validation, overrides, Monte Carlo draws
  runner.py, cli.py        suites, parallel campaigns, CLI
  report.py, dashboard/    HTML debug report, JUnit, batch index
scenarios/                 qualification suite (11 scenarios incl. Monte Carlo)
examples/reference_fsw/    full reference autopilot (EKF-lite, cascaded PID, modes, failsafes)
examples/c_fsw/            minimal C autopilot showing the compiled-FSW integration
docs/                      protocol and scenario reference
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
quadrotor with first-order motors, momentum-theory battery draw, linear and quadratic drag and
flat-ground contact. It does not model blade-element aerodynamics, ground effect, vibration
spectra, terrain or obstacles. For final qualification, pair it with HIL and flight tests.
