# flightsim FSW protocol, version 1

Your flight software (FSW) talks to flightsim through one small, language-neutral
protocol: **newline-delimited JSON (NDJSON), lockstep request/response.** The
simulator sends one JSON object per line and blocks until the FSW answers with one
JSON object per line. Physics does not advance while the FSW is computing. This has
three consequences:

* Runs are **bit-for-bit reproducible**: same scenario + seed + FSW build gives the same result.
* You can **stop at a debugger breakpoint** inside your FSW for as long as you like
  (pass `--timeout 3600` so the watchdog doesn't fire).
* Host speed doesn't matter. CI machines and laptops produce identical traces.

## Transports

| Spec | Use for |
|---|---|
| `cmd:<command line>` | Any executable. Messages go to its **stdin**, replies are read from its **stdout**. **stderr** is captured, time-stamped with sim time, and shown in the report. |
| `tcp:<host>:<port>` | FSW running elsewhere (QEMU/Renode target, a container, a dev board bridge). flightsim connects as a client; same NDJSON framing. |
| `py:<file.py or module>:<Class>` | In-process Python (fastest). The class implements `init(msg) -> dict` and `step(msg) -> dict`. |

Lines on stdout that don't start with `{` are treated as printf debugging. They are kept in the
FSW console log and never break the protocol.

## Frames and units

* World frame **NED** (north, east, down) in metres, origin at home. Body frame **FRD**
  (forward, right, down).
* Angles in radians, rates in rad/s, accelerations in m/s², magnetic field in gauss.
* Quaternions `[w, x, y, z]`, rotating body → world.
* Motor order (quad X, PX4 convention):
  `0` front-right CCW · `1` rear-left CCW · `2` front-left CW · `3` rear-right CW.
* Motor command `u ∈ [0, 1]`. Rotor speed ∝ `u × battery voltage`, and thrust ∝ speed².
  Thrust is therefore **quadratic** in `u` and sags as the battery drains, just like real ESCs.

## Messages: simulator → FSW

### `init` (once)

```json
{"type": "init", "protocol": 1, "simulator": "flightsim 1.0.0", "scenario": "hover", "seed": 1,
 "controller_rate": 250,
 "home": {"lat": 47.397742, "lon": 8.545594, "alt": 488.0},
 "vehicle": {"mass": 1.5, "arm_length": 0.225, "ixx": 0.029, "iyy": 0.029, "izz": 0.055,
             "max_thrust_per_motor": 8.0, "torque_coeff": 0.016, "motor_time_constant": 0.03, "...": "..."},
 "battery": {"cells": 4, "capacity_mah": 5000},
 "motors": {"count": 4, "layout": "quad_x", "order": ["front_right_ccw", "rear_left_ccw", "front_left_cw", "rear_right_cw"]},
 "params": {}}
```

`vehicle` holds **nominal** airframe parameters. In Monte Carlo runs the true values
differ (`montecarlo.randomize`), as they do on real hardware. `params` is the
scenario's free-form `[fsw.params]` table, for your own tuning parameters.

Reply: `{"type": "ready", "name": "my-autopilot", "version": "2.4.1"}`. The name and version appear in reports.

### `step` (every controller tick)

```json
{"type": "step", "seq": 812, "t": 3.248,
 "sensors": {
   "imu":     {"t": 3.248, "gyro": [0.001, -0.004, 0.0], "accel": [0.03, -0.01, -9.79]},
   "baro":    {"t": 3.24, "alt": 491.37, "pressure": 95560.1, "temperature": 20.0},
   "mag":     {"t": 3.24, "field": [0.209, 0.004, 0.421]},
   "gps":     {"t": 3.1, "fix": 3, "sats": 14, "lat": 47.3977421, "lon": 8.5455938, "alt": 491.2,
               "vel": [0.01, -0.02, -1.9], "eph": 0.45, "epv": 0.9},
   "battery": {"t": 3.2, "voltage": 16.41, "current": 13.2, "remaining": 0.973}
 },
 "commands": [{"cmd": "takeoff", "alt": 10.0}]}
```

* A sensor key is present **only when that sensor produced a new sample** since the previous
  tick. The IMU arrives every tick, averaged over the interval. Baro and mag arrive at 50 Hz,
  GNSS at 10 Hz, and the battery monitor at 10 Hz.
* `gps.t` is the **measurement** time. GNSS arrives `gps_latency` seconds late (default 100 ms),
  and good FSW compensates for this.
* `accel` is **specific force**: it reads `[0, 0, -9.81]` when level and at rest.
* GNSS loss shows up as `"fix": 0` with `lat`/`lon`/`vel` set to `null`.
* `commands` are ground-station commands from the scenario timeline: `arm`, `disarm`,
  `takeoff{alt}`, `goto{n,e,alt,speed?,yaw_deg?}`, `mission{waypoints:[[n,e,alt],…],speed?,then?}`,
  `hold`, `land`, `rtl`, `set_param{name,value}`. Positions are local NED metres from home,
  with `alt` positive up. Your FSW decides what each command means.
* `truth` (position, velocity, quaternion, rates) is included only when the scenario sets
  `sim.provide_truth = true`. Use it to debug a controller in isolation from the estimator,
  never in qualification runs.

### `shutdown`

`{"type": "shutdown"}`. Exit cleanly. The process is killed after 1 s.

## Message: FSW → simulator

```json
{"type": "actuators",
 "motors": [0.612, 0.598, 0.605, 0.611],
 "mode": "HOLD",
 "events": ["takeoff_complete"],
 "text": ["HOLD: takeoff complete"],
 "log": {"est_alt": 9.98, "sp_alt": 10.0, "est_roll": 0.4, "vel_int": [0.1, -0.02, 0.4]}}
```

| Field | Required | Meaning |
|---|---|---|
| `motors` | yes (omit or `null` = hold previous) | 4 commands in [0, 1]. NaN, inf, wrong length or out-of-range values are **flagged as invalid output** (fails `fsw_healthy`). Out-of-range values are clamped. |
| `mode` | no | Current flight mode. Changes become `mode` events, and assertions can check them. |
| `events` | no | Named events (e.g. `failsafe_gps_lost`). Scenario assertions can require them (`event`) or forbid them (`no_event`). |
| `text` | no | Human-readable status messages, shown on the report timeline. |
| `log` | no | Numbers or short number arrays. Every key becomes a telemetry channel `fsw.<key>`, plotted against ground truth. |

### Log naming convention (automatic overlays)

The report overlays these channels on the matching ground-truth plots and the ground-track map,
which is the fastest way to tell estimator bugs from controller bugs:

| Truth | Setpoint key | Estimate key |
|---|---|---|
| Altitude | `sp_alt` | `est_alt` |
| North / East | `sp_n`, `sp_e` | `est_n`, `est_e` |
| Roll / Pitch / Yaw (deg) | `sp_roll`, `sp_pitch`, `sp_yaw` | `est_roll`, `est_pitch`, `est_yaw` |

Any other key can be plotted with the dashboard's "Any channel" panel.

## Failure detection

| Condition | Result kind | Detected by |
|---|---|---|
| No reply within `--timeout` / `sim.fsw_timeout` (wall clock, default 2 s) | `fsw_timeout` | watchdog |
| Process exits / socket closes | `fsw_crash` (with exit code or signal, e.g. `SIGSEGV`) | reader thread |
| Python exception | `fsw_exception` (with traceback) | adapter |
| Unparseable JSON line | `protocol_error` | adapter |
| NaN / inf / out-of-range / wrong-arity motors | invalid output | validator |

After a fatal FSW failure the ESCs see signal loss and stop the motors. The simulation keeps
running for 3 s, so the consequence (usually a crash) is recorded.

## Minimal FSW in any language

```python
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if msg["type"] == "init":
        out = {"type": "ready", "name": "skeleton", "version": "0.1"}
    elif msg["type"] == "shutdown":
        break
    else:
        out = {"motors": [0.0, 0.0, 0.0, 0.0]}
    print(json.dumps(out), flush=True)
```

For a working compiled example, see `examples/c_fsw/hover_fsw.c`. For a full autopilot, see
`examples/reference_fsw/`.
