# Scenario reference

A scenario is a TOML (or JSON) file describing **one flight test**: the airframe and
environment, a timeline of ground-station commands, scheduled faults, and the pass/fail
criteria. Run `flightsim info` to list every fault and assertion type, and
`flightsim validate <files>` to check files without running them.

```toml
[scenario]
name = "wind_gusts"              # default: file name
description = "..."
duration = 55.0                  # s of simulated time
seed = 3                         # default seed (override with --seed)
default_asserts = true           # adds no_crash + fsw_healthy automatically

[sim]
physics_rate = 500               # Hz, RK4 rigid-body integration
controller_rate = 250            # Hz, FSW step rate (must divide physics_rate)
log_rate = 50                    # Hz, telemetry rate (must divide physics_rate)
fsw_timeout = 2.0                # s wall clock per step before the watchdog fires
provide_truth = false            # add ground truth to step messages (debug only)
actuator_delay_ms = 0            # transport delay FSW -> ESC
stop_after_crash = 1.0           # s

[vehicle]                        # all optional, defaults = 1.5 kg 450-class quad
mass = 1.5
arm_length = 0.225
ixx = 0.029
iyy = 0.029
izz = 0.055
max_thrust_per_motor = 8.0       # N at full battery
max_rotor_speed = 1000.0         # rad/s
torque_coeff = 0.016             # yaw torque / thrust (m)
motor_time_constant = 0.03       # s
drag_linear = [0.25, 0.25, 0.35]
drag_quadratic = 0.02
crash_vertical_speed = 3.0       # m/s touchdown speed that counts as a crash
crash_tilt_deg = 60.0
# real-hardware models (see docs/real_data.md)
preset = "x500"                  # load the Holybro X500 airframe; keys above override it
rotor_model = "ideal"            # "measured" = UIUC wind-tunnel propeller tables
propeller = "apce_13x6.5"        # table in flightsim/assets/props
motor_time_constant_down = 0.025 # s, asymmetric spin-down (0 = same as up)
rotor_drag_coeff = 8.06e-5       # in-plane rotor H-force, N/((m/s)(rad/s))
rotor_z = -0.06                  # rotor hub height, FRD (negative = above CoG)
body_aero = "x500"               # OpenFOAM airframe force/moment table (replaces drag_*)

[battery]
cells = 4
capacity_mah = 5000
initial_soc = 1.0
internal_resistance = 0.025

[environment]
wind = [6.0, 0.0, 0.0]           # NED m/s
turbulence = 1.2                 # gust sigma m/s (Gauss-Markov)
turbulence_tau = 2.0
mag_field = [0.21, 0.0, 0.42]    # gauss NED
home_lat = 47.397742
home_lon = 8.545594
home_alt = 488.0

[sensors]                        # noise/bias/rate per sensor - see flightsim/sensors.py
gps_latency = 0.1
gps_noise_h = 0.3
gps_drift_h = 0.8
gyro_bias_sigma = 0.003
# ...

[initial]
pos = [0, 0, 0]                  # n, e, alt (alt > 0 starts airborne)
yaw_deg = 0

[fsw]
spec = "cmd:./build/autopilot --sitl"   # optional default FSW for this scenario
[fsw.params]                     # free-form, passed to FSW in init.params
cruise_speed = 5.0
```

## Commands

```toml
[[commands]]
t = 9.0
cmd = "mission"
speed = 4.0
then = "land"                    # hold | land | rtl
waypoints = [[20, 0, 10], [20, 20, 10]]
```

`arm`, `disarm`, `takeoff{alt}`, `goto{n,e,alt,speed,yaw_deg}`, `mission{...}`, `hold`, `land`,
`rtl`, `set_param{name,value}`. They are passed to the FSW unchanged, so your FSW defines their semantics.

## Faults

Every fault has `t` (start time) and an optional `duration` (omit it to make the fault permanent).

| type | fields | models |
|---|---|---|
| `motor_failure` | `motor`, `efficiency` (0 = dead) | damaged prop, ESC failure |
| `sensor_dropout` | `sensor` | sensor stops producing data |
| `gps_dropout` | | jamming / sky blockage (fix = 0) |
| `sensor_stuck` | `sensor` | frozen driver: repeats last value |
| `sensor_bias` | `sensor`, `bias` (scalar or per axis) | calibration shift, thermal drift |
| `gps_glitch` | `offset` [n, e, d] | multipath / spoofing jump |
| `sensor_noise` | `sensor`, `scale` | vibration, EMI |
| `wind_gust` | `velocity` [n, e, d] | gust front |
| `battery_drop` | `soc` | cell failure |
| `payload_change` | `mass_delta` (kg) | payload release / pickup |
| `actuator_freeze` | | ESC bus hang (commands ignored) |
| `actuator_delay` | `ms` | bus congestion |
| `external_force` | `force` [n, e, d] N | tether, collision |

Sensors: `imu` (= `gyro` + `accel`), `gyro`, `accel`, `baro`, `mag`, `gps`, `battery`.

## Assertions

Assertions are evaluated against **ground truth** every controller tick. The report jumps to
the first violation.

| type | fields | passes when |
|---|---|---|
| `no_crash` | | no hard impact / rollover (automatic) |
| `fsw_healthy` | `max_invalid_outputs` | no hang, crash, exception or invalid output (automatic) |
| `reach` | `target` [n,e,alt], `tolerance`, `by` | target reached before `by` |
| `hold_position` | `target`, `tolerance`, `start`, `end` | stays within tolerance during the window |
| `landed` | `by`, `near` [n,e], `tolerance`, `max_motor` | on the ground, motors idle (at `by` or end) |
| `max_tilt` | `limit_deg`, `start`, `end` | tilt never exceeds limit |
| `altitude_range` | `min`, `max`, `start`, `end` | altitude stays inside the band |
| `max_speed` | `limit` | speed never exceeds limit |
| `geofence` | `radius`, `center`, `max_alt` | never leaves the cylinder |
| `battery_min` | `limit` (0–1) | charge never below limit |
| `event` | `name`, `after`, `by` | FSW emitted the event in the window |
| `no_event` | `name` | FSW never emitted it |
| `mode` | `mode`, `by` | FSW entered the mode |
| `max_compute_ms` | `limit`, `percentile` | FSW step wall time within budget (host dependent) |

Every assertion accepts `name` for a custom label, plus `start`/`end` (or `after`) windows where relevant.

## Monte Carlo

```toml
[montecarlo]
runs = 50
seed_start = 100

[montecarlo.randomize]
"vehicle.mass"         = { scale = [0.85, 1.2] }        # multiply nominal
"environment.wind"     = [{ uniform = [-6, 6] }, { uniform = [-6, 6] }, 0.0]
"sensors.mag_hard_iron" = [{ normal = [0, 0.02] }, { normal = [0, 0.02] }, { normal = [0, 0.02] }]
"initial.yaw_deg"      = { uniform = [-180, 180] }
"battery.cells"        = { choice = [4, 6] }
```

`flightsim test scenarios/montecarlo --runs 200 -j 16` runs the campaign in parallel and reports
the pass rate per assertion. Each failing seed comes with a one-line reproduce command:

```
flightsim run scenarios/montecarlo/mission_dispersion.toml --seed 137 --montecarlo --fsw ...
```

The FSW is always told the **nominal** airframe, so randomisation exposes its robustness to
model mismatch.
