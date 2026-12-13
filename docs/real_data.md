# Real hardware data: X500 preset, measured propellers, CFD aerodynamics, 3D model

By default flightsim flies a generic 1.5 kg quad with an ideal `k·ω²` rotor law, so that existing scenarios keep
their meaning. `preset = "x500"` switches to a vehicle built entirely from published hardware data:

```toml
[vehicle]
preset = "x500"        # any other [vehicle] key overrides a preset value
```

```bash
flightsim run scenarios/hover.toml --set vehicle.preset=x500    # any scenario, on the real airframe
flightsim test scenarios/x500                                   # the X500 qualification scenarios
```

## 1. Airframe: Holybro X500 (PX4 SITL model)

Source: [PX4-gazebo-models](https://github.com/PX4/PX4-gazebo-models) `models/x500_base` and `models/x500`
(BSD-3-Clause; the licence is copied to `flightsim/assets/x500/LICENSE-PX4-models`). This is the model PX4's own
SITL uses for `gz_x500`.

| Quantity | PX4 model | flightsim `x500` preset |
|---|---|---|
| Mass | base_link 2.0 kg + 4 × 0.016 kg rotors | `mass = 2.064` |
| Inertia | ixx = iyy = 0.02166666, izz = 0.04 kg m² | same |
| Rotor positions | (±0.174, ±0.174, +0.06) m, FLU | `arm_length = 0.2461`, `rotor_z = -0.06` (FRD) |
| Motor time constants | up 0.0125 s, down 0.025 s | `motor_time_constant`, `motor_time_constant_down` |
| Max thrust per rotor | motorConstant 8.54858e-6 × (1000 rad/s)² = 8.55 N | 8.55 N (see §2) |
| Yaw moment constant | 0.016 m | 0.016 (FSW nominal); measured 0.0166 (§2) |
| Rotor drag | rotorDragCoefficient 8.06428e-5 | `rotor_drag_coeff` |

The visual mesh (NXP HoverGames carbon frame, 5010 motors and 13" props) is decimated by
`tools/assets/build_x500_assets.py`. It is used for the 3D replay (`x500_visual.json`, about 31k triangles) and as
the CFD geometry (`x500_airframe.stl`: frame and motors, no props).

## 2. Propellers: UIUC wind-tunnel data

Source: J. B. Brandt, R. W. Deters, G. K. Ananda, O. D. Dantsker and M. S. Selig, *UIUC Propeller Database*,
Vols. 1–4, University of Illinois at Urbana-Champaign, <https://m-selig.ae.illinois.edu/props/propDB.html>.
The files were read from a public mirror of the database (`github.com/amr120/UIUC_Propellers`).
`tools/props/build_prop_tables.py` converts the original static and advance-ratio sweep files into
`flightsim/assets/props/*.json`, keeping every measured point.

| Table | Propeller | Data |
|---|---|---|
| `apce_13x6.5` | APC Thin Electric 13×6.5 | static 1050–7470 rpm; J-sweeps at 3030, 4030, 5020, 6010 and 7000 rpm |
| `apcsf_10x4.7` | APC Slow Flyer 10×4.7 | static and J-sweeps at 4010–6510 rpm; for 10" / F450-class builds |

The X500's stock props are 13×4.5. The database has no measurements for that prop, so the closest rigid 13"
electric prop is used. In the X500 preset the maximum rotor speed is set so that the *measured* static thrust at
full command equals PX4's 8.55 N per rotor (485.5 rad/s, about 4640 rpm).

**Cross-check against PX4:** at X500 hover thrust the measured torque-to-thrust ratio of this prop is **0.0166 m**.
PX4's independently chosen `momentConstant` is 0.016 m (`tests/test_real_assets.py` checks this).

Rotor model (`flightsim/rotor.py`, `rotor_model = "measured"`):

* `J = V_axial / (n D)`; CT and CP interpolated in J and RPM. At J = 0 the static test is used, so
  Reynolds-number effects across RPM are included.
* Thrust `T = CT ρ n² D⁴`. Reaction torque `Q = CP ρ n² D⁵ / 2π` drives yaw.
* Shaft power `P = CP ρ n³ D⁵` drives the battery model (through `electrical_efficiency`), replacing the
  momentum-theory estimate.
* Climbing unloads the rotor: at 10 m/s axial inflow, thrust at full RPM drops by about 55%. The FSW has to
  close that gap with throttle, as on real hardware.
* In-plane H-force `−k_d ω v⊥` at each hub (PX4's `rotorDragCoefficient`), including the moment it produces
  about the CoG.

At hover the X500 preset draws about 160 W, giving roughly 23 min of endurance on 4S 5000 mAh.

**Not modelled:** vortex-ring state and descent through the rotor's own wake (J < 0 uses static data), blade
flapping beyond the linear H-force, and rotor-to-rotor and rotor-to-body interaction.

## 3. Body aerodynamics: OpenFOAM CFD

`tools/cfd/x500_aero_sweep.py` runs steady incompressible RANS on the airframe geometry and writes
`flightsim/assets/x500/x500_aero.json`. The vehicle loads it with `body_aero = "x500"`, which replaces the generic
`drag_linear` and `drag_quadratic`.

* **Mesh:** snappyHexMesh on a 4.8 m cube. Refinement levels 6/5/4 apply within 8/30/80 mm of the
  surface, with an extra wake region; 286,282 cells and 32,692 surface faces on the airframe. checkMesh flags 53 highly skewed faces (max skewness 10.3), which is acceptable for this purpose.
* **Solver:** OpenFOAM v1912 `simpleFoam`, k-ω SST with wall functions, 10 m/s freestream, 1% turbulence
  intensity. Every face of the domain uses `freestreamVelocity`/`freestreamPressure`, so one mesh serves every
  wind direction.
* **Directions:** 17 relative-wind directions: straight up and down, plus elevations −60°, −30°, 0°, 30° and
  60° at azimuths 0°, 45° and 90°.
* **Output:** force and moment about the CoG, stored as `CF = F/q` (m²) and `CM = M/q` (m³). At run time
  `F = q·CF(d)` and `M = q·CM(d)`, with bilinear interpolation over elevation and azimuth. The frame is mirrored
  in body x and y to cover the other quadrants.
* **Forces:** integrated from the surface pressure. The Debian/Ubuntu OpenFOAM v1912 build aborts when it loads
  any function object (`error in IOstream "sha1"`), so the patch pressure is exported with `foamToVTK` and
  integrated in Python. Viscous skin friction is not included; for bluff tubes and plates at Re ≈ 10⁴–10⁵ it
  is a small part of the drag.

Results (drag area `CdA = CF·d`, in m²; ×½ρV² gives newtons):

| Relative wind | d = air velocity relative to body (FRD) | CdA (m²) | Drag at 10 m/s |
|---|---|---|---|
| Fore/aft (body x) | (1.00, 0.00, 0.00) | 0.0210 | 1.29 N |
| Diagonal (45° between x and y) | (0.71, 0.71, 0.00) | 0.0271 | 1.66 N |
| Sideways (body y) | (0.00, 1.00, 0.00) | 0.0276 | 1.69 N |
| Air moving down past the frame (climbing) | (0.00, 0.00, 1.00) | 0.0437 | 2.68 N |
| Air moving up past the frame (descending) | (0.00, 0.00, -1.00) | 0.0470 | 2.88 N |
| Fore/aft, air 30° downward (climbing forward flight) | (0.87, 0.00, 0.50) | 0.0331 | 2.03 N |
| Fore/aft, air 30° upward (descending forward flight) | (0.87, 0.00, -0.50) | 0.0323 | 1.98 N |

Convergence: the force spread over the last 80 of 400 iterations is under 2% in every direction. Pitch moments from the landing gear are up to 59 mN·m, and roll moments up to 178 mN·m at 10 m/s.

**Limits:** the rotors and their wake are not in the CFD; in flight the rotor downwash changes body drag,
especially vertical drag. The results are steady RANS with wall functions on a mesh with no boundary layers,
so treat them as ±30% engineering numbers. Reynolds-number dependence is neglected (`F ∝ V²`). This is still a
large step up from a generic drag coefficient, because the table captures the real geometry's direction
dependence (frontal versus top area, and landing-gear moments).

Re-running the sweep needs OpenFOAM (`apt install openfoam` on Ubuntu provides v1912) and about 45 min on
4 cores:

```bash
python tools/cfd/x500_aero_sweep.py --work /tmp/x500cfd --jobs 4 --iters 400
```

## 4. 3D replay

Each HTML report embeds the X500 mesh (about 0.5 MB) and renders it with WebGL2. Orientation comes from the
truth roll, pitch and yaw. Props spin with each motor's command, and the camera orbits or follows the vehicle
along its flight path. It uses no external scripts and works offline.

## Rebuilding the assets

```bash
pip install trimesh pycollada fast-simplification numpy
git clone https://github.com/PX4/PX4-gazebo-models
python tools/assets/build_x500_assets.py PX4-gazebo-models/models/x500_base
python tools/props/build_prop_tables.py <UIUC_Propellers>/UIUC-propDB
python tools/cfd/x500_aero_sweep.py --work /tmp/x500cfd --jobs 4
```
