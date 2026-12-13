"""Real airframe presets.

Use from a scenario with ``[vehicle] preset = "x500"``; any other ``[vehicle]`` key
overrides the preset value.

x500
    Holybro X500 as modelled by PX4 SITL (``PX4-gazebo-models/models/x500_base`` and
    ``x500``, BSD-3-Clause, copy of the licence in ``flightsim/assets/x500``):

    ============================  ==========================================  =========
    parameter                     PX4 model value                              here
    ============================  ==========================================  =========
    base_link mass + 4 rotors     2.0 + 4 x 0.016 kg                           2.064 kg
    inertia ixx / iyy / izz       0.02166666 / 0.02166666 / 0.04 kg m^2        same
    rotor hub positions           (+-0.174, +-0.174, 0.06) m (FLU)             arm 0.2461 m
    timeConstantUp / Down         0.0125 / 0.025 s                             same
    rotorDragCoefficient          8.06428e-05                                  same
    motorConstant x 1000^2        8.549 N max thrust per rotor                 8.55 N
    momentConstant                0.016 m                                      0.016 (FSW nominal)
    ============================  ==========================================  =========

    Rotor: measured UIUC wind-tunnel data for the APC Thin Electric 13x6.5 (closest
    measured prop to the X500's 13" props), max rotor speed set so the *measured* static
    thrust at full command equals PX4's 8.55 N (about 4640 rpm). At hover the measured
    torque/thrust ratio is 0.0166 m, which independently matches PX4's momentConstant.
    Body aerodynamics: OpenFOAM RANS force/moment table of the X500 airframe mesh
    (``tools/cfd/x500_aero_sweep.py``).
"""

from __future__ import annotations

import math

PRESETS = {
    "x500": {
        "mass": 2.064,
        "arm_length": round(0.174 * math.sqrt(2.0), 4),
        "ixx": 0.02166666,
        "iyy": 0.02166666,
        "izz": 0.04,
        "max_thrust_per_motor": 8.55,
        "max_rotor_speed": 485.5,
        "torque_coeff": 0.016,
        "motor_time_constant": 0.0125,
        "motor_time_constant_down": 0.025,
        "prop_diameter": 0.3302,
        "rotor_model": "measured",
        "propeller": "apce_13x6.5",
        "rotor_drag_coeff": 8.06428e-05,
        "rotor_z": -0.06,
        "body_aero": "x500",
        "angular_damping": 0.002,
    },
}


def vehicle_preset(name: str) -> dict:
    if name not in PRESETS:
        raise ValueError(f"unknown vehicle preset '{name}' (known: {', '.join(sorted(PRESETS))})")
    return {"preset": name, **PRESETS[name]}
