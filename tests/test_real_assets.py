"""Real-hardware data: measured propeller tables, CFD body aero, X500 preset, 3D model."""

import json
import math
import os

import pytest

from flightsim.mathutil import GRAVITY
from flightsim.presets import PRESETS
from flightsim.report import visual_model
from flightsim.rotor import ASSETS, BodyAero, PropTable
from flightsim.scenario import load_scenario, randomize
from flightsim.vehicle import Quadrotor, VehicleParams

RHO = 1.225


@pytest.mark.parametrize("name", ["apce_13x6.5", "apcsf_10x4.7"])
def test_prop_table_reproduces_measured_static_points(name):
    p = PropTable.load(name)
    with open(os.path.join(ASSETS, "props", f"{name}.json")) as f:
        raw = json.load(f)
    for rpm, ct, cp in zip(raw["static"]["rpm"], raw["static"]["CT"], raw["static"]["CP"]):
        assert p.coeffs(0.0, rpm) == pytest.approx((ct, cp))
    # a measured J-sweep point is reproduced at its own RPM
    sw = raw["sweeps"][1]
    k = len(sw["J"]) // 2
    ct, cp = p.coeffs(sw["J"][k], sw["rpm"])
    assert ct == pytest.approx(sw["CT"][k], abs=0.004) and cp == pytest.approx(sw["CP"][k], abs=0.004)


def test_prop_thrust_falls_with_axial_inflow_and_descent_is_static():
    p = PropTable.load("apce_13x6.5")
    w = 450.0
    t0 = p.performance(w, 0.0, RHO)[0]
    t5 = p.performance(w, 5.0, RHO)[0]
    t10 = p.performance(w, 10.0, RHO)[0]
    assert t0 > t5 > t10 > 0.0
    assert p.performance(w, -3.0, RHO)[0] == pytest.approx(t0)    # vortex ring state not modelled
    assert p.performance(0.0, 0.0, RHO) == (0.0, 0.0, 0.0)


def test_measured_torque_ratio_matches_px4_moment_constant():
    """Independent check: the UIUC-measured Q/T at X500 hover thrust ~= PX4's momentConstant 0.016 m."""
    p = PropTable.load("apce_13x6.5")
    hover = PRESETS["x500"]["mass"] * GRAVITY / 4.0
    w = p.omega_for_thrust(hover)
    t, q, _ = p.performance(w, 0.0, RHO)
    assert q / t == pytest.approx(0.016, rel=0.1)
    # preset max rotor speed gives PX4's 8.55 N per rotor
    assert p.static_thrust(PRESETS["x500"]["max_rotor_speed"]) == pytest.approx(8.55, rel=0.01)


def test_x500_preset_and_overrides():
    v = VehicleParams.from_dict({"preset": "x500", "mass": 2.3})
    assert v.mass == 2.3 and v.izz == 0.04 and v.rotor_model == "measured"
    assert v.arm_length == pytest.approx(0.2461, abs=1e-3)
    with pytest.raises(ValueError):
        VehicleParams.from_dict({"preset": "nope"})


def test_montecarlo_scale_uses_preset_value():
    sc = {"vehicle": {"preset": "x500"}, "montecarlo": {"randomize": {"vehicle.mass": {"scale": [1.0, 1.0]}}}}
    out, drawn = randomize(sc, 3)
    assert drawn["vehicle.mass"] == pytest.approx(PRESETS["x500"]["mass"])


def test_x500_hovers_on_measured_rotors_and_reports_shaft_power():
    v = Quadrotor(VehicleParams.from_dict({"preset": "x500"}), initial_pos=(0, 0, -10))
    v.state.on_ground = False
    prop = PropTable.load("apce_13x6.5")
    u = prop.omega_for_thrust(v.mass * GRAVITY / 4.0) / v.p.max_rotor_speed
    v.rotor_speed = [u * v.p.max_rotor_speed] * 4                 # rotors already spun up
    for _ in range(500):
        v.update_motors([u] * 4, 1.0, 0.002)
        v.step(0.002)
    assert abs(v.state.vel[2]) < 0.05
    assert max(abs(x) for x in v.state.omega) < 1e-3              # torques balance
    assert 100.0 < v.shaft_power < 160.0                           # ~32 W per rotor


def test_rotor_drag_opposes_motion():
    v = Quadrotor(VehicleParams.from_dict({"preset": "x500", "body_aero": ""}), initial_pos=(0, 0, -10))
    v.state.on_ground = False
    v.rotor_speed = [380.0] * 4
    (fx, fy, fz), _ = v._aero_body((5.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert fx < 0.0 and abs(fy) < 1e-9


AERO = os.path.join(ASSETS, "x500", "x500_aero.json")


@pytest.mark.skipif(not os.path.exists(AERO), reason="CFD table not generated")
def test_cfd_body_aero_is_drag_like_and_mirror_symmetric():
    a = BodyAero.load("x500")
    for el in (-60, -30, 0, 30, 60, 89.9):
        for az in (0, 20, 45, 70, 90, 135, 200, 300):
            e, z = math.radians(el), math.radians(az)
            d = (math.cos(e) * math.cos(z), math.cos(e) * math.sin(z), math.sin(e))
            cf, _ = a.coeffs(d)
            assert sum(x * y for x, y in zip(cf, d)) > 0.0         # force has a drag component along the wind
    cf1, cm1 = a.coeffs((0.6, 0.8, 0.0))
    cf2, cm2 = a.coeffs((-0.6, 0.8, 0.0))
    assert cf2[0] == pytest.approx(-cf1[0]) and cf2[1] == pytest.approx(cf1[1])
    assert cm2[0] == pytest.approx(cm1[0]) and cm2[1] == pytest.approx(-cm1[1]) and cm2[2] == pytest.approx(-cm1[2])
    # sanity: frontal drag area of a 2 kg quad frame without rotors, 0.005 .. 0.1 m^2
    cda = a.coeffs((1.0, 0.0, 0.0))[0][0]
    assert 0.005 < cda < 0.1


def test_visual_model_is_embedded():
    m = json.loads(visual_model())
    assert set(m["meshes"]) == {"airframe", "prop_ccw", "prop_cw"} and len(m["hubs"]) == 4
    assert load_scenario("scenarios/x500/x500_survey.toml")["vehicle"]["preset"] == "x500"
