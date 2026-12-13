"""Watchdogs and failure detection: the things that make a SITL harness trustworthy."""
import copy
import json
import sys

import pytest

from flightsim.fsw import FSWError, PythonFSW, make_fsw, validate_actuators
from flightsim.simulator import Simulation

from conftest import FIXTURES, REFERENCE, minimal


def run(sc, spec, timeout=2.0):
    return Simulation(sc, make_fsw(spec, timeout=timeout)).run()


def assertion(r, name):
    return next(a for a in r["assertions"] if a["type"] == name)


def test_python_exception_is_captured_with_traceback():
    r = run(minimal(2.0), f"py:{FIXTURES}:Raises")
    assert not r["passed"]
    assert r["error"]["kind"] == "fsw_exception"
    assert "ZeroDivisionError" in r["error"]["message"] and "Traceback" in r["error"]["message"]
    a = assertion(r, "fsw_healthy")
    assert not a["passed"] and abs(a["t_fail"] - 49 / 250) < 0.01


def test_nan_output_flagged():
    r = run(minimal(1.0), f"py:{FIXTURES}:EmitsNaN")
    a = assertion(r, "fsw_healthy")
    assert not a["passed"] and "not a finite number" in a["message"]
    assert r["stats"]["invalid_outputs"] > 0


def test_wrong_motor_count_flagged():
    r = run(minimal(0.5), f"py:{FIXTURES}:WrongArity")
    assert not assertion(r, "fsw_healthy")["passed"]


def test_process_hang_triggers_watchdog():
    r = run(minimal(2.0), f"cmd:{sys.executable} {FIXTURES} hang", timeout=0.3)
    assert r["error"]["kind"] == "fsw_timeout"
    assert not r["passed"]


def test_process_exit_detected_with_code_and_stderr():
    r = run(minimal(2.0), f"cmd:{sys.executable} {FIXTURES} exit")
    assert r["error"]["kind"] == "fsw_crash"
    assert "exit code 3" in r["error"]["message"]
    assert any("watchdog bite" in line for _, line in r["fsw_output"])


def test_stdout_noise_is_tolerated_and_captured():
    r = run(minimal(1.0), f"cmd:{sys.executable} {FIXTURES} noise")
    assert r["error"] is None
    assert any("debug tick" in line for _, line in r["fsw_output"])
    assert any(e["kind"] == "fsw_event" and e["name"] == "tick" for e in r["events"])


def test_missing_binary_is_reported():
    r = run(minimal(0.5), "cmd:/nonexistent/fsw_binary")
    assert r["error"]["kind"] == "fsw_crash"


def test_validate_actuators():
    assert validate_actuators({"motors": [0.5, 0.5, 0.5, 0.5]}) == ([0.5] * 4, [])
    m, probs = validate_actuators({"motors": [1.5, -0.2, 0.5, 0.5]})
    assert m == [1.0, 0.0, 0.5, 0.5] and len(probs) == 2
    assert validate_actuators({}) == (None, [])


def test_determinism_same_seed_bit_identical():
    from flightsim.scenario import load_scenario
    sc = load_scenario("scenarios/hover.toml")
    sc["scenario"]["duration"] = 12.0
    a = Simulation(copy.deepcopy(sc), make_fsw(REFERENCE)).run()
    b = Simulation(copy.deepcopy(sc), make_fsw(REFERENCE)).run()
    c = Simulation(copy.deepcopy(sc), make_fsw(REFERENCE), seed=99).run()
    strip = lambda r: {k: v for k, v in r["telemetry"]["channels"].items() if k != "fsw_step_ms"}
    assert strip(a) == strip(b)
    assert strip(a) != strip(c)


def test_inprocess_and_subprocess_transports_agree():
    from flightsim.scenario import load_scenario
    sc = load_scenario("scenarios/hover.toml")
    sc["scenario"]["duration"] = 8.0
    a = Simulation(copy.deepcopy(sc), make_fsw(REFERENCE)).run()
    b = Simulation(copy.deepcopy(sc), make_fsw(f"cmd:{sys.executable} examples/reference_fsw/fsw.py")).run()
    for k in ("pos_n", "alt", "roll", "motor_cmd[0]"):
        assert a["telemetry"]["channels"][k] == b["telemetry"]["channels"][k]


def test_crash_detected_and_sim_stops_early():
    sc = minimal(30.0, initial={"pos": [0, 0, 30]})
    r = run(sc, f"py:{FIXTURES}:Base")
    assert r["crashed"] and not assertion(r, "no_crash")["passed"]
    assert r["stats"]["sim_time"] < 5.0
    assert any(e["kind"] == "crash" for e in r["events"])


def test_ground_truth_only_when_requested():
    seen = {}

    class Spy:
        def init(self, m):
            seen["init"] = m
            return {}

        def step(self, m):
            seen["step"] = m
            return {"motors": [0] * 4}

    import flightsim.fsw as f
    fsw = f.PythonFSW(f"{FIXTURES}:Base")
    fsw.cls = Spy
    Simulation(minimal(0.1), fsw).run()
    assert "truth" not in seen["step"]
    assert seen["init"]["protocol"] == 1 and seen["init"]["vehicle"]["mass"] == 1.5
    fsw2 = f.PythonFSW(f"{FIXTURES}:Base")
    fsw2.cls = Spy
    Simulation(minimal(0.1, sim={"provide_truth": True}), fsw2).run()
    assert "truth" in seen["step"]
