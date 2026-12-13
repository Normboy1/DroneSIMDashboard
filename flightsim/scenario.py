"""Scenario loading, validation, overrides and Monte Carlo randomisation."""

from __future__ import annotations

import copy
import json
import os
import tomllib

from .assertions import build_assertion
from .environment import BatteryParams, EnvironmentParams
from .faults import build_fault
from .mathutil import derive_rng
from .sensors import SensorParams
from .vehicle import VehicleParams

DEFAULT_SIM = {
    "physics_rate": 500,
    "controller_rate": 250,
    "log_rate": 50,
    "fsw_timeout": 2.0,          # wall-clock watchdog per step, seconds
    "provide_truth": False,      # include ground truth in step messages (debug only!)
    "actuator_delay_ms": 0.0,
    "stop_after_crash": 1.0,     # keep simulating this long after a crash, s
}

TOP_LEVEL_KEYS = {"scenario", "sim", "vehicle", "battery", "environment", "sensors", "initial",
                  "fsw", "commands", "faults", "assert", "montecarlo"}

KNOWN_COMMANDS = {"arm", "disarm", "takeoff", "land", "rtl", "goto", "mission", "hold", "set_param"}


class ScenarioError(ValueError):
    pass


def load_scenario(path: str) -> dict:
    with open(path, "rb") as f:
        if path.endswith(".json"):
            data = json.load(f)
        else:
            data = tomllib.load(f)
    data.setdefault("scenario", {})
    data["scenario"].setdefault("name", os.path.splitext(os.path.basename(path))[0])
    data["_path"] = os.path.abspath(path)
    validate(data)
    return data


def _parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def set_path(data: dict, dotted: str, value):
    keys = dotted.split(".")
    cur = data
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def get_path(data: dict, dotted: str, default=None):
    cur = data
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def apply_overrides(data: dict, overrides) -> dict:
    """Apply ``key.path=value`` overrides (value parsed as JSON when possible)."""
    data = copy.deepcopy(data)
    for item in overrides or []:
        if "=" not in item:
            raise ScenarioError(f"override must be key=value, got '{item}'")
        k, v = item.split("=", 1)
        set_path(data, k.strip(), _parse_value(v.strip()))
    validate(data)
    return data


def validate(data: dict):
    """Fail fast with a readable message instead of mid-run."""
    unknown = set(k for k in data if not k.startswith("_")) - TOP_LEVEL_KEYS
    if unknown:
        raise ScenarioError(f"unknown top-level section(s): {', '.join(sorted(unknown))}")
    sc = data.get("scenario", {})
    if float(sc.get("duration", 30.0)) <= 0:
        raise ScenarioError("scenario.duration must be positive")
    sim = {**DEFAULT_SIM, **data.get("sim", {})}
    unknown = set(data.get("sim", {})) - set(DEFAULT_SIM)
    if unknown:
        raise ScenarioError(f"unknown sim option(s): {', '.join(sorted(unknown))}")
    pr, cr, lr = sim["physics_rate"], sim["controller_rate"], sim["log_rate"]
    if pr % cr or pr % lr:
        raise ScenarioError(f"physics_rate ({pr}) must be an integer multiple of controller_rate ({cr}) and log_rate ({lr})")
    try:
        VehicleParams.from_dict(data.get("vehicle"))
        BatteryParams.from_dict(data.get("battery"))
        EnvironmentParams.from_dict(data.get("environment"))
        SensorParams.from_dict(data.get("sensors"))
        for f in data.get("faults", []):
            build_fault(f)
        for a in data.get("assert", []):
            build_assertion(a)
    except (ValueError, TypeError) as exc:
        raise ScenarioError(str(exc)) from exc
    for c in data.get("commands", []):
        if "t" not in c or "cmd" not in c:
            raise ScenarioError(f"command needs 't' and 'cmd': {c}")
        if c["cmd"] not in KNOWN_COMMANDS:
            raise ScenarioError(f"unknown command '{c['cmd']}' (known: {', '.join(sorted(KNOWN_COMMANDS))})")
    mc = data.get("montecarlo", {})
    for path, spec in mc.get("randomize", {}).items():
        _check_rand_spec(path, spec)


def _check_rand_spec(path, spec):
    if isinstance(spec, list):
        for s in spec:
            _check_rand_spec(path, s)
        return
    if isinstance(spec, (int, float)):
        return
    if not isinstance(spec, dict) or len(spec) != 1 or \
            next(iter(spec)) not in ("uniform", "normal", "choice", "scale"):
        raise ScenarioError(f"randomize '{path}': expected {{uniform=[a,b]}}, {{normal=[mu,sigma]}}, "
                            f"{{choice=[...]}} or {{scale=[a,b]}}, got {spec!r}")


def _draw(rng, spec, base):
    if isinstance(spec, (int, float)):
        return spec
    kind, args = next(iter(spec.items()))
    if kind == "uniform":
        return rng.uniform(args[0], args[1])
    if kind == "normal":
        return rng.gauss(args[0], args[1])
    if kind == "choice":
        return rng.choice(args)
    if kind == "scale":
        return base * rng.uniform(args[0], args[1])
    raise ScenarioError(kind)


_DEFAULTS = {"vehicle": VehicleParams().to_dict(), "battery": BatteryParams().to_dict(),
             "environment": EnvironmentParams().to_dict(), "sensors": SensorParams().to_dict()}


def randomize(data: dict, seed: int) -> tuple[dict, dict]:
    """Return (scenario copy with randomised parameters, {path: drawn value})."""
    data = copy.deepcopy(data)
    specs = data.get("montecarlo", {}).get("randomize", {})
    rng = derive_rng(seed, "montecarlo")
    drawn = {}
    for path in sorted(specs):
        spec = specs[path]
        base = get_path(data, path)
        if base is None:
            section, _, key = path.partition(".")
            if section == "vehicle":      # resolve airframe presets for 'scale' draws
                base = VehicleParams.from_dict(data.get("vehicle")).to_dict().get(key)
            else:
                base = _DEFAULTS.get(section, {}).get(key)
        if isinstance(spec, list):
            base_list = base if isinstance(base, (list, tuple)) else [0.0] * len(spec)
            value = [_draw(rng, s, b) for s, b in zip(spec, base_list)]
        else:
            value = _draw(rng, spec, base if base is not None else 1.0)
        set_path(data, path, value)
        drawn[path] = value
    return data, drawn


def scenario_seed(data: dict) -> int:
    return int(data.get("scenario", {}).get("seed", 1))
