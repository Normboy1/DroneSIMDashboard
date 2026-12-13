"""Run orchestration: single runs, scenario suites and Monte Carlo campaigns."""

from __future__ import annotations

import glob
import json
import os
import shlex
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

from .fsw import make_fsw
from .report import write_html_report, write_index, write_junit
from .scenario import DEFAULT_SIM, ScenarioError, apply_overrides, load_scenario, randomize, scenario_seed
from .simulator import Simulation
from .vehicle import VehicleParams

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE_FSW = os.path.join(REPO_ROOT, "examples", "reference_fsw", "fsw.py")


def default_fsw_spec() -> str | None:
    if os.environ.get("FLIGHTSIM_FSW"):
        return os.environ["FLIGHTSIM_FSW"]
    if os.path.exists(REFERENCE_FSW):
        return f"py:{os.path.relpath(REFERENCE_FSW)}:ReferenceFSW"
    return None


def resolve_fsw(cli_spec: str | None, scenario: dict) -> str:
    spec = cli_spec or scenario.get("fsw", {}).get("spec") or default_fsw_spec()
    if not spec:
        raise ScenarioError("no flight software given: pass --fsw, set [fsw].spec or FLIGHTSIM_FSW")
    return spec


def find_scenarios(paths) -> list[str]:
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "**", "*.toml"), recursive=True))
            out += sorted(glob.glob(os.path.join(p, "**", "*.json"), recursive=True))
        else:
            out.append(p)
    return out


def reproduce_cmd(path, seed, fsw, montecarlo, overrides):
    parts = ["flightsim", "run", os.path.relpath(path), "--seed", str(seed), "--fsw", fsw]
    if montecarlo:
        parts.append("--montecarlo")
    for o in overrides or []:
        parts += ["--set", o]
    return " ".join(shlex.quote(p) for p in parts)


def execute(job: dict) -> dict:
    """Run one simulation and write its artefacts. Safe to call in a worker process."""
    path, seed = job["path"], job.get("seed")
    try:
        sc = apply_overrides(load_scenario(path), job.get("overrides"))
        seed = scenario_seed(sc) if seed is None else seed
        nominal = VehicleParams.from_dict(sc.get("vehicle")).to_dict()
        drawn = {}
        if job.get("montecarlo"):
            sc, drawn = randomize(sc, seed)
            sc["_nominal_vehicle"] = nominal
        spec = resolve_fsw(job.get("fsw"), sc)
        timeout = job.get("timeout") or float({**DEFAULT_SIM, **sc.get("sim", {})}["fsw_timeout"])
        fsw = make_fsw(spec, timeout=timeout)
        result = Simulation(sc, fsw, seed=seed, randomized=drawn).run()
    except Exception as exc:  # noqa: BLE001 - harness/config errors become ERROR results
        name = os.path.splitext(os.path.basename(path))[0]
        return {"scenario": name, "seed": seed, "passed": False, "assertions": [], "events": [], "stats": {},
                "harness_error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                "reproduce": reproduce_cmd(path, seed if seed is not None else 1, job.get("fsw") or "?",
                                           job.get("montecarlo"), job.get("overrides"))}
    result["reproduce"] = reproduce_cmd(path, seed, spec, job.get("montecarlo"), job.get("overrides"))
    out = job.get("out")
    if out:
        d = os.path.join(out, result["scenario"], f"seed_{seed}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "run.json"), "w") as f:
            json.dump(result, f, separators=(",", ":"))
        _write_csv(result, os.path.join(d, "telemetry.csv"))
        with open(os.path.join(d, "fsw_output.log"), "w") as f:
            for t, line in result["fsw_output"]:
                f.write(f"[{t:10.4f}] {line}\n")
        with open(os.path.join(d, "events.log"), "w") as f:
            for e in result["events"]:
                f.write(f"[{e['t']:10.4f}] {e['kind']:<14} {e['name']} {e['detail']}\n")
        if job.get("html", True):
            write_html_report(result, os.path.join(d, "report.html"))
            result["report"] = os.path.abspath(os.path.join(d, "report.html"))
        result["run_dir"] = os.path.abspath(d)
    light = {k: v for k, v in result.items() if k not in ("telemetry", "fsw_output", "config")}
    return light


def _write_csv(result, path):
    ch = result["telemetry"]["channels"]
    names = list(ch)
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(names)
        for i in range(result["telemetry"]["n"]):
            w.writerow(["" if ch[n][i] is None else ch[n][i] for n in names])


def plan(paths, montecarlo=False, runs=None, seeds=None):
    """Expand scenario files into (path, seed, montecarlo) jobs."""
    jobs = []
    for p in find_scenarios(paths):
        sc = load_scenario(p)
        mc = sc.get("montecarlo", {})
        if seeds:
            for s in seeds:
                jobs.append((p, s, montecarlo))
        elif montecarlo and (runs or mc.get("runs")):
            n = int(runs or mc.get("runs"))
            start = int(mc.get("seed_start", scenario_seed(sc)))
            jobs += [(p, start + i, True) for i in range(n)]
        else:
            jobs.append((p, scenario_seed(sc), False))
    return jobs


def run_suite(paths, fsw=None, out="runs", jobs=1, montecarlo=False, runs=None, seeds=None, overrides=None,
              junit=None, html=True, timeout=None, progress=print) -> dict:
    t0 = time.perf_counter()
    planned = plan(paths, montecarlo, runs, seeds)
    os.makedirs(out, exist_ok=True)
    job_dicts = [{"path": p, "seed": s, "montecarlo": mc, "fsw": fsw, "out": out, "overrides": overrides,
                  "html": html, "timeout": timeout} for p, s, mc in planned]
    results = []
    if jobs <= 1 or len(job_dicts) == 1:
        for j in job_dicts:
            r = execute(j)
            results.append(r)
            progress(_line(r, len(results), len(job_dicts)))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = [ex.submit(execute, j) for j in job_dicts]
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                progress(_line(r, len(results), len(job_dicts)))
    results.sort(key=lambda r: (r["scenario"], r["seed"] if r["seed"] is not None else -1))
    scen = {}
    for r in results:
        s = scen.setdefault(r["scenario"], {"runs": 0, "passed": 0, "failure_counts": {}})
        s["runs"] += 1
        s["passed"] += int(r["passed"])
        for a in r.get("assertions", []):
            if not a["passed"]:
                s["failure_counts"][a["name"]] = s["failure_counts"].get(a["name"], 0) + 1
        if r.get("harness_error"):
            s["failure_counts"]["harness_error"] = s["failure_counts"].get("harness_error", 0) + 1
    for s in scen.values():
        s["pass_rate"] = s["passed"] / s["runs"] if s["runs"] else 0.0
    summary = {"schema": "flightsim.summary/1", "fsw": fsw or default_fsw_spec() or "(per scenario)",
               "total": len(results), "passed": sum(int(r["passed"]) for r in results),
               "errors": sum(1 for r in results if r.get("harness_error")),
               "wall_time": time.perf_counter() - t0, "scenarios": scen, "runs": results}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    write_index(summary, os.path.join(out, "index.html"))
    write_junit(results, junit or os.path.join(out, "junit.xml"))
    return summary


def _line(r, i, n):
    status = "PASS" if r["passed"] else ("ERROR" if r.get("harness_error") else "FAIL")
    extra = ""
    if r.get("harness_error"):
        extra = " - " + r["harness_error"].splitlines()[0]
    elif not r["passed"]:
        fails = [a for a in r["assertions"] if not a["passed"]]
        extra = " - " + "; ".join(f"{a['name']}: {a['message']}" for a in fails[:3])
    return f"[{i}/{n}] {status:5} {r['scenario']} seed={r['seed']}{extra}"
