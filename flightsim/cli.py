"""Command-line interface.

Exit codes: 0 = all runs passed, 1 = at least one run failed,
2 = configuration / harness error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from .assertions import ASSERTION_TYPES
from .faults import FAULT_TYPES
from .report import write_html_report
from .runner import execute, find_scenarios, run_suite
from .scenario import KNOWN_COMMANDS, ScenarioError, load_scenario


def _color(s, code):
    return f"\033[{code}m{s}\033[0m" if sys.stdout.isatty() and not os.environ.get("NO_COLOR") else s


def _print_run(r):
    if r.get("harness_error"):
        print(_color("ERROR", "1;33"), r["harness_error"])
        return
    head = _color("PASS", "1;32") if r["passed"] else _color("FAIL", "1;31")
    st = r["stats"]
    print(f"{head}  {r['scenario']}  seed={r['seed']}  fsw={r['fsw']['name']} {r['fsw'].get('version') or ''}")
    print(f"      sim {st['sim_time']:.1f}s in {st['wall_time']:.2f}s ({st['realtime_factor']}x real time), "
          f"FSW step p99 {st['fsw_step_ms_p99']} ms, max tilt {st['max_tilt_deg']:.1f} deg")
    for a in r["assertions"]:
        mark = _color("  ok ", "32") if a["passed"] else _color("  FAIL", "31")
        when = f" (t={a['t_fail']:.2f}s)" if not a["passed"] and a["t_fail"] is not None else ""
        print(f"{mark} {a['name']}: {a['message']}{when}")
    if r.get("error"):
        print(_color(f"  FSW {r['error']['kind']}:", "31"), r["error"]["message"].strip().splitlines()[-1])
    if r.get("report"):
        print(f"      report: {r['report']}")
    if not r["passed"]:
        print(f"      reproduce: {r['reproduce']}")


def cmd_run(args):
    r = execute({"path": args.scenario, "seed": args.seed, "montecarlo": args.montecarlo, "fsw": args.fsw,
                 "out": args.out, "overrides": args.set, "html": not args.no_report, "timeout": args.timeout})
    if args.json:
        print(json.dumps(r, indent=1, default=str))
    else:
        _print_run(r)
    if r.get("harness_error"):
        return 2
    return 0 if r["passed"] else 1


def cmd_test(args):
    try:
        paths = find_scenarios(args.paths)
        if not paths:
            print("no scenarios found", file=sys.stderr)
            return 2
        seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
        summary = run_suite(paths, fsw=args.fsw, out=args.out, jobs=args.jobs, montecarlo=args.montecarlo,
                            runs=args.runs, seeds=seeds, overrides=args.set, junit=args.junit,
                            html=not args.no_report, timeout=args.timeout)
    except ScenarioError as exc:
        print(_color("scenario error:", "31"), exc, file=sys.stderr)
        return 2
    print()
    for name, s in summary["scenarios"].items():
        ok = s["passed"] == s["runs"]
        tag = _color("PASS", "1;32") if ok else _color("FAIL", "1;31")
        fails = ", ".join(f"{k} x{v}" for k, v in sorted(s["failure_counts"].items(), key=lambda kv: -kv[1]))
        print(f"{tag}  {name:<28} {s['passed']}/{s['runs']} ({s['pass_rate'] * 100:.0f}%)  {fails}")
    print(f"\n{summary['passed']}/{summary['total']} runs passed in {summary['wall_time']:.1f}s. "
          f"Summary: {os.path.join(args.out, 'index.html')}")
    if summary["errors"]:
        return 2
    return 0 if summary["passed"] == summary["total"] else 1


def cmd_report(args):
    with open(args.run_json) as f:
        result = json.load(f)
    out = args.output or os.path.splitext(args.run_json)[0] + ".html"
    write_html_report(result, out)
    print(out)
    return 0


def cmd_validate(args):
    bad = 0
    for p in find_scenarios(args.paths):
        try:
            sc = load_scenario(p)
            print(_color("ok   ", "32"), p, f"({sc['scenario'].get('duration', 30)}s, "
                  f"{len(sc.get('faults', []))} faults, {len(sc.get('assert', []))} assertions)")
        except (ScenarioError, OSError, ValueError) as exc:
            bad += 1
            print(_color("error", "31"), p, "-", exc)
    return 2 if bad else 0


def cmd_info(args):
    print("Fault types:")
    for name, cls in sorted(FAULT_TYPES.items()):
        doc = (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else ""
        req = ", ".join(cls.required)
        print(f"  {name:<16} {('requires: ' + req) if req else '':<28} {doc}")
    print("\nAssertion types:")
    for name, cls in sorted(ASSERTION_TYPES.items()):
        doc = (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else ""
        req = ", ".join(cls.required)
        print(f"  {name:<16} {('requires: ' + req) if req else '':<28} {doc}")
    print("\nGround-station commands:", ", ".join(sorted(KNOWN_COMMANDS)))
    from .presets import PRESETS
    from .rotor import ASSETS
    print("\nVehicle presets ([vehicle] preset = ...):", ", ".join(sorted(PRESETS)))
    props = sorted(f[:-5] for f in os.listdir(os.path.join(ASSETS, "props")) if f.endswith(".json"))
    print("Measured propeller tables ([vehicle] propeller = ...):", ", ".join(props))
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="flightsim", description="Deterministic SITL simulator for testing flight software.")
    p.add_argument("--version", action="version", version=f"flightsim {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--fsw", help="flight software: py:<file>:<Class> | cmd:<command> | tcp:<host>:<port> "
                                      "(default: scenario [fsw].spec, $FLIGHTSIM_FSW, or the reference FSW)")
        sp.add_argument("--out", default="runs", help="output directory (default: runs)")
        sp.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a scenario value, e.g. --set environment.wind=[5,0,0] (repeatable)")
        sp.add_argument("--montecarlo", action="store_true", help="apply [montecarlo] randomisation")
        sp.add_argument("--timeout", type=float, help="FSW watchdog per step, wall-clock seconds "
                                                      "(raise it while attached with a debugger)")
        sp.add_argument("--no-report", action="store_true", help="skip HTML report generation")

    r = sub.add_parser("run", help="run one scenario once")
    r.add_argument("scenario")
    r.add_argument("--seed", type=int, help="random seed (default: scenario seed)")
    r.add_argument("--json", action="store_true", help="print the result summary as JSON")
    common(r)
    r.set_defaults(func=cmd_run)

    t = sub.add_parser("test", help="run a suite of scenarios (files or directories); CI entry point")
    t.add_argument("paths", nargs="+")
    t.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1, help="parallel workers")
    t.add_argument("--runs", type=int, help="Monte Carlo runs per scenario (implies --montecarlo)")
    t.add_argument("--seeds", help="comma-separated explicit seeds")
    t.add_argument("--junit", help="JUnit XML path (default: <out>/junit.xml)")
    common(t)
    t.set_defaults(func=cmd_test)

    rep = sub.add_parser("report", help="regenerate an HTML report from run.json")
    rep.add_argument("run_json")
    rep.add_argument("-o", "--output")
    rep.set_defaults(func=cmd_report)

    v = sub.add_parser("validate", help="check scenario files without running them")
    v.add_argument("paths", nargs="+")
    v.set_defaults(func=cmd_validate)

    i = sub.add_parser("info", help="list fault types, assertion types and commands")
    i.set_defaults(func=cmd_info)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if getattr(args, "runs", None):
        args.montecarlo = True
    try:
        return args.func(args)
    except ScenarioError as exc:
        print(f"scenario error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
