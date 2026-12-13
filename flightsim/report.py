"""Run reports: self-contained HTML dashboard, JUnit XML and batch index."""

from __future__ import annotations

import html
import json
import os
from importlib import resources
from xml.etree import ElementTree as ET

PLACEHOLDER = "/*__RUN_DATA__*/null"
MODEL_PLACEHOLDER = "/*__MODEL_DATA__*/null"
_MODEL_CACHE: list = []


def visual_model() -> str | None:
    """Compact JSON of the X500 visual mesh for the 3D replay (None if the asset is missing)."""
    if not _MODEL_CACHE:
        res = resources.files("flightsim").joinpath("assets/x500/x500_visual.json")
        try:
            _MODEL_CACHE.append(json.dumps(json.loads(res.read_text(encoding="utf-8")), separators=(",", ":")))
        except (FileNotFoundError, OSError):
            _MODEL_CACHE.append(None)
    return _MODEL_CACHE[0]


def dashboard_template() -> str:
    return resources.files("flightsim").joinpath("dashboard/dashboard.html").read_text(encoding="utf-8")


def write_html_report(result: dict, path: str, include_model: bool = True):
    data = json.dumps(result, separators=(",", ":"), allow_nan=False)
    # keep the JSON from terminating the <script> element
    data = data.replace("</", "<\\/").replace("<!--", "<\\!--")
    page = dashboard_template().replace(PLACEHOLDER, data, 1)
    model = visual_model() if include_model else None
    if model:
        page = page.replace(MODEL_PLACEHOLDER, model.replace("</", "<\\/"), 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


def write_junit(results: list[dict], path: str, suite_name="flightsim"):
    """One <testcase> per run; failures carry each failed assertion and FSW errors."""
    suites = ET.Element("testsuites")
    by_scenario: dict[str, list] = {}
    for r in results:
        by_scenario.setdefault(r["scenario"], []).append(r)
    for scen, runs in by_scenario.items():
        ts = ET.SubElement(suites, "testsuite", name=f"{suite_name}.{scen}", tests=str(len(runs)),
                           failures=str(sum(1 for r in runs if not r["passed"] and not r.get("harness_error"))),
                           errors=str(sum(1 for r in runs if r.get("harness_error"))),
                           time=f"{sum(r.get('stats', {}).get('wall_time', 0) or 0 for r in runs):.3f}")
        for r in runs:
            tc = ET.SubElement(ts, "testcase", classname=f"{suite_name}.{scen}", name=f"seed_{r['seed']}",
                               time=f"{r.get('stats', {}).get('wall_time', 0) or 0:.3f}")
            if r.get("harness_error"):
                e = ET.SubElement(tc, "error", message=r["harness_error"][:500])
                e.text = r["harness_error"]
                continue
            failed = [a for a in r["assertions"] if not a["passed"]]
            if failed or not r["passed"]:
                msg = "; ".join(f"{a['name']}: {a['message']}" for a in failed) or "failed"
                f = ET.SubElement(tc, "failure", message=msg[:500], type="AssertionFailure")
                lines = [f"[t={a['t_fail']:.3f}s] {a['name']}: {a['message']}" if a["t_fail"] is not None
                         else f"{a['name']}: {a['message']}" for a in failed]
                if r.get("error"):
                    lines.append(f"FSW {r['error']['kind']}: {r['error']['message']}")
                if r.get("report"):
                    lines.append(f"report: {r['report']}")
                lines.append(f"reproduce: {r.get('reproduce', '')}")
                f.text = "\n".join(lines)
            out = ET.SubElement(tc, "system-out")
            out.text = "\n".join(f"[{e['t']:.3f}] {e['kind']}: {e['name']} {e['detail']}".rstrip()
                                 for e in r.get("events", [])[:400])
    ET.indent(suites)
    ET.ElementTree(suites).write(path, encoding="utf-8", xml_declaration=True)


def write_index(summary: dict, path: str):
    """Batch / Monte Carlo summary page linking every run report."""
    esc = html.escape
    rows = []
    for r in summary["runs"]:
        status = "✓ pass" if r["passed"] else ("⚠ error" if r.get("harness_error") else "✕ fail")
        cls = "ok" if r["passed"] else "bad"
        failed = "; ".join(f"{a['name']}" + (f" @ {a['t_fail']:.2f}s" if a.get("t_fail") is not None else "")
                           for a in r.get("assertions", []) if not a["passed"])
        if r.get("harness_error"):
            failed = r["harness_error"].splitlines()[0]
        link = ""
        if r.get("report"):
            rel = os.path.relpath(r["report"], os.path.dirname(path))
            link = f'<a href="{esc(rel)}">report</a>'
        rows.append(f"<tr><td>{esc(r['scenario'])}</td><td>{r['seed']}</td><td class='{cls}'>{status}</td>"
                    f"<td>{esc(failed)}</td><td>{link}</td><td><code>{esc(r.get('reproduce', ''))}</code></td></tr>")
    sc_rows = []
    for name, s in summary["scenarios"].items():
        top = ", ".join(f"{esc(k)} ×{v}" for k, v in sorted(s["failure_counts"].items(), key=lambda kv: -kv[1]))
        sc_rows.append(f"<tr><td>{esc(name)}</td><td>{s['passed']}/{s['runs']}</td>"
                       f"<td>{s['pass_rate'] * 100:.1f}%</td><td>{top}</td></tr>")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>flightsim batch summary</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{margin:0;font:13px/1.5 system-ui,sans-serif;background:#f9f9f9;color:#191919}}
@media (prefers-color-scheme: dark){{body{{background:#0b0b0b;color:#efefef}} .card{{background:#191919!important}}
td,th{{border-color:#303030!important}} .ok{{color:#53c556!important}} .sub{{color:#9c9c9c!important}} code{{color:#9c9c9c}}}}
main{{max-width:1300px;margin:auto;padding:20px}} h1{{font-size:18px}} .card{{background:#fff;border-radius:10px;padding:14px;margin-bottom:16px;border:1px solid rgba(11,11,11,.1)}}
table{{width:100%;border-collapse:collapse}} td,th{{text-align:left;padding:5px;border-top:1px solid #e7e7e7;vertical-align:top}}
th{{font-weight:500;color:#666;font-size:11px}} .ok{{color:#006c10;font-weight:600}} .bad{{color:#dc3c3d;font-weight:600}}
.sub{{color:#666}} code{{font-size:11.5px}}
</style></head><body><main>
<h1>flightsim · {summary['passed']}/{summary['total']} runs passed
<span class="{'ok' if summary['passed'] == summary['total'] else 'bad'}">({'✓ all pass' if summary['passed'] == summary['total'] else '✕ failures'})</span></h1>
<p class="sub">FSW: <code>{esc(summary['fsw'])}</code> · wall time {summary['wall_time']:.1f} s</p>
<div class="card"><table><tr><th>Scenario</th><th>Passed</th><th>Pass rate</th><th>Failing checks</th></tr>{''.join(sc_rows)}</table></div>
<div class="card"><table><tr><th>Scenario</th><th>Seed</th><th>Result</th><th>Failed checks</th><th></th><th>Reproduce</th></tr>{''.join(rows)}</table></div>
</main></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
