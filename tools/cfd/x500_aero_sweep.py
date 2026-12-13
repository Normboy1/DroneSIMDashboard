#!/usr/bin/env python3
"""RANS CFD sweep of the X500 airframe with OpenFOAM -> flightsim body-aero table.

What it computes: steady incompressible RANS (simpleFoam, k-omega SST, wall functions)
around the real X500 airframe geometry (frame, arms, landing gear, motors; rotors are
excluded because flightsim models them separately with measured propeller data).

One snappyHexMesh mesh is built in the body frame with freestream boundaries on every
face of the domain, so the *same* mesh is reused for every relative-wind direction.
For each direction d (unit vector of air velocity relative to the body, body FRD) it
records the aerodynamic force and moment about the CoG and stores

    CF(d) = F / q      [m^2]     (q = 0.5 rho V^2)
    CM(d) = M / q      [m^3]

which flightsim interpolates over the sphere at runtime: F = q * CF(d), M = q * CM(d).

Usage (OpenFOAM v1912+ on PATH, e.g. `apt install openfoam`):
    python tools/cfd/x500_aero_sweep.py --work /tmp/x500cfd --jobs 4
Outputs flightsim/assets/x500/x500_aero.json (+ a log of residuals / coefficient history).
"""

import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import shutil
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.normpath(os.path.join(HERE, "..", "..", "flightsim", "assets", "x500"))
STL = os.path.join(ASSETS, "x500_airframe.stl")
RHO, NU, V = 1.225, 1.5e-5, 10.0
HEADER = """FoamFile
{{
    version 2.0;
    format ascii;
    class {cls};
    object {obj};
}}
"""


def w(path, cls, obj, body):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(HEADER.format(cls=cls, obj=obj) + body)


def foam(cmd, cwd, log):
    env_cmd = f"source /usr/share/openfoam/etc/bashrc >/dev/null 2>&1; {cmd}"
    with open(os.path.join(cwd, log), "w") as f:
        r = subprocess.run(["bash", "-c", env_cmd], cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f"{cmd} failed in {cwd}, see {log}")


def directions():
    """Relative-wind directions (air velocity w.r.t. body, FRD). Mirror symmetry in x and y
    is assumed at runtime, so one quadrant of azimuths is enough."""
    out = [("el+90", (0.0, 0.0, 1.0)), ("el-90", (0.0, 0.0, -1.0))]
    for el in (-60, -30, 0, 30, 60):
        for az in (0, 45, 90):
            e, a = math.radians(el), math.radians(az)
            out.append((f"el{el:+d}_az{az}", (math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))))
    return out


# --------------------------------------------------------------------------- case files

def mesh_case(d, iters):
    L = 2.4
    n = 24                     # 0.2 m background cells
    w(f"{d}/system/blockMeshDict", "dictionary", "blockMeshDict", f"""
convertToMeters 1;
vertices ( (-{L} -{L} -{L}) ({L} -{L} -{L}) ({L} {L} -{L}) (-{L} {L} -{L})
           (-{L} -{L} {L}) ({L} -{L} {L}) ({L} {L} {L}) (-{L} {L} {L}) );
blocks ( hex (0 1 2 3 4 5 6 7) ({n} {n} {n}) simpleGrading (1 1 1) );
boundary ( farfield {{ type patch; faces ( (0 3 2 1) (4 5 6 7) (0 4 7 3) (1 2 6 5) (0 1 5 4) (3 7 6 2) ); }} );
""")
    w(f"{d}/system/snappyHexMeshDict", "dictionary", "snappyHexMeshDict", """
castellatedMesh true; snap true; addLayers false;
geometry
{
    x500_airframe.stl { type triSurfaceMesh; name airframe; }
    near { type searchableBox; min (-0.45 -0.45 -0.30); max (0.45 0.45 0.40); }
    wake { type searchableSphere; centre (0 0 0); radius 1.1; }
}
castellatedMeshControls
{
    maxLocalCells 2000000; maxGlobalCells 6000000; minRefinementCells 10;
    maxLoadUnbalance 0.10; nCellsBetweenLevels 3;
    features ();
    refinementSurfaces { airframe { level (5 6); patchInfo { type wall; } } }
    resolveFeatureAngle 30;
    refinementRegions
    {
        airframe { mode distance; levels ((0.008 6) (0.03 5) (0.08 4)); }
        near { mode inside; levels ((1E15 3)); }
        wake { mode inside; levels ((1E15 2)); }
    }
    locationInMesh (2.01 2.02 2.03);
    allowFreeStandingZoneFaces true;
}
snapControls
{
    nSmoothPatch 3; tolerance 2.0; nSolveIter 50; nRelaxIter 5;
    nFeatureSnapIter 10; implicitFeatureSnap true; explicitFeatureSnap false; multiRegionFeatureSnap false;
}
addLayersControls { relativeSizes true; layers {} expansionRatio 1.0; finalLayerThickness 0.3;
    minThickness 0.1; nGrow 0; featureAngle 60; nRelaxIter 3; nSmoothSurfaceNormals 1; nSmoothNormals 3;
    nSmoothThickness 10; maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3; minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0; nLayerIter 50; }
meshQualityControls { #includeEtc "caseDicts/mesh/generation/meshQualityDict.cfg" }
mergeTolerance 1e-6;
""")
    w(f"{d}/system/meshQualityDict", "dictionary", "meshQualityDict",
      '#includeEtc "caseDicts/mesh/generation/meshQualityDict.cfg"\n')
    common_system(d, iters, (1.0, 0.0, 0.0))


def common_system(d, iters, direction):
    w(f"{d}/system/controlDict", "dictionary", "controlDict", f"""
application simpleFoam; startFrom latestTime; startTime 0; stopAt endTime; endTime {iters};
deltaT 1; writeControl timeStep; writeInterval {max(1, iters // 10)}; purgeWrite 3; writeFormat binary;
writePrecision 8; timeFormat general; timePrecision 6; runTimeModifiable false;
""")
    w(f"{d}/system/fvSchemes", "dictionary", "fvSchemes", """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwindV grad(U);
    div(phi,k) bounded Gauss upwind;
    div(phi,omega) bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.33; }
interpolationSchemes { default linear; }
snGradSchemes { default limited corrected 0.33; }
wallDist { method meshWave; }
""")
    w(f"{d}/system/fvSolution", "dictionary", "fvSolution", """
solvers
{
    p { solver GAMG; tolerance 1e-7; relTol 0.05; smoother GaussSeidel; }
    "(U|k|omega)" { solver smoothSolver; smoother GaussSeidel; tolerance 1e-8; relTol 0.1; nSweeps 1; }
}
SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; }
relaxationFactors { equations { U 0.7; k 0.5; omega 0.5; } fields { p 0.3; } }
""")
    w(f"{d}/constant/transportProperties", "dictionary", "transportProperties",
      f"transportModel Newtonian;\nnu {NU};\n")
    w(f"{d}/constant/turbulenceProperties", "dictionary", "turbulenceProperties",
      "simulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }\n")


def fields(d, direction):
    u = tuple(V * c for c in direction)
    I, Lt = 0.01, 0.05                       # 1% turbulence, 5 cm length scale
    k = 1.5 * (V * I) ** 2
    om = math.sqrt(k) / (0.09 ** 0.25 * Lt)
    uv = f"({u[0]:.8f} {u[1]:.8f} {u[2]:.8f})"
    w(f"{d}/0/U", "volVectorField", "U", f"""
dimensions [0 1 -1 0 0 0 0]; internalField uniform {uv};
boundaryField {{ farfield {{ type freestreamVelocity; freestreamValue uniform {uv}; }}
                 airframe {{ type noSlip; }} }}
""")
    w(f"{d}/0/p", "volScalarField", "p", """
dimensions [0 2 -2 0 0 0 0]; internalField uniform 0;
boundaryField { farfield { type freestreamPressure; freestreamValue uniform 0; } airframe { type zeroGradient; } }
""")
    for name, val, wall in (("k", k, "kqRWallFunction"), ("omega", om, "omegaWallFunction")):
        dims = "[0 2 -2 0 0 0 0]" if name == "k" else "[0 0 -1 0 0 0 0]"
        w(f"{d}/0/{name}", "volScalarField", name, f"""
dimensions {dims}; internalField uniform {val:.8g};
boundaryField {{ farfield {{ type inletOutlet; inletValue uniform {val:.8g}; value uniform {val:.8g}; }}
                 airframe {{ type {wall}; value uniform {val:.8g}; }} }}
""")
    w(f"{d}/0/nut", "volScalarField", "nut", """
dimensions [0 2 -1 0 0 0 0]; internalField uniform 0;
boundaryField { farfield { type calculated; value uniform 0; } airframe { type nutkWallFunction; value uniform 0; } }
""")


# --------------------------------------------------------------------------- run

def build_mesh(work, iters):
    d = os.path.join(work, "mesh")
    if os.path.exists(os.path.join(d, "constant", "polyMesh", "owner")):
        return d
    shutil.rmtree(d, ignore_errors=True)
    mesh_case(d, iters)
    os.makedirs(f"{d}/constant/triSurface", exist_ok=True)
    shutil.copy(STL, f"{d}/constant/triSurface/x500_airframe.stl")
    t = time.time()
    foam("blockMesh", d, "log.blockMesh")
    foam("snappyHexMesh -overwrite", d, "log.snappyHexMesh")
    foam("checkMesh", d, "log.checkMesh")
    print(f"mesh built in {time.time() - t:.0f}s")
    with open(f"{d}/log.checkMesh") as f:
        txt = f.read()
    m = re.search(r"cells:\s+(\d+)", txt)
    print("cells:", m.group(1) if m else "?", "| mesh OK" if "Mesh OK" in txt else "| checkMesh reported issues")
    return d


def run_case(mesh_dir, work, name, direction, iters):
    d = os.path.join(work, name)
    shutil.rmtree(d, ignore_errors=True)
    common_system(d, iters, direction)
    shutil.copytree(f"{mesh_dir}/constant/polyMesh", f"{d}/constant/polyMesh")
    fields(d, direction)
    t = time.time()
    foam("simpleFoam", d, "log.simpleFoam")
    return name, direction, read_forces(d, iters), time.time() - t


def patch_forces(vtk):
    """Integrate the pressure force/moment on the airframe patch from a legacy ASCII VTK export.

    The OpenFOAM v1912 Debian/Ubuntu build aborts when loading *any* function object
    ("error in IOstream sha1"), so the `forces` function object cannot be used; instead the
    patch pressure is exported with foamToVTK and integrated here. OpenFOAM boundary-face
    normals point out of the fluid (into the body), so the force on the body is
    F = rho * sum(p_kin * S_f). Viscous skin friction is not included (see module docstring).
    """
    with open(vtk) as fh:
        tok = fh.read().split()
    i = tok.index("POINTS")
    npts = int(tok[i + 1])
    pts = [tuple(map(float, tok[i + 3 + 3 * k:i + 6 + 3 * k])) for k in range(npts)]
    i = tok.index("POLYGONS")
    nf, j = int(tok[i + 1]), i + 3
    faces = []
    for _ in range(nf):
        n = int(tok[j])
        faces.append([int(x) for x in tok[j + 1:j + 1 + n]])
        j += n + 1
    i = tok.index("CELL_DATA")
    k = tok.index("p", i)
    pv = [float(x) for x in tok[k + 4:k + 4 + nf]]
    F, M = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    for f, p in zip(faces, pv):
        S = [0.0, 0.0, 0.0]                      # Newell area vector
        c = [0.0, 0.0, 0.0]
        for a, b in zip(f, f[1:] + f[:1]):
            pa, pb = pts[a], pts[b]
            S[0] += (pa[1] - pb[1]) * (pa[2] + pb[2])
            S[1] += (pa[2] - pb[2]) * (pa[0] + pb[0])
            S[2] += (pa[0] - pb[0]) * (pa[1] + pb[1])
            for q in range(3):
                c[q] += pa[q] / len(f)
        dF = [RHO * p * 0.5 * x for x in S]
        for q in range(3):
            F[q] += dF[q]
        M[0] += c[1] * dF[2] - c[2] * dF[1]
        M[1] += c[2] * dF[0] - c[0] * dF[2]
        M[2] += c[0] * dF[1] - c[1] * dF[0]
    return F, M


def read_forces(d, iters):
    """Pressure force/moment at the last written iterations (mean + spread = convergence measure)."""
    times = sorted((t for t in os.listdir(d) if re.fullmatch(r"\d+", t) and t != "0"), key=int)[-3:]
    foam(f"foamToVTK -time '{','.join(times)}' -fields '(p)' -patches '(airframe)' -legacy -ascii "
         "-no-internal -no-point-data", d, "log.foamToVTK")
    rows = []
    for t in times:
        vtk = os.path.join(d, "VTK", "airframe", f"airframe_{t}.vtk")
        rows.append(patch_forces(vtk))
    q = 0.5 * RHO * V * V
    mean = lambda idx, c: sum(r[idx][c] for r in rows) / len(rows)
    spread = lambda idx, c: max(r[idx][c] for r in rows) - min(r[idx][c] for r in rows)
    return {"CF": [mean(0, c) / q for c in range(3)], "CM": [mean(1, c) / q for c in range(3)],
            "CF_scatter": [spread(0, c) / q for c in range(3)], "iterations": int(times[-1]),
            "averaged_iterations": [int(t) for t in times]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/x500cfd")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--iters", type=int, default=600)
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    mesh_dir = build_mesh(args.work, args.iters)
    cases = directions()
    results = []
    with cf.ThreadPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(run_case, mesh_dir, args.work, n, dvec, args.iters) for n, dvec in cases]
        for fut in cf.as_completed(futs):
            name, dvec, res, dt = fut.result()
            cd = sum(a * b for a, b in zip(res["CF"], dvec))      # drag acts along the relative air velocity
            print(f"{name:14s} d={tuple(round(x, 3) for x in dvec)}  CdA={cd:.4f} m^2  "
                  f"CF={[round(x, 4) for x in res['CF']]}  ({dt:.0f}s, {res['iterations']} it)", flush=True)
            results.append({"name": name, "direction": list(dvec), **res})
    with open(f"{mesh_dir}/log.checkMesh") as f:
        cells = re.search(r"cells:\s+(\d+)", f.read()).group(1)
    out = {
        "description": "X500 airframe (no rotors) aerodynamic force/moment coefficients from OpenFOAM RANS",
        "geometry": "flightsim/assets/x500/x500_airframe.stl (from PX4-gazebo-models x500_base)",
        "solver": "OpenFOAM v1912 simpleFoam, k-omega SST, wall functions, snappyHexMesh",
        "mesh_cells": int(cells), "speed": V, "rho": RHO, "nu": NU,
        "reference_point": "CoG (body origin)", "frame": "body FRD; direction = air velocity relative to body",
        "units": {"CF": "m^2 (force / dynamic pressure)", "CM": "m^3 (moment / dynamic pressure)"},
        "symmetry": "mirror in body x and y assumed for directions outside the computed quadrant",
        "samples": sorted(results, key=lambda r: r["name"]),
    }
    with open(os.path.join(ASSETS, "x500_aero.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.join(ASSETS, "x500_aero.json"))


if __name__ == "__main__":
    main()
