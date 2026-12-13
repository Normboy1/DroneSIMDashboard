#!/usr/bin/env python3
"""Build flightsim's X500 assets from PX4's open-source Gazebo model.

Source: https://github.com/PX4/PX4-gazebo-models  (models/x500_base, BSD-3-Clause)

Outputs (committed to the repo, so users never need this script or its deps):

* ``flightsim/assets/x500/x500_airframe.stl`` - frame + motors in the body FRD frame, metres,
  decimated, used as CFD geometry (rotors excluded: they are modelled by the rotor model).
* ``flightsim/assets/x500/x500_visual.json`` - quantised, indexed meshes for the 3D report view
  (airframe + one CW and one CCW propeller in hub-local coordinates, plus hub positions).

Usage (needs: pip install trimesh pycollada fast_simplification numpy scipy lxml)::

    git clone --depth 1 https://github.com/PX4/PX4-gazebo-models /tmp/px4-models
    python tools/assets/build_x500_assets.py /tmp/px4-models/models/x500_base
"""

import base64
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "flightsim", "assets", "x500")


def pose_matrix(text):
    """SDF pose 'x y z roll pitch yaw' -> 4x4 (extrinsic XYZ == R = Rz Ry Rx)."""
    x, y, z, r, p, yw = (float(v) for v in (text or "0 0 0 0 0 0").split())
    T = trimesh.transformations.euler_matrix(r, p, yw, "sxyz")
    T[:3, 3] = [x, y, z]
    return T


FLU_TO_FRD = np.diag([1.0, -1.0, -1.0, 1.0])


def load(model_dir, uri, scale):
    path = os.path.join(model_dir, uri.split("/", 3)[-1])
    m = trimesh.load(path, force="mesh")
    if scale is not None:
        m.apply_scale([float(s) for s in scale.split()])
    return m


def decimate(mesh, faces, aggression=3):
    """Quadric decimation. Vertices must be merged first: the COLLADA meshes are triangle
    soups, and decimating them unmerged tears thin parts (arms, plates) apart."""
    mesh.merge_vertices()
    if len(mesh.faces) <= faces:
        return mesh
    out = mesh.simplify_quadric_decimation(face_count=faces, aggression=aggression)
    print(f"  decimate {len(mesh.faces)} -> {len(out.faces)} faces, area kept "
          f"{100 * out.area / mesh.area:.0f}%")
    return out if len(out.faces) < len(mesh.faces) else mesh


def pack(mesh, color):
    """Indexed mesh, positions quantised to int16 over the mesh bounds."""
    mesh.merge_vertices()
    v = np.asarray(mesh.vertices, dtype=np.float64)
    lo, hi = v.min(0), v.max(0)
    span = np.maximum(hi - lo, 1e-9)
    q = np.round((v - lo) / span * 65535 - 32768).astype(np.int16)
    idx = np.asarray(mesh.faces, dtype=np.uint32 if len(v) > 65535 else np.uint16)
    return {"color": color, "lo": lo.round(6).tolist(), "span": span.round(6).tolist(),
            "positions": base64.b64encode(q.tobytes()).decode(),
            "indices": base64.b64encode(idx.tobytes()).decode(),
            "index_type": "uint32" if idx.dtype == np.uint32 else "uint16",
            "triangles": int(len(idx))}


def main(model_dir):
    root = ET.parse(os.path.join(model_dir, "model.sdf")).getroot()
    airframe, motors_top, hubs, props = [], [], {}, {}
    for link in root.iter("link"):
        name = link.get("name")
        Tl = pose_matrix(link.findtext("pose"))
        for vis in link.findall("visual"):
            uri = vis.findtext(".//uri")
            if uri is None:
                continue                       # decal planes
            m = load(model_dir, uri, vis.findtext(".//scale"))
            Tv = pose_matrix(vis.findtext("pose"))
            if name == "base_link":
                m.apply_transform(FLU_TO_FRD @ Tl @ Tv)
                airframe.append(m)
            elif "prop" in uri:
                i = int(name.split("_")[1])
                hubs[i] = (FLU_TO_FRD @ Tl)[:3, 3].tolist()
                m.apply_transform(FLU_TO_FRD @ Tv)          # hub-local, FRD axes
                props["ccw" if "ccw" in uri else "cw"] = m
            else:                                            # motor bells (static visual)
                m.apply_transform(FLU_TO_FRD @ Tl @ Tv)
                motors_top.append(m)

    body = trimesh.util.concatenate(airframe + motors_top)
    os.makedirs(OUT, exist_ok=True)

    cfd = decimate(body.copy(), 30000)
    cfd.export(os.path.join(OUT, "x500_airframe.stl"))

    vis_body = cfd
    visual = {
        "source": "PX4/PX4-gazebo-models models/x500_base (BSD-3-Clause), NXP HoverGames frame",
        "frame": "body FRD, metres; landing-gear bottom at z = %.3f" % float(body.bounds[1][2]),
        "gear_height": round(float(body.bounds[1][2]), 4),
        "hubs": [hubs[i] for i in range(4)],
        "spin": ["ccw", "ccw", "cw", "cw"],
        "meshes": {
            "airframe": pack(vis_body, [0.20, 0.21, 0.23]),
            "prop_ccw": pack(decimate(props["ccw"], 2000), [0.06, 0.06, 0.07]),
            "prop_cw": pack(decimate(props["cw"], 2000), [0.06, 0.06, 0.07]),
        },
    }
    with open(os.path.join(OUT, "x500_visual.json"), "w") as f:
        json.dump(visual, f, separators=(",", ":"))
    print("airframe bounds (FRD):", np.round(body.bounds, 3).tolist())
    print("CFD faces:", len(cfd.faces), " visual faces:", len(vis_body.faces))
    print("hubs:", visual["hubs"])
    for k, m in visual["meshes"].items():
        print(k, m["triangles"], "tris")
    print("visual json KB:", os.path.getsize(os.path.join(OUT, "x500_visual.json")) // 1024)


if __name__ == "__main__":
    main(sys.argv[1])
