"""Small, dependency-free vector / quaternion helpers.

Conventions used throughout flightsim:

* World frame: local NED (x = North, y = East, z = Down), origin at home.
* Body frame:  FRD (x = Forward, y = Right, z = Down).
* Quaternions: Hamilton convention, tuple ``(w, x, y, z)``, rotating
  body-frame vectors into the world frame.
* Euler angles: aerospace ZYX (yaw, pitch, roll), radians.
"""

from __future__ import annotations

import hashlib
import math
import random

EARTH_RADIUS_M = 6378137.0
GRAVITY = 9.80665


# --------------------------------------------------------------------------- vectors

def v_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def v_norm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_normalize(a):
    n = v_norm(a)
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def wrap_pi(a):
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# --------------------------------------------------------------------------- quaternions

def q_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def q_conj(q):
    return (q[0], -q[1], -q[2], -q[3])


def q_normalize(q):
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def q_rotate(q, v):
    """Rotate vector ``v`` (body) into the world frame."""
    w, x, y, z = q
    # t = 2 * cross(q.xyz, v)
    tx = 2.0 * (y * v[2] - z * v[1])
    ty = 2.0 * (z * v[0] - x * v[2])
    tz = 2.0 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + (y * tz - z * ty),
            v[1] + w * ty + (z * tx - x * tz),
            v[2] + w * tz + (x * ty - y * tx))


def q_rotate_inv(q, v):
    """Rotate vector ``v`` (world) into the body frame."""
    return q_rotate(q_conj(q), v)


def q_from_euler(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy)


def q_to_euler(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(clamp(2 * (w * y - z * x), -1.0, 1.0))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def q_from_axis_angle(axis, angle):
    ax = v_normalize(axis)
    s = math.sin(angle / 2)
    return (math.cos(angle / 2), ax[0] * s, ax[1] * s, ax[2] * s)


def q_tilt(q):
    """Angle between body z axis and world z axis (radians)."""
    w, x, y, z = q
    r33 = 1.0 - 2.0 * (x * x + y * y)
    return math.acos(clamp(r33, -1.0, 1.0))


# --------------------------------------------------------------------------- geodesy

def ned_to_geodetic(n, e, d, lat0, lon0, alt0):
    """Flat-earth conversion; accurate to cm over the few-km scale of a test."""
    lat = lat0 + math.degrees(n / EARTH_RADIUS_M)
    lon = lon0 + math.degrees(e / (EARTH_RADIUS_M * math.cos(math.radians(lat0))))
    return lat, lon, alt0 - d


def geodetic_to_ned(lat, lon, alt, lat0, lon0, alt0):
    n = math.radians(lat - lat0) * EARTH_RADIUS_M
    e = math.radians(lon - lon0) * EARTH_RADIUS_M * math.cos(math.radians(lat0))
    return n, e, alt0 - alt


def isa_pressure(alt_m):
    """International Standard Atmosphere pressure (Pa) at geometric altitude."""
    return 101325.0 * (1.0 - 2.25577e-5 * alt_m) ** 5.25588


def isa_altitude(pressure_pa):
    return (1.0 - (pressure_pa / 101325.0) ** (1.0 / 5.25588)) / 2.25577e-5


# --------------------------------------------------------------------------- randomness

def derive_rng(seed: int, stream: str) -> random.Random:
    """Independent, reproducible random stream per subsystem.

    Python's ``hash()`` of strings is salted per process, so we derive stream
    seeds with SHA-256 instead. Adding a new noise source therefore never
    perturbs the noise of existing ones, and results are identical across
    machines and Python processes.
    """
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "little"))
