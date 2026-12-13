"""State estimation: Mahony attitude filter + per-axis Kalman filters.

* Attitude: gyro integration with accelerometer tilt correction and
  magnetometer heading correction (yaw only), with online gyro bias
  estimation.
* Translation: three independent [position, velocity] Kalman filters driven
  by accelerometer, corrected by GNSS position/velocity (latency-compensated
  via a state history buffer) and barometric altitude.
"""

import math
from collections import deque

from ref_math import (G, clamp, cross, geo_to_ned, norm, q_from_euler, q_to_euler, qmul, qnorm,
                      qrot, qrot_inv, wrap_pi)


class AttitudeFilter:
    def __init__(self, kp_ground=2.0, kp_air=0.6, ki=0.05, kp_mag=0.5, ki_mag=0.02, declination_deg=0.0):
        self.q = None
        self.bias = [0.0, 0.0, 0.0]
        self.kp_ground, self.kp_air, self.ki = kp_ground, kp_air, ki
        self.kp_mag, self.ki_mag = kp_mag, ki_mag
        self.declination = math.radians(declination_deg)
        self.mag = None
        self.rate = (0.0, 0.0, 0.0)

    @property
    def initialized(self):
        return self.q is not None

    def _init(self, accel, mag):
        ax, ay, az = accel
        roll = math.atan2(-ay, -az)
        pitch = math.atan2(ax, math.sqrt(ay * ay + az * az))
        lvl = qrot(q_from_euler(roll, pitch, 0.0), mag)
        yaw = math.atan2(-lvl[1], lvl[0]) + self.declination
        self.q = q_from_euler(roll, pitch, yaw)

    def update(self, gyro, accel, dt, airborne, acc_ref=(0.0, 0.0, 0.0)):
        """acc_ref: known world-frame kinematic acceleration (from GNSS), used to
        remove manoeuvre acceleration from the accelerometer's gravity reference."""
        if self.q is None:
            if self.mag is None:
                return
            self._init(accel, self.mag)
        q = self.q
        w = [gyro[i] - self.bias[i] for i in range(3)]
        err = [0.0, 0.0, 0.0]
        down_est = qrot_inv(q, (0.0, 0.0, 1.0))
        # expected specific force in world = kinematic accel - gravity
        f_exp = (acc_ref[0], acc_ref[1], acc_ref[2] - G)
        ref_body = qrot_inv(q, (-f_exp[0], -f_exp[1], -f_exp[2]))
        rn = norm(ref_body)
        an = norm(accel)
        if 0.6 * rn < an < 1.4 * rn:
            down_meas = (-accel[0] / an, -accel[1] / an, -accel[2] / an)
            e = cross(down_meas, (ref_body[0] / rn, ref_body[1] / rn, ref_body[2] / rn))
            kp = self.kp_air if airborne else self.kp_ground
            for i in range(3):
                err[i] += kp * e[i]
            for i in range(3):
                self.bias[i] -= self.ki * e[i] * dt
        if self.mag is not None:
            # Heading-only correction: tilt-compensated magnetic heading vs estimate,
            # applied about the world vertical so the mag never disturbs roll/pitch.
            h = qrot(q, self.mag)
            if math.hypot(h[0], h[1]) > 1e-3:
                k = wrap_pi(math.atan2(-h[1], h[0]) + self.declination)   # = true yaw - est yaw
                k = clamp(k, -0.5, 0.5)
                for i in range(3):
                    err[i] += self.kp_mag * k * down_est[i]
                    self.bias[i] -= self.ki_mag * k * down_est[i] * dt
        wc = (w[0] + err[0], w[1] + err[1], w[2] + err[2])
        dq = qmul(q, (0.0, wc[0], wc[1], wc[2]))
        self.q = qnorm(tuple(q[i] + 0.5 * dq[i] * dt for i in range(4)))
        self.rate = tuple(w)

    def euler(self):
        return q_to_euler(self.q) if self.q else (0.0, 0.0, 0.0)


class AxisKF:
    """Constant-acceleration-input 2-state Kalman filter [p, v]."""

    def __init__(self, accel_sigma, p0=0.0):
        self.p, self.v = p0, 0.0
        self.P = [100.0, 0.0, 0.0, 10.0]   # P00 P01 P10 P11
        self.q = accel_sigma ** 2

    def predict(self, a, dt):
        self.p += self.v * dt + 0.5 * a * dt * dt
        self.v += a * dt
        P00, P01, P10, P11 = self.P
        q = self.q
        self.P = [P00 + dt * (P10 + P01) + dt * dt * P11 + q * dt ** 4 / 4,
                  P01 + dt * P11 + q * dt ** 3 / 2,
                  P10 + dt * P11 + q * dt ** 3 / 2,
                  P11 + q * dt * dt]

    def update_pos(self, innov, r):
        P00, P01, P10, P11 = self.P
        s = P00 + r
        k0, k1 = P00 / s, P10 / s
        self.p += k0 * innov
        self.v += k1 * innov
        self.P = [(1 - k0) * P00, (1 - k0) * P01, P10 - k1 * P00, P11 - k1 * P01]
        return innov * innov / s     # normalised innovation squared

    def update_vel(self, innov, r):
        P00, P01, P10, P11 = self.P
        s = P11 + r
        k0, k1 = P01 / s, P11 / s
        self.p += k0 * innov
        self.v += k1 * innov
        self.P = [P00 - k0 * P10, P01 - k0 * P11, (1 - k1) * P10, (1 - k1) * P11]
        return innov * innov / s


class NavFilter:
    def __init__(self, home):
        self.home = home
        self.kf = [AxisKF(0.6), AxisKF(0.6), AxisKF(0.8)]
        self.history = deque(maxlen=100)     # (t, pos, vel) for latency compensation
        self.baro_ref = None
        self.gps_ok = False
        self.last_gps_t = -1e9      # last accepted position fix
        self.last_rx_t = -1e9       # last valid fix received (accepted or gated)
        self.gps_rejects = 0
        self.accel_world = (0.0, 0.0, 0.0)
        self.gps_acc = [0.0, 0.0, 0.0]      # low-passed GNSS velocity derivative
        self._prev_gps_vel = None

    @property
    def pos(self):
        return (self.kf[0].p, self.kf[1].p, self.kf[2].p)

    @property
    def vel(self):
        return (self.kf[0].v, self.kf[1].v, self.kf[2].v)

    def predict(self, t, q, accel, dt, on_ground):
        f = qrot(q, accel)
        a = (f[0], f[1], f[2] + G)
        if on_ground:
            a = (0.0, 0.0, 0.0)
        self.accel_world = a
        for i in range(3):
            self.kf[i].predict(a[i], dt)
        if on_ground:
            for k in self.kf:
                k.v *= 0.9
        self.history.append((t, self.pos, self.vel))

    def _past(self, t):
        best = None
        for h in reversed(self.history):
            best = h
            if h[0] <= t + 1e-6:
                break
        return best

    def gps(self, t_now, g):
        if g.get("fix", 0) < 3 or g.get("lat") is None:
            return False
        self.last_rx_t = t_now
        n, e, d = geo_to_ned(g["lat"], g["lon"], g["alt"], self.home["lat"], self.home["lon"], self.home["alt"])
        past = self._past(g["t"]) or (t_now, self.pos, self.vel)
        # velocity aiding is used even while position is being gated
        if g.get("vel") is not None:
            if self._prev_gps_vel is not None and g["t"] > self._prev_gps_vel[0]:
                dtg = g["t"] - self._prev_gps_vel[0]
                a = dtg / (0.3 + dtg)
                for i in range(3):
                    raw = (g["vel"][i] - self._prev_gps_vel[1][i]) / dtg
                    self.gps_acc[i] += a * (raw - self.gps_acc[i])
            self._prev_gps_vel = (g["t"], g["vel"])
            for i in range(2):
                self.kf[i].update_vel(g["vel"][i] - past[2][i], 0.05)
            self.kf[2].update_vel(g["vel"][2] - past[2][2], 0.1)
        r_pos = max(0.1, g.get("eph", 0.5)) ** 2
        innov = (n - past[1][0], e - past[1][1])
        s = self.kf[0].P[0] + r_pos
        # innovation gate: reject >5 sigma position jumps for up to 3 s, then re-converge
        if (innov[0] ** 2 + innov[1] ** 2) / s > 25.0 and self.gps_rejects < 30 and self.gps_ok:
            self.gps_rejects += 1
            return "rejected"
        self.gps_rejects = 0
        self.kf[0].update_pos(innov[0], r_pos)
        self.kf[1].update_pos(innov[1], r_pos)
        self.gps_ok = True
        self.last_gps_t = t_now
        return True

    def baro(self, b):
        alt = b["alt"]
        if self.baro_ref is None:
            self.baro_ref = alt
            self.kf[2].p = 0.0
        d = -(alt - self.baro_ref)
        self.kf[2].update_pos(d - self.kf[2].p, 0.05)

    def acc_ref(self, t):
        if not self.horizontal_valid(t):
            self.gps_acc = [0.0, 0.0, 0.0]
            self._prev_gps_vel = None
        return self.gps_acc

    def horizontal_valid(self, t):
        if not self.gps_ok:
            return False
        # dead-reckon on IMU + GNSS velocity for up to 3 s while positions are gated
        return t - self.last_gps_t < 1.0 or (t - self.last_rx_t < 1.0 and t - self.last_gps_t < 3.5)
