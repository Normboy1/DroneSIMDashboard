"""Cascaded multicopter controller: position -> velocity -> attitude -> rate -> mixer."""

import math

from ref_math import G, clamp, cross, dot, normalize, q_from_dcm_cols, qconj, qmul, qrot

# Quad-X geometry (must match the airframe: FR ccw, RL ccw, FL cw, RR cw)
SX = (-1, 1, 1, -1)    # roll contribution sign  (tau_x = -y * T)
SY = (1, -1, 1, -1)    # pitch contribution sign (tau_y =  x * T)
SZ = (1, 1, -1, -1)    # yaw contribution sign


class PID3:
    def __init__(self, kp, ki, kd, ilim):
        self.kp, self.ki, self.kd, self.ilim = kp, ki, kd, ilim
        self.i = [0.0, 0.0, 0.0]

    def reset(self):
        self.i = [0.0, 0.0, 0.0]


class Controller:
    def __init__(self, vehicle, params):
        self.mass = vehicle["mass"]
        self.J = (vehicle["ixx"], vehicle["iyy"], vehicle["izz"])
        self.d = vehicle["arm_length"] / math.sqrt(2.0)
        self.cq = vehicle["torque_coeff"]
        self.tmax = vehicle["max_thrust_per_motor"]
        P = params
        self.pos_kp = (P.get("pos_kp_xy", 0.95), P.get("pos_kp_xy", 0.95), P.get("pos_kp_z", 1.2))
        self.vel = PID3((P.get("vel_kp_xy", 1.8), P.get("vel_kp_xy", 1.8), P.get("vel_kp_z", 4.0)),
                        (P.get("vel_ki_xy", 0.4), P.get("vel_ki_xy", 0.4), P.get("vel_ki_z", 2.0)),
                        (0, 0, 0), (3.0, 3.0, 6.0))
        self.att_kp = (P.get("att_kp_rp", 6.5), P.get("att_kp_rp", 6.5), P.get("att_kp_y", 2.8))
        self.rate = PID3((P.get("rate_kp_rp", 18.0), P.get("rate_kp_rp", 18.0), P.get("rate_kp_y", 8.0)),
                         (P.get("rate_ki_rp", 8.0), P.get("rate_ki_rp", 8.0), P.get("rate_ki_y", 3.0)),
                         (0, 0, 0), (3.0, 3.0, 2.0))
        self.max_tilt = math.radians(P.get("max_tilt_deg", 35.0))
        self.max_rate = (math.radians(220), math.radians(220), math.radians(120))
        self.max_up = P.get("max_climb_rate", 2.5)
        self.max_down = P.get("max_descent_rate", 1.5)
        self.max_acc_xy = P.get("max_accel_xy", 5.0)
        self.idle = P.get("motor_idle", 0.08)
        self.slew_xy = P.get("max_setpoint_accel_xy", 2.5)   # m/s^2 velocity-setpoint slew
        self.slew_z = P.get("max_setpoint_accel_z", 3.0)
        self.vsp_prev = None
        self.thrust_sp = 0.0
        self.q_sp = (1.0, 0.0, 0.0, 0.0)
        self.rate_sp = (0.0, 0.0, 0.0)

    def reset(self):
        self.vel.reset()
        self.rate.reset()
        self.vsp_prev = None

    # --------------------------------------------------------------- outer loops
    def position(self, pos, pos_sp, max_speed_xy, vel=None, dt=None):
        v = [self.pos_kp[i] * (pos_sp[i] - pos[i]) for i in range(3)]
        h = math.hypot(v[0], v[1])
        if h > max_speed_xy:
            v[0] *= max_speed_xy / h
            v[1] *= max_speed_xy / h
        v[2] = clamp(v[2], -self.max_up, self.max_down)
        return self.slew(v, vel, dt)

    def slew(self, v, vel=None, dt=None):
        """Acceleration-limit the velocity setpoint (smooth starts and stops)."""
        if dt is None:
            return v
        if self.vsp_prev is None:
            self.vsp_prev = list(vel) if vel is not None else [0.0, 0.0, 0.0]
        p = self.vsp_prev
        dx, dy = v[0] - p[0], v[1] - p[1]
        dh = math.hypot(dx, dy)
        lim = self.slew_xy * dt
        if dh > lim:
            dx, dy = dx * lim / dh, dy * lim / dh
        dz = clamp(v[2] - p[2], -self.slew_z * dt, self.slew_z * dt)
        self.vsp_prev = [p[0] + dx, p[1] + dy, p[2] + dz]
        return list(self.vsp_prev)

    def velocity(self, vel, vel_sp, dt, integrate=True):
        pid = self.vel
        a = [0.0, 0.0, 0.0]
        for i in range(3):
            e = vel_sp[i] - vel[i]
            if integrate:
                pid.i[i] = clamp(pid.i[i] + pid.ki[i] * e * dt, -pid.ilim[i], pid.ilim[i])
            a[i] = pid.kp[i] * e + pid.i[i]
        h = math.hypot(a[0], a[1])
        if h > self.max_acc_xy:
            a[0] *= self.max_acc_xy / h
            a[1] *= self.max_acc_xy / h
        a[2] = clamp(a[2], -7.0, 6.0)
        return a

    def thrust_and_attitude(self, q, accel_sp, yaw_sp, mass_scale=1.0):
        m = self.mass * mass_scale
        F = [m * accel_sp[0], m * accel_sp[1], m * (accel_sp[2] - G)]
        # tilt limit: horizontal force bounded by vertical force * tan(max_tilt)
        fz = max(-F[2], 0.2 * m * G)
        fh = math.hypot(F[0], F[1])
        lim = fz * math.tan(self.max_tilt)
        if fh > lim:
            F[0] *= lim / fh
            F[1] *= lim / fh
        F[2] = -fz
        zb = normalize((-F[0], -F[1], -F[2]))
        xc = (math.cos(yaw_sp), math.sin(yaw_sp), 0.0)
        yb = normalize(cross(zb, xc))
        xb = cross(yb, zb)
        self.q_sp = q_from_dcm_cols(xb, yb, zb)
        zb_cur = qrot(q, (0.0, 0.0, 1.0))
        self.thrust_sp = max(0.0, -dot(F, zb_cur))
        return self.thrust_sp, self.q_sp

    # --------------------------------------------------------------- inner loops
    def attitude(self, q, q_sp):
        qe = qmul(qconj(q), q_sp)
        if qe[0] < 0:
            qe = tuple(-c for c in qe)
        r = [clamp(2.0 * self.att_kp[i] * qe[i + 1], -self.max_rate[i], self.max_rate[i]) for i in range(3)]
        self.rate_sp = tuple(r)
        return self.rate_sp

    def rates(self, omega, rate_sp, dt, integrate=True):
        pid, J = self.rate, self.J
        tau = [0.0, 0.0, 0.0]
        for i in range(3):
            e = rate_sp[i] - omega[i]
            if integrate:
                pid.i[i] = clamp(pid.i[i] + pid.ki[i] * e * dt, -pid.ilim[i], pid.ilim[i])
            tau[i] = J[i] * (pid.kp[i] * e + pid.i[i])
        # gyroscopic compensation
        p, q, r = omega
        tau[0] += q * r * (J[2] - J[1])
        tau[1] += r * p * (J[0] - J[2])
        tau[2] += p * q * (J[1] - J[0])
        return tau

    # --------------------------------------------------------------- mixer
    def mix(self, thrust, tau, voltage_ratio):
        """Allocate thrust/torques to motors with roll/pitch > thrust > yaw priority."""
        tmax = self.tmax * max(0.3, voltage_ratio) ** 2
        tmin = tmax * self.idle ** 2
        d, cq = self.d, self.cq
        rp = [(SX[i] * tau[0] + SY[i] * tau[1]) / (4 * d) for i in range(4)]
        yw = [SZ[i] * tau[2] / (4 * cq) for i in range(4)]
        lo, hi = min(rp), max(rp)
        span = tmax - tmin
        saturated = False
        if hi - lo > span:
            s = span / (hi - lo)
            rp = [x * s for x in rp]
            lo, hi = lo * s, hi * s
            saturated = True
        base = clamp(thrust / 4.0, tmin - lo, tmax - hi)
        k = 1.0
        for i in range(4):
            t = base + rp[i]
            if yw[i] > 1e-12:
                k = min(k, (tmax - t) / yw[i])
            elif yw[i] < -1e-12:
                k = min(k, (tmin - t) / yw[i])
        k = clamp(k, 0.0, 1.0)
        saturated = saturated or k < 1.0
        motors = []
        for i in range(4):
            t = clamp(base + rp[i] + k * yw[i], tmin, tmax)
            motors.append(math.sqrt(t / tmax))
        return [clamp(m, 0.0, 1.0) for m in motors], saturated
