import math

from flightsim.fsw import PythonFSW
from flightsim.mathutil import GRAVITY, q_from_euler, q_rotate, q_to_euler
from flightsim.simulator import Simulation
from flightsim.vehicle import Quadrotor, VehicleParams

from conftest import FIXTURES, minimal


def hover_u(p: VehicleParams, voltage_factor=1.0):
    return math.sqrt(p.mass * GRAVITY / 4 / p.max_thrust_per_motor) / voltage_factor


def test_euler_quaternion_roundtrip():
    for r, p, y in [(0.1, -0.2, 0.3), (-1.0, 0.5, 3.0), (0.0, 0.0, -2.5)]:
        assert all(abs(a - b) < 1e-9 for a, b in zip(q_to_euler(q_from_euler(r, p, y)), (r, p, y)))


def test_hover_equilibrium():
    p = VehicleParams()
    v = Quadrotor(p, initial_pos=(0, 0, -10))
    v.state.on_ground = False
    u = hover_u(p)
    v.rotor_speed = [u * p.max_rotor_speed] * 4      # rotors already spun up
    for _ in range(2000):                      # 4 s at 500 Hz
        v.update_motors([u] * 4, 1.0, 0.002)
        v.step(0.002)
    assert abs(v.state.vel[2]) < 1e-6
    assert abs(v.state.pos[2] + 10) < 1e-4
    assert max(abs(w) for w in v.state.omega) < 1e-9


def test_free_fall_and_crash():
    v = Quadrotor(VehicleParams(), initial_pos=(0, 0, -20))
    v.state.on_ground = False
    t = 0.0
    while not v.crashed and t < 5:
        v.update_motors([0] * 4, 1.0, 0.002)
        v.step(0.002)
        t += 0.002
    assert v.crashed and "impact" in v.crash_reason
    # 20 m free fall with drag: roughly sqrt(2h/g) = 2.0 s, drag slows it a little
    assert 2.0 < t < 2.4


def test_torque_signs_match_frd_convention():
    p = VehicleParams()
    v = Quadrotor(p)
    base = hover_u(p)
    # more thrust on the left motors (1: RL, 2: FL) -> roll right (positive roll rate)
    v.update_motors([base, base * 1.1, base * 1.1, base], 1.0, 1.0)
    _, tau = v.body_wrench()
    assert tau[0] > 0 and abs(tau[1]) < 1e-9
    # more thrust on front motors (0: FR, 2: FL) -> pitch up (positive)
    v.update_motors([base * 1.1, base, base * 1.1, base], 1.0, 1.0)
    _, tau = v.body_wrench()
    assert tau[1] > 0
    # CCW props (0, 1) faster -> positive yaw reaction torque
    v.update_motors([base * 1.1, base * 1.1, base, base], 1.0, 1.0)
    _, tau = v.body_wrench()
    assert tau[2] > 0


def test_accelerometer_reads_gravity_at_rest():
    class Idle:
        def init(self, m):
            return {}

        def step(self, m):
            self.last = m
            return {"motors": [0, 0, 0, 0]}

    fsw = PythonFSW(f"{FIXTURES}:Base")
    sim = Simulation(minimal(1.0, sensors={"accel_bias_sigma": 0.0, "accel_noise_density": 0.0,
                                           "accel_bias_walk": 0.0}), fsw)
    sim.run()
    f = sim.sensors.latest["imu"]["accel"]
    assert abs(f[2] + GRAVITY) < 1e-6 and abs(f[0]) < 1e-9


def test_motor_lag_first_order():
    p = VehicleParams(motor_time_constant=0.05)
    v = Quadrotor(p)
    for _ in range(25):                         # one time constant at 500 Hz
        v.update_motors([1.0] * 4, 1.0, 0.002)
    assert abs(v.rotor_speed[0] / p.max_rotor_speed - (1 - math.exp(-1))) < 1e-3


def test_battery_drains_and_sags():
    from flightsim.environment import Battery, BatteryParams
    b = Battery(BatteryParams(), 0.254, 1.225)
    v0 = b.voltage
    for _ in range(500 * 60):                   # one minute of hover
        b.update([3.7] * 4, 0.002)
    assert 0.9 < b.soc < 0.97
    assert 8 < b.current < 25
    assert b.voltage < v0


def test_wind_pushes_unpowered_drag_direction():
    v = Quadrotor(VehicleParams(), initial_pos=(0, 0, -100))
    v.state.on_ground = False
    u = hover_u(v.p)
    for _ in range(500):
        v.update_motors([u] * 4, 1.0, 0.002)
        v.step(0.002, wind=(5.0, 0.0, 0.0))
    assert v.state.vel[0] > 0.3
    assert abs(q_rotate(v.state.q, (1, 0, 0))[0] - 1) < 1e-9
