"""Atmosphere, wind/turbulence and battery models."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

from .mathutil import derive_rng


@dataclass
class EnvironmentParams:
    wind: tuple = (0.0, 0.0, 0.0)          # mean wind, NED m/s (direction air moves TO)
    turbulence: float = 0.0                # gust intensity sigma, m/s
    turbulence_tau: float = 2.0            # gust correlation time, s
    air_density: float = 1.225             # kg/m^3
    mag_field: tuple = (0.21, 0.0, 0.42)   # Earth field NED, gauss (declination already applied)
    home_lat: float = 47.397742            # deg
    home_lon: float = 8.545594             # deg
    home_alt: float = 488.0                # m AMSL

    @classmethod
    def from_dict(cls, d: dict | None) -> "EnvironmentParams":
        p = cls()
        for k, v in (d or {}).items():
            if not hasattr(p, k):
                raise ValueError(f"unknown environment parameter '{k}'")
            setattr(p, k, tuple(v) if isinstance(v, list) else v)
        return p

    def to_dict(self):
        return {f.name: (list(getattr(self, f.name)) if isinstance(getattr(self, f.name), tuple)
                         else getattr(self, f.name)) for f in fields(self)}


class Wind:
    """Mean wind + first-order Gauss-Markov turbulence + injected gusts."""

    def __init__(self, params: EnvironmentParams, seed: int):
        self.p = params
        self.rng = derive_rng(seed, "wind")
        self.turb = [0.0, 0.0, 0.0]
        self.gust = (0.0, 0.0, 0.0)        # set by fault injection

    def update(self, dt):
        sigma, tau = self.p.turbulence, self.p.turbulence_tau
        if sigma > 0.0:
            k = math.sqrt(2.0 * dt / tau) * sigma
            g = self.rng.gauss
            for i in range(3):
                scale = 0.5 if i == 2 else 1.0
                self.turb[i] += -self.turb[i] / tau * dt + k * scale * g(0.0, 1.0)

    @property
    def velocity(self):
        w, t, g = self.p.wind, self.turb, self.gust
        return (w[0] + t[0] + g[0], w[1] + t[1] + g[1], w[2] + t[2] + g[2])


@dataclass
class BatteryParams:
    cells: int = 4
    capacity_mah: float = 5000.0
    internal_resistance: float = 0.025     # ohm (pack)
    initial_soc: float = 1.0
    figure_of_merit: float = 0.55          # rotor efficiency vs ideal momentum theory
    electrical_efficiency: float = 0.82    # ESC + motor
    avionics_power: float = 5.0            # W
    cutoff_cell_voltage: float = 3.0       # brownout below this

    @classmethod
    def from_dict(cls, d: dict | None) -> "BatteryParams":
        p = cls()
        for k, v in (d or {}).items():
            if not hasattr(p, k):
                raise ValueError(f"unknown battery parameter '{k}'")
            setattr(p, k, v)
        return p

    def to_dict(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}


# Open-circuit voltage per cell vs state of charge (LiPo, piecewise linear)
_OCV = ((0.0, 3.27), (0.05, 3.50), (0.10, 3.60), (0.20, 3.70), (0.40, 3.78),
        (0.60, 3.87), (0.80, 4.00), (0.95, 4.13), (1.0, 4.20))


def ocv_per_cell(soc):
    soc = max(0.0, min(1.0, soc))
    for (s0, v0), (s1, v1) in zip(_OCV, _OCV[1:]):
        if soc <= s1:
            return v0 + (v1 - v0) * (soc - s0) / (s1 - s0)
    return _OCV[-1][1]


class Battery:
    def __init__(self, params: BatteryParams, prop_diameter: float, air_density: float):
        self.p = params
        self.soc = params.initial_soc
        self.current = 0.0
        self.voltage = ocv_per_cell(self.soc) * params.cells
        self.full_voltage = 4.2 * params.cells
        self.capacity_as = params.capacity_mah * 3.6
        self.consumed_mah = 0.0
        disk_area = math.pi * (prop_diameter / 2.0) ** 2
        self._ideal_k = 1.0 / math.sqrt(2.0 * air_density * disk_area)
        self.brownout = False

    def update(self, thrusts, dt, shaft_power=None):
        """``shaft_power`` (W) comes from the measured propeller model when available;
        otherwise mechanical power is estimated from momentum theory and a figure of merit."""
        p = self.p
        if shaft_power is not None:
            mech = max(0.0, shaft_power)
        else:
            mech = sum(t ** 1.5 for t in thrusts if t > 0.0) * self._ideal_k / p.figure_of_merit
        power = mech / p.electrical_efficiency + p.avionics_power
        ocv = ocv_per_cell(self.soc) * p.cells
        # Solve P = I * (OCV - I R) for the smaller root.
        disc = ocv * ocv - 4.0 * p.internal_resistance * power
        if disc <= 0.0:
            self.current = ocv / (2.0 * p.internal_resistance)
        else:
            self.current = (ocv - math.sqrt(disc)) / (2.0 * p.internal_resistance)
        self.voltage = ocv - self.current * p.internal_resistance
        self.soc = max(0.0, self.soc - self.current * dt / self.capacity_as)
        self.consumed_mah += self.current * dt / 3.6
        if self.voltage < p.cutoff_cell_voltage * p.cells or self.soc <= 0.0:
            self.brownout = True

    @property
    def voltage_factor(self):
        """Rotor speed scales with supply voltage (ESC duty cycle * V)."""
        if self.brownout:
            return 0.0
        return max(0.0, self.voltage / self.full_voltage)
