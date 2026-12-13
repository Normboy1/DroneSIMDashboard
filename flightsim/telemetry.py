"""Columnar telemetry recorder and CSV export."""

from __future__ import annotations

import csv
import math


class Recorder:
    def __init__(self):
        self.channels: dict[str, list] = {}
        self.n = 0

    def record(self, values: dict):
        for k, v in values.items():
            col = self.channels.get(k)
            if col is None:
                col = self.channels[k] = [None] * self.n
            if isinstance(v, bool):
                v = int(v)
            elif isinstance(v, float):
                v = None if (math.isnan(v) or math.isinf(v)) else _round(v)
            col.append(v)
        self.n += 1
        for col in self.channels.values():
            if len(col) < self.n:
                col.append(None)

    def to_dict(self):
        return {"n": self.n, "channels": self.channels}

    def write_csv(self, path):
        names = list(self.channels)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(names)
            cols = [self.channels[n] for n in names]
            for i in range(self.n):
                w.writerow(["" if c[i] is None else c[i] for c in cols])


def _round(v):
    """Keep ~6 significant digits: halves report size, far beyond sensor precision."""
    if v == 0.0:
        return 0.0
    mag = math.floor(math.log10(abs(v)))
    return round(v, max(0, 5 - mag))
