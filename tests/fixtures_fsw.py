"""Deliberately misbehaving flight software used to test the harness watchdogs."""
import json
import sys
import time


class Base:
    def init(self, msg):
        self.n = 0
        return {"type": "ready", "name": type(self).__name__, "version": "test"}

    def step(self, msg):
        self.n += 1
        return {"motors": [0.0, 0.0, 0.0, 0.0]}


class Constant(Base):
    """Open-loop constant motor command (physics tests)."""
    U = 0.0

    def step(self, msg):
        return {"motors": [self.U] * 4}


class Raises(Base):
    def step(self, msg):
        self.n += 1
        if self.n == 50:
            raise ZeroDivisionError("division by zero in attitude controller")
        return {"motors": [0.0] * 4}


class EmitsNaN(Base):
    def step(self, msg):
        self.n += 1
        return {"motors": [float("nan") if self.n > 10 else 0.0, 0.0, 0.0, 0.0]}


class WrongArity(Base):
    def step(self, msg):
        return {"motors": [0.1, 0.1, 0.1]}


def stdio_main(behaviour):
    """Process FSW: 'hang' stops replying, 'exit' dies, 'noise' printfs to stdout."""
    n = 0
    for line in sys.stdin:
        msg = json.loads(line)
        if msg["type"] == "init":
            out = {"type": "ready", "name": "fixture-" + behaviour}
        elif msg["type"] == "shutdown":
            break
        else:
            n += 1
            if behaviour == "hang" and n == 20:
                time.sleep(60)
            if behaviour == "exit" and n == 20:
                print("fatal: watchdog bite", file=sys.stderr, flush=True)
                sys.exit(3)
            if behaviour == "noise" and n % 10 == 0:
                print(f"debug tick {n}", flush=True)
            out = {"motors": [0.0] * 4, "events": ["tick"] if n == 5 else []}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    stdio_main(sys.argv[1])
