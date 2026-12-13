"""Adapters that connect flight software under test (FSW) to the simulator.

All adapters speak the same lockstep message protocol (``docs/protocol.md``):
the simulator sends ``init`` once, then a ``step`` per controller tick, and
waits for the reply before advancing physics.  Lockstep makes every run
bit-for-bit reproducible no matter how slow the host or how long you sit
on a debugger breakpoint (raise ``--timeout``).

FSW spec strings:

* ``py:path/to/file.py:ClassName``  - in-process Python class
* ``py:package.module:ClassName``   - importable Python class
* ``cmd:<command line>``            - subprocess, NDJSON over stdin/stdout
* ``tcp:<host>:<port>``             - FSW listening on TCP, NDJSON
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import queue
import shlex
import socket
import subprocess
import sys
import threading
import time

PROTOCOL_VERSION = 1


class FSWError(Exception):
    """Fatal flight-software failure (crash, hang, protocol violation)."""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


class FSWAdapter:
    name = "fsw"
    spec = ""

    def start(self, init_msg: dict) -> dict:
        raise NotImplementedError

    def step(self, msg: dict) -> dict:
        raise NotImplementedError

    def close(self):
        pass

    def drain_output(self):
        """Return list of text lines the FSW wrote to stderr since last call."""
        return []


# --------------------------------------------------------------------------- python

class PythonFSW(FSWAdapter):
    """In-process Python flight software.

    The class must implement ``init(msg) -> dict`` and ``step(msg) -> dict``
    (and optionally ``shutdown()``).  Exceptions are converted into
    ``fsw_exception`` failures with the traceback preserved.
    """

    def __init__(self, target: str):
        self.spec = "py:" + target
        path, _, cls_name = target.rpartition(":")
        if not path or not cls_name:
            raise ValueError(f"python FSW spec must be 'py:<file-or-module>:<Class>', got '{target}'")
        if path.endswith(".py") or os.path.sep in path:
            path = os.path.abspath(path)
            mod_name = "fsw_under_test_" + os.path.splitext(os.path.basename(path))[0]
            d = os.path.dirname(path)
            if d not in sys.path:
                sys.path.insert(0, d)
            spec = importlib.util.spec_from_file_location(mod_name, path)
            if spec is None:
                raise ValueError(f"cannot load {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            spec.loader.exec_module(module)
        else:
            module = importlib.import_module(path)
        self.cls = getattr(module, cls_name)
        self.name = cls_name
        self.instance = None

    def _call(self, fn, msg):
        try:
            return fn(msg)
        except Exception as exc:  # noqa: BLE001 - FSW bugs are test results, not harness errors
            import traceback
            raise FSWError("fsw_exception", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}") from exc

    def start(self, init_msg):
        self.instance = self.cls()
        return self._call(self.instance.init, init_msg) or {}

    def step(self, msg):
        return self._call(self.instance.step, msg)

    def close(self):
        if self.instance is not None and hasattr(self.instance, "shutdown"):
            try:
                self.instance.shutdown()
            except Exception:  # noqa: BLE001
                pass


# --------------------------------------------------------------------------- stream (process / tcp)

class _LineStream(FSWAdapter):
    """Shared NDJSON request/response logic with watchdog timeouts."""

    def __init__(self, timeout):
        self.timeout = timeout
        self._q: queue.Queue = queue.Queue()
        self._stderr: list = []
        self._stderr_lock = threading.Lock()
        self.stdout_noise = []

    def _reader(self, readline):
        try:
            for line in iter(readline, ""):
                self._q.put(line)
        except (OSError, ValueError):
            pass
        self._q.put(None)

    def _stderr_reader(self, stream):
        try:
            for line in iter(stream.readline, ""):
                with self._stderr_lock:
                    self._stderr.append(line.rstrip("\n"))
        except (OSError, ValueError):
            pass

    def drain_output(self):
        with self._stderr_lock:
            out, self._stderr = self._stderr, []
        if self.stdout_noise:
            out = self.stdout_noise + out
            self.stdout_noise = []
        return out

    def _send(self, msg):
        raise NotImplementedError

    def _exit_info(self):
        return ""

    def _request(self, msg, timeout):
        try:
            self._send(json.dumps(msg, separators=(",", ":"), allow_nan=False) + "\n")
        except (BrokenPipeError, OSError) as exc:
            raise FSWError("fsw_crash", f"could not write to FSW ({exc}){self._exit_info()}") from exc
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise FSWError("fsw_timeout",
                               f"no reply to '{msg['type']}' within {timeout:.2f}s wall-clock (watchdog)")
            try:
                line = self._q.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                time.sleep(0.05)
                raise FSWError("fsw_crash", f"FSW closed its output stream{self._exit_info()}")
            s = line.strip()
            if not s:
                continue
            if not s.startswith("{"):
                # printf-debugging on stdout: keep it, but it is not protocol
                self.stdout_noise.append("[stdout] " + s)
                continue
            try:
                return json.loads(s)
            except json.JSONDecodeError as exc:
                raise FSWError("protocol_error", f"invalid JSON from FSW: {exc}: {s[:200]}") from exc

    def start(self, init_msg):
        return self._request(init_msg, max(self.timeout, 10.0))

    def step(self, msg):
        return self._request(msg, self.timeout)


class ProcessFSW(_LineStream):
    def __init__(self, command: str, timeout=2.0, cwd=None, env=None):
        super().__init__(timeout)
        self.spec = "cmd:" + command
        argv = shlex.split(command)
        self.name = os.path.basename(argv[0]) if argv else "process"
        self.command = command
        self.proc = None
        self._argv = argv
        self._cwd = cwd
        self._env = env

    def start(self, init_msg):
        try:
            self.proc = subprocess.Popen(
                self._argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, bufsize=1, cwd=self._cwd, env={**os.environ, **(self._env or {})})
        except OSError as exc:
            raise FSWError("fsw_crash", f"failed to launch '{self.command}': {exc}") from exc
        threading.Thread(target=self._reader, args=(self.proc.stdout.readline,), daemon=True).start()
        threading.Thread(target=self._stderr_reader, args=(self.proc.stderr,), daemon=True).start()
        return super().start(init_msg)

    def _send(self, data):
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def _exit_info(self):
        if self.proc is None:
            return ""
        try:
            code = self.proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            return " (process still running)"
        desc = f" (exit code {code}"
        if code < 0:
            import signal
            try:
                desc += f", killed by {signal.Signals(-code).name}"
            except ValueError:
                pass
        return desc + ")"

    def close(self):
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                try:
                    self._send(json.dumps({"type": "shutdown"}) + "\n")
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
        finally:
            for s in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                try:
                    s.close()
                except OSError:
                    pass


class TcpFSW(_LineStream):
    def __init__(self, host, port, timeout=2.0):
        super().__init__(timeout)
        self.spec = f"tcp:{host}:{port}"
        self.name = self.spec
        self.addr = (host, int(port))
        self.sock = None

    def start(self, init_msg):
        deadline = time.monotonic() + 10.0
        while True:
            try:
                self.sock = socket.create_connection(self.addr, timeout=5.0)
                break
            except OSError as exc:
                if time.monotonic() > deadline:
                    raise FSWError("fsw_crash", f"cannot connect to FSW at {self.addr}: {exc}") from exc
                time.sleep(0.2)
        self.sock.settimeout(None)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._rfile = self.sock.makefile("r", encoding="utf-8", newline="\n")
        threading.Thread(target=self._reader, args=(self._rfile.readline,), daemon=True).start()
        return super().start(init_msg)

    def _send(self, data):
        self.sock.sendall(data.encode())

    def close(self):
        if self.sock:
            try:
                self._send(json.dumps({"type": "shutdown"}) + "\n")
            except OSError:
                pass
            self.sock.close()


def make_fsw(spec: str, timeout: float = 2.0) -> FSWAdapter:
    kind, _, rest = spec.partition(":")
    if kind == "py":
        return PythonFSW(rest)
    if kind == "cmd":
        return ProcessFSW(rest, timeout=timeout)
    if kind == "tcp":
        host, _, port = rest.rpartition(":")
        return TcpFSW(host or "127.0.0.1", port, timeout=timeout)
    raise ValueError(f"unknown FSW spec '{spec}': use py:<file>:<Class>, cmd:<command> or tcp:<host>:<port>")


# --------------------------------------------------------------------------- output validation

def validate_actuators(reply, n_motors=4):
    """Return (motors, problems). Invalid values are replaced so the sim can continue."""
    problems = []
    if not isinstance(reply, dict):
        return [0.0] * n_motors, [f"reply is not an object: {type(reply).__name__}"]
    motors = reply.get("motors")
    if motors is None:
        return None, []          # "no change" - hold previous command
    if not isinstance(motors, list) or len(motors) != n_motors:
        return [0.0] * n_motors, [f"'motors' must be a list of {n_motors} numbers, got {motors!r:.80}"]
    out = []
    for i, m in enumerate(motors):
        if not isinstance(m, (int, float)) or isinstance(m, bool) or math.isnan(m) or math.isinf(m):
            problems.append(f"motor {i} command is not a finite number ({m!r})")
            out.append(0.0)
        elif m < -1e-6 or m > 1.0 + 1e-6:
            problems.append(f"motor {i} command {m:.4f} outside [0, 1] (clamped)")
            out.append(min(1.0, max(0.0, m)))
        else:
            out.append(float(m))
    return out, problems
