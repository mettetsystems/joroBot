"""Start and stop the OpenChamber process for this repository.

``make start`` launches ``opencode serve`` and writes
``<JOROBOT_HOME>/run/server.json`` (default ``data/run/server.json``).
``make stop`` loads that file and, when the recorded process is still
the one we started:

1. Runs ``scripts/run_idle_session.py`` to completion. The server stays
   up for the whole run, so harvest can read transcripts the plugin just
   wrote and an API evaluation can still reach a server that is meant to
   stay available until the assessment finishes.
2. Sends SIGTERM to that process group and waits.
3. Sends SIGKILL only if it is still alive when the grace period ends,
   then removes the pid file.

Shutdown always evaluates. The 15-minute quiet-period gate belongs to
the scheduled OpenChamber task (``--if-idle``); a person stopping the
app has asked for the assessment. The ledger is not reset.

``JOROBOT_MODEL`` unset or ``fake`` adds ``--dry-run``, matching the
``jorobot-idle`` agent charter. Any other model is evaluated as
configured. Paired-test seeds stay the ones in ``JoroConfig``.

Interrupting ``make stop`` during the evaluation leaves the server up.
Run ``make stop`` again to finish the shutdown.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
READY_TIMEOUT = 45.0
STOP_TIMEOUT = 20.0
SERVER_NAME = "server.json"


@dataclass
class ServerRecord:
    """The process ``make start`` owns.

    ``session_leader`` is true when this pid is the session we spawned
    (``start_new_session``). Stop then signals the whole group so child
    processes exit with the server. A daemon that forked away from that
    pid is stored with ``session_leader`` false and is signaled directly.
    ``process_started`` is the ``ps`` start time captured when the pid was
    recorded. Stop compares it before signaling so a recycled pid is left
    alone. An empty value means the start time could not be read; the pid
    file is then the identity. ``argv0`` is only used to recognize child
    listeners (the ``opencode`` or Python process name) after the session
    leader has been signaled.
    """

    pid: int
    host: str
    port: int
    argv0: str
    command: list[str]
    log: str
    started_at: str
    session_leader: bool = True
    process_started: str = ""

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"


def home_dir() -> Path:
    """Ledger root, resolved against the repository when it is relative.

    The plugin writes transcripts under ``<project>/data``. The default
    home is that same directory, independent of the caller's cwd, so a
    shutdown evaluation harvests the chats this server captured.
    """

    raw = Path(os.environ.get("JOROBOT_HOME", "data"))
    if not raw.is_absolute():
        raw = ROOT / raw
    return raw.resolve()


def server_path() -> Path:
    return home_dir() / "run" / SERVER_NAME


def log_path() -> Path:
    return home_dir() / "run" / "opencode.log"


def load_server() -> ServerRecord | None:
    path = server_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
        return ServerRecord(
            pid=int(data["pid"]),
            host=str(data["host"]),
            port=int(data["port"]),
            argv0=str(data["argv0"]),
            command=[str(part) for part in data.get("command", [])],
            log=str(data.get("log", "")),
            started_at=str(data.get("started_at", "")),
            session_leader=bool(data.get("session_leader", True)),
            process_started=str(data.get("process_started", "")),
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def save_server(record: ServerRecord) -> None:
    path = server_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(record), indent=2) + "\n")


def clear_server() -> None:
    server_path().unlink(missing_ok=True)


def pid_alive(pid: int) -> bool:
    """True when ``pid`` is still running.

    A zombie whose parent is this process counts as dead: ``os.kill(pid, 0)``
    succeeds for zombies, which would make stop wait out the grace period
    after a signal that already landed. ``waitpid`` reaps that zombie when
    we are the parent. A process started by ``make start`` is reparented
    when that command exits, so a later ``make stop`` only sees it via
    ``kill`` — either alive, or gone.
    """

    if pid <= 0:
        return False
    try:
        waited, _status = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        waited = 0
    except OSError:
        waited = 0
    if waited:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def process_command(pid: int) -> str:
    try:
        out = subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "command="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return out.strip()


def process_started(pid: int) -> str:
    """``ps`` lstart for ``pid``, or empty when the process table is unreadable.

    macOS reports a venv interpreter as ``Python.app/.../Python`` while
    ``argv0`` is ``.venv/bin/python``, so the command string is a poor
    identity. The process start time stays with the pid and changes if
    the pid is reused.
    """

    try:
        out = subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "lstart="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return " ".join(out.split())


def same_process(record: ServerRecord) -> bool:
    """True when ``record.pid`` is still the process we wrote down.

    When ``ps`` cannot be read, the pid file is the identity. Callers
    that need a dead process to look absent should check :func:`pid_alive`
    first; this function returns false for a dead pid.
    """

    if not pid_alive(record.pid):
        return False
    current = process_started(record.pid)
    if not record.process_started or not current:
        return True
    return current == record.process_started


def command_matches(pid: int, argv0: str) -> bool:
    """True when a *child* listener still belongs to the server we started.

    Used after SIGTERM to the session leader, for processes that left the
    group and are still holding the port. Unknown commands are left alone.
    CPython on macOS shows up as ``Python``; a venv argv is ``python`` or
    ``python3``.
    """

    cmdline = process_command(pid)
    if not cmdline:
        return False
    expected = Path(argv0).name.lower()
    actual = Path(cmdline.split()[0]).name.lower()
    if actual == expected or actual.startswith(expected) or expected.startswith(actual):
        return True
    if expected.startswith("python") and actual.startswith("python"):
        return True
    return expected == "opencode" and "opencode" in cmdline


def port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        try:
            sock.connect((host, port))
        except OSError:
            return False
        return True


def http_up(host: str, port: int) -> bool:
    request = urllib.request.Request(f"http://{host}:{port}/", method="GET")
    try:
        with urllib.request.urlopen(request, timeout=1.0) as response:
            return response.status < 500
    except urllib.error.HTTPError as exc:
        return exc.code < 500
    except (OSError, urllib.error.URLError):
        return False


def listeners(port: int) -> list[int]:
    """PIDs listening on ``port``. Empty when ``lsof`` is unavailable."""

    try:
        out = subprocess.check_output(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    found: list[int] = []
    for token in out.split():
        try:
            found.append(int(token))
        except ValueError:
            continue
    return found


def serve_command(host: str, port: int) -> list[str]:
    """OpenChamber server process for this repository.

    ``opencode serve`` is the v2 API and web UI. ``make start`` runs it with
    the repository as its working directory, which is where
    ``.opencode/plugins/jorobot`` loads from, then records the pid.
    ``make stop`` signals that pid. ``serve`` rejects both ``--standalone``
    and a positional directory; those belong to other ``opencode`` commands.
    """

    binary = shutil.which("opencode")
    if not binary:
        raise FileNotFoundError(
            "OpenCode CLI not found on PATH. Install it from https://opencode.ai "
            "and rerun make install."
        )
    return [
        binary,
        "--print-logs",
        "serve",
        "--hostname",
        host,
        "--port",
        str(port),
    ]


def evaluation_command() -> list[str]:
    """One idle session, always.

    No ``--if-idle``: shutdown is an explicit request for the assessment,
    including when a chat wrote a heartbeat moments ago. No ``--reset``:
    the ledger and its evidence stay. ``--dry-run`` only for the fake
    backend, so a configured local or API model is the one that is judged.
    """

    model = os.environ.get("JOROBOT_MODEL", "").strip() or "fake"
    command = [sys.executable, str(ROOT / "scripts" / "run_idle_session.py")]
    if model == "fake":
        command.append("--dry-run")
    return command


def run_evaluation() -> int:
    model = os.environ.get("JOROBOT_MODEL", "").strip() or "fake"
    command = evaluation_command()
    print(f"[stop] evaluating model {model} before shutdown", flush=True)
    print("[stop] " + " ".join(command), flush=True)
    env = os.environ.copy()
    env["JOROBOT_HOME"] = str(home_dir())
    try:
        completed = subprocess.run(command, cwd=ROOT, env=env)
    except OSError as exc:
        print(f"[stop] evaluation failed to start: {exc}", flush=True)
        return 1
    print(f"[stop] evaluation exited {completed.returncode}", flush=True)
    return completed.returncode


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _tail(path: Path, lines: int = 40) -> str:
    if not path.is_file():
        return ""
    content = path.read_text(errors="replace").splitlines()
    return "\n".join(content[-lines:])


def _append_log(record: ServerRecord, message: str) -> None:
    if not record.log:
        return
    path = Path(record.log)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            handle.write(f"[{stamp}] {message}\n")
    except OSError:
        return


def _signal(record: ServerRecord, sig: int) -> None:
    if record.session_leader and pid_alive(record.pid):
        try:
            os.killpg(record.pid, sig)
        except OSError:
            try:
                os.kill(record.pid, sig)
            except OSError:
                pass
    elif pid_alive(record.pid):
        try:
            os.kill(record.pid, sig)
        except OSError:
            pass
    for pid in listeners(record.port):
        if pid != record.pid and command_matches(pid, record.argv0):
            try:
                os.kill(pid, sig)
            except OSError:
                pass


def _wait_until_stopped(record: ServerRecord, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        alive = pid_alive(record.pid)
        listening = port_open(record.host, record.port)
        if not alive and not listening:
            return True
        time.sleep(0.2)
    return not pid_alive(record.pid) and not port_open(record.host, record.port)


def terminate(record: ServerRecord, timeout: float = STOP_TIMEOUT) -> bool:
    """SIGTERM, wait, then SIGKILL. True when the process and port are gone."""

    if not pid_alive(record.pid) and not port_open(record.host, record.port):
        return True
    print(f"[stop] sending SIGTERM to pid {record.pid}", flush=True)
    _append_log(record, f"SIGTERM pid {record.pid} after idle evaluation")
    _signal(record, signal.SIGTERM)
    if _wait_until_stopped(record, timeout):
        return True
    print(f"[stop] pid {record.pid} still alive; sending SIGKILL", flush=True)
    _append_log(record, f"SIGKILL pid {record.pid}")
    _signal(record, signal.SIGKILL)
    return _wait_until_stopped(record, 5.0)


def _bind(name: str, default: str) -> str:
    value = os.environ.get(name, default).strip()
    if not value:
        raise ValueError(f"{name} is empty")
    return value


def start(command: list[str] | None = None, ready_timeout: float = READY_TIMEOUT) -> int:
    """Launch OpenChamber and wait until it accepts HTTP. Already-up is success."""

    try:
        host = _bind("JOROBOT_HOST", "127.0.0.1")
        port = int(_bind("JOROBOT_PORT", "4747"))
    except ValueError as exc:
        print(f"[start] {exc}", flush=True)
        return 1

    existing = load_server()
    if existing and same_process(existing):
        print(f"[start] already running at {existing.url} (pid {existing.pid})", flush=True)
        return 0
    if existing and pid_alive(existing.pid) and not same_process(existing):
        print(
            f"[start] {server_path()} points at pid {existing.pid}, which is not the recorded process",
            flush=True,
        )
        return 1
    if existing:
        clear_server()

    if port_open(host, port):
        print(f"[start] {host}:{port} is already in use", flush=True)
        return 1

    try:
        argv = list(command) if command is not None else serve_command(host, port)
    except FileNotFoundError as exc:
        print(f"[start] {exc}", flush=True)
        return 1
    if not argv:
        print("[start] empty server command", flush=True)
        return 1

    log = log_path()
    log.parent.mkdir(parents=True, exist_ok=True)
    record = ServerRecord(
        pid=0,
        host=host,
        port=port,
        argv0=argv[0],
        command=argv,
        log=str(log),
        started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        session_leader=True,
    )
    with log.open("ab", buffering=0) as handle:
        try:
            proc = subprocess.Popen(
                argv,
                cwd=ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            print(f"[start] failed to launch: {exc}", flush=True)
            return 1
    record.pid = proc.pid
    record.process_started = process_started(proc.pid)
    save_server(record)

    deadline = time.monotonic() + ready_timeout
    while time.monotonic() < deadline:
        if http_up(host, port):
            if not pid_alive(proc.pid):
                adopted = [pid for pid in listeners(port) if command_matches(pid, record.argv0)]
                if not adopted:
                    clear_server()
                    print(
                        f"[start] {record.url} answered but the launched pid {proc.pid} has exited",
                        flush=True,
                    )
                    return 1
                record.pid = adopted[0]
                record.session_leader = False
                record.process_started = process_started(adopted[0])
                save_server(record)
            print(f"[start] OpenChamber at {record.url}", flush=True)
            print(f"[start] pid {record.pid}, log {_display(log)}", flush=True)
            return 0
        if not pid_alive(proc.pid):
            break
        time.sleep(0.25)

    print(f"[start] server did not become ready at {record.url}", flush=True)
    trailed = _tail(log)
    if trailed:
        print(trailed, flush=True)
    terminate(record, timeout=5.0)
    if not pid_alive(record.pid):
        clear_server()
    return 1


def stop(
    evaluate: Callable[[], int] | None = None,
    timeout: float = STOP_TIMEOUT,
) -> int:
    """Evaluate, then stop. The callable runs only while the server is alive.

    ``evaluate`` defaults to :func:`run_evaluation`. Tests pass a callable
    that checks the server is still accepting work. The recorded process
    is signaled only after that callable returns.
    """

    record = load_server()
    if record is None or not pid_alive(record.pid):
        if record is not None:
            clear_server()
            print(f"[stop] OpenChamber is not running (cleared stale pid {record.pid}).", flush=True)
        else:
            print("[stop] OpenChamber is not running.", flush=True)
        return 0
    if not same_process(record):
        print(
            f"[stop] pid {record.pid} is not the OpenChamber process recorded in {server_path()}",
            flush=True,
        )
        return 1

    code = (evaluate or run_evaluation)()
    print("[stop] shutting down OpenChamber", flush=True)
    stopped = terminate(record, timeout=timeout)
    if not stopped:
        print(f"[stop] pid {record.pid} is still running", flush=True)
        return 1
    clear_server()
    if code == 0:
        print("[stop] server stopped", flush=True)
    else:
        print(f"[stop] server stopped; evaluation exited {code}", flush=True)
    return code


def status() -> int:
    record = load_server()
    if record is None:
        print("[status] stopped", flush=True)
        return 0
    if not pid_alive(record.pid):
        clear_server()
        print(f"[status] stopped (cleared stale pid {record.pid})", flush=True)
        return 0
    if not same_process(record):
        print(f"[status] pid {record.pid} is not the process that was recorded", flush=True)
        return 1
    print("[status] running", flush=True)
    print(f"url: {record.url}", flush=True)
    print(f"pid: {record.pid}", flush=True)
    if record.log:
        print(f"log: {_display(Path(record.log))}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "stop", "status"))
    args = parser.parse_args(argv)
    if args.command == "start":
        return start()
    if args.command == "stop":
        return stop()
    return status()


if __name__ == "__main__":
    raise SystemExit(main())
