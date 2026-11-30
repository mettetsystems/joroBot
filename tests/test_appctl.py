"""Shutdown order: the idle evaluation finishes before the server is signaled."""

import shutil
import socket
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jorobot.harness.server import (  # noqa: E402
    ServerRecord,
    evaluation_command,
    serve_command,
    http_up,
    load_server,
    pid_alive,
    port_open,
    save_server,
    start,
    stop,
)


def test_shutdown_evaluation_is_a_full_session(monkeypatch):
    monkeypatch.delenv("JOROBOT_MODEL", raising=False)
    command = evaluation_command()
    assert command[-1] == "--dry-run"
    assert "--if-idle" not in command
    assert "--reset" not in command
    assert command[-2].endswith("run_idle_session.py")

    monkeypatch.setenv("JOROBOT_MODEL", "local:tiny")
    command = evaluation_command()
    assert "--dry-run" not in command
    assert "--if-idle" not in command
    assert "--reset" not in command


def test_stop_with_no_server_does_not_evaluate(tmp_path, monkeypatch):
    monkeypatch.setenv("JOROBOT_HOME", str(tmp_path))
    called = False

    def evaluate() -> int:
        nonlocal called
        called = True
        return 0

    assert stop(evaluate=evaluate) == 0
    assert called is False


def test_failed_evaluation_still_stops_the_process(tmp_path, monkeypatch):
    monkeypatch.setenv("JOROBOT_HOME", str(tmp_path))
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    save_server(
        ServerRecord(
            pid=proc.pid,
            host="127.0.0.1",
            port=port,
            argv0=sys.executable,
            command=[sys.executable, "-c", "sleep"],
            log="",
            started_at="test",
            session_leader=True,
        )
    )
    try:
        seen: dict[str, bool] = {}

        def evaluate() -> int:
            seen["alive"] = pid_alive(proc.pid)
            return 4

        assert stop(evaluate=evaluate, timeout=5) == 4
        assert seen["alive"] is True
        assert not pid_alive(proc.pid)
        assert load_server() is None
    finally:
        if pid_alive(proc.pid):
            subprocess.run(["kill", "-KILL", f"-{proc.pid}"], check=False)


def test_stop_evaluates_before_the_server_exits(tmp_path, monkeypatch):
    monkeypatch.setenv("JOROBOT_HOME", str(tmp_path))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("JOROBOT_HOST", "127.0.0.1")
    monkeypatch.setenv("JOROBOT_PORT", str(port))
    command = [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"]
    record_pid = 0
    try:
        assert start(command=command, ready_timeout=10) == 0
        record = load_server()
        assert record is not None
        record_pid = record.pid
        assert http_up("127.0.0.1", port)

        def evaluate() -> int:
            assert http_up("127.0.0.1", port)
            assert pid_alive(record_pid)
            return 0

        assert stop(evaluate=evaluate, timeout=5) == 0
        assert not port_open("127.0.0.1", port)
        assert load_server() is None
    finally:
        if record_pid and pid_alive(record_pid):
            subprocess.run(["kill", "-KILL", f"-{record_pid}"], check=False)


def test_serve_command_launches_opencode_serve():
    binary = shutil.which("opencode")
    if binary is None:
        return
    command = serve_command("127.0.0.1", 4747)
    assert command[:3] == [binary, "--print-logs", "serve"]
    assert "--standalone" not in command
    assert "--hostname" in command and "127.0.0.1" in command
    assert "--port" in command and "4747" in command
    assert command[-1] == "4747"


def test_make_targets_call_appctl():
    text = Path(__file__).resolve().parents[1].joinpath("Makefile").read_text()
    for target in ("install:", "start stop status:"):
        assert target in text
    recipe = text.split("start stop status:", 1)[1]
    assert "scripts/appctl.py $@" in recipe
    assert "opencode" in text
