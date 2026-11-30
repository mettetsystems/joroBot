"""Grader g(x, y) for coding tasks: execute the submission, compare results.

Subprocess sandbox with a wall-clock timeout. Good enough for local
development; real isolation (containers/nsjail) is future work — do not
point this at untrusted code.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .behaviors import classify_answer
from .tasks import Task

_RUNNER = '''\
import importlib, json, sys
mod = importlib.import_module("candidate")
results = []
for case in json.load(open("tests.json")):
    try:
        got = eval(case["expr"], vars(mod))
        ok = repr(got) == case["expected_repr"]
    except Exception as e:  # noqa: BLE001 - report, don't die
        got = f"{type(e).__name__}: {e}"
        ok = False
    results.append({"expr": case["expr"], "ok": ok, "got": str(got)})
print(json.dumps({"results": results}))
'''


@dataclass
class Grade:
    correct: int                       # 0 | 1 — the paper's g(x, y)
    failure_class: str | None          # FailureClass value, when incorrect
    detail: str
    passed_tests: int = 0
    total_tests: int = 0


def grade_submission(
    task: Task,
    submission: str,
    *,
    finish_reason: str = "stop",
    timeout_s: float = 15.0,
) -> Grade:
    """Grade one answer to one task.

    Behavioral flags (token_cut, repetition) take precedence over test
    results: an answer that never finishes cannot be right (paper Sec. 2.1).
    """
    flags = classify_answer(finish_reason, submission)
    if "token_cut" in flags:
        return Grade(0, "token_cut", "answer truncated before completion")
    if "repetition" in flags:
        return Grade(0, "repetition", "degenerate tail repetition detected")

    code = _extract_code(submission)
    if not code:
        return Grade(0, "wrong", "no python code block found")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        (td_path / "candidate.py").write_text(code)
        (td_path / "tests.json").write_text(json.dumps(task.tests))
        (td_path / "runner.py").write_text(_RUNNER)
        try:
            proc = subprocess.run(
                [sys.executable, "runner.py"],
                cwd=td_path,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return Grade(0, "timeout", f"execution exceeded {timeout_s}s")

    if proc.returncode != 0 or not proc.stdout.strip():
        tail = (proc.stderr or proc.stdout or "")[-300:]
        return Grade(0, "crash", f"runner failed: {tail}")

    results = json.loads(proc.stdout)["results"]
    n_pass = sum(1 for r in results if r["ok"])
    if n_pass == len(results):
        return Grade(1, None, "all tests passed", n_pass, len(results))
    first_fail = next(r for r in results if not r["ok"])
    return Grade(
        0,
        "wrong",
        f"{first_fail['expr']} -> {first_fail['got']}",
        n_pass,
        len(results),
    )


def _extract_code(submission: str) -> str:
    """Pull the last fenced python block; fall back to raw text."""
    blocks: list[str] = []
    lines = submission.splitlines()
    buf: list[str] = []
    inside = False
    for ln in lines:
        stripped = ln.strip().lower()
        if stripped.startswith("```python"):
            inside = True
            buf = []
            continue
        if inside and stripped.startswith("```"):
            blocks.append("\n".join(buf))
            inside = False
            continue
        if inside:
            buf.append(ln)
    if blocks:
        return blocks[-1]
    return submission if "def " in submission else ""
