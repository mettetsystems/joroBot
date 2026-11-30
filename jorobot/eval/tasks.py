"""Coding-task bank (user decision: coding evals first).

A task is a small pure-Python function with expression tests. The grader
executes the submission in a subprocess; the runner protocol is a JSON
line on stdout: {"results": [{"expr", "ok", "got"}]}.

Extend by dropping JSON files into the bank dir or calling register().
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Task:
    task_id: str
    prompt: str                      # shown to the model (implies the function name)
    function_name: str               # the entry point the tests call
    tests: list[dict] = field(default_factory=list)  # {"expr", "expected_repr"}
    reference: str = ""              # one known-good solution (for docs/tests)


def load_default_bank() -> list[Task]:
    """Three seed tasks: one healthy, one repetition-prone, one verbose.

    The fake backend is calibrated to fail on the latter two without
    steering, so the full idle loop is demonstrable offline.
    """
    return [
        Task(
            task_id="fib",
            function_name="fib",
            prompt=(
                "TASK_ID:fib\nWrite a Python function `fib(n)` returning the "
                "n-th Fibonacci number (fib(0) == 0). Answer with a single "
                "python code block."
            ),
            tests=[
                {"expr": "fib(0)", "expected_repr": "0"},
                {"expr": "fib(1)", "expected_repr": "1"},
                {"expr": "fib(10)", "expected_repr": "55"},
            ],
            reference=(
                "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n"
                "        a, b = b, a + b\n    return a"
            ),
        ),
        Task(
            task_id="palindrome",
            function_name="is_palindrome",
            prompt=(
                "TASK_ID:palindrome\nWrite a Python function `is_palindrome(s)` "
                "that ignores case and non-alphanumerics. Answer with a single "
                "python code block."
            ),
            tests=[
                {"expr": "is_palindrome('A man, a plan, a canal: Panama')", "expected_repr": "True"},
                {"expr": "is_palindrome('race a car')", "expected_repr": "False"},
                {"expr": "is_palindrome('')", "expected_repr": "True"},
            ],
            reference=(
                "def is_palindrome(s):\n    s = ''.join(c.lower() for c in s "
                "if c.isalnum())\n    return s == s[::-1]"
            ),
        ),
        Task(
            task_id="word_stats",
            function_name="word_stats",
            prompt=(
                "TASK_ID:word_stats\nWrite a Python function `word_stats(text)` "
                "returning {'count': int, 'longest': str}. Answer with a single "
                "python code block. Be concise."
            ),
            tests=[
                {"expr": "word_stats('a bb ccc')", "expected_repr": "{'count': 3, 'longest': 'ccc'}"},
                {"expr": "word_stats('')", "expected_repr": "{'count': 0, 'longest': ''}"},
            ],
            reference=(
                "def word_stats(text):\n    words = text.split()\n"
                "    return {'count': len(words), 'longest': max(words, key=len) if words else ''}"
            ),
        ),
        Task(
            task_id="clamp",
            function_name="clamp",
            prompt=(
                "TASK_ID:clamp\nWrite a Python function `clamp(x, lo, hi)` "
                "constraining x to [lo, hi]. Answer with a single python code block."
            ),
            tests=[
                {"expr": "clamp(5, 0, 10)", "expected_repr": "5"},
                {"expr": "clamp(-1, 0, 10)", "expected_repr": "0"},
                {"expr": "clamp(11, 0, 10)", "expected_repr": "10"},
            ],
            reference=(
                "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))"
            ),
        ),
        Task(
            task_id="slugify",
            function_name="slugify",
            prompt=(
                "TASK_ID:slugify\nWrite a Python function `slugify(s)` that "
                "lowercases, replaces runs of non-alphanumerics with a single "
                "dash, and strips edge dashes. Answer with a single python "
                "code block."
            ),
            tests=[
                {"expr": "slugify('Hello World!')", "expected_repr": "'hello-world'"},
                {"expr": "slugify('  A  B  ')", "expected_repr": "'a-b'"},
                {"expr": "slugify('')", "expected_repr": "''"},
            ],
            reference=(
                "import re\n\ndef slugify(s):\n    return re.sub(r'[^a-z0-9]+', "
                "'-', s.lower()).strip('-')"
            ),
        ),
    ]


def load_bank(directory: Path | None = None) -> list[Task]:
    """Load the default bank plus any JSON task files in ``directory``."""
    tasks = load_default_bank()
    if directory and directory.exists():
        for fp in sorted(directory.glob("*.json")):
            data = json.loads(fp.read_text())
            tasks.append(Task(**data))
    return tasks


def task_by_id(tasks: list[Task], task_id: str) -> Task | None:
    return next((t for t in tasks if t.task_id == task_id), None)
