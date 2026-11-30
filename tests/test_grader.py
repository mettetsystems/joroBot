import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jorobot.eval.grader import grade_submission
from jorobot.eval.tasks import load_default_bank, task_by_id


def _bank():
    return load_default_bank()


def test_correct_submission_passes():
    task = task_by_id(_bank(), "fib")
    sub = "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```"
    g = grade_submission(task, sub)
    assert g.correct == 1
    assert g.failure_class is None
    assert g.passed_tests == g.total_tests == 3


def test_wrong_submission_fails():
    task = task_by_id(_bank(), "fib")
    g = grade_submission(task, "```python\ndef fib(n):\n    return n\n```")
    assert g.correct == 0
    assert g.failure_class == "wrong"


def test_repetition_flag_beats_tests():
    task = task_by_id(_bank(), "fib")
    sub = "let me think again and again. " * 30
    g = grade_submission(task, sub)
    assert g.correct == 0 and g.failure_class == "repetition"


def test_token_cut_flag_beats_tests():
    task = task_by_id(_bank(), "fib")
    g = grade_submission(task, "```python\ndef fib(n):", finish_reason="length")
    assert g.correct == 0 and g.failure_class == "token_cut"


def test_crash_reported():
    task = task_by_id(_bank(), "fib")
    g = grade_submission(task, "```python\nimport nonexistent_module_xyz\n```")
    assert g.correct == 0 and g.failure_class == "crash"
