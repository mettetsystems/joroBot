"""Scoring. The paired test is the only accept/reject gate.

``grader`` runs a submission against a task's unit tests. ``behaviors``
flags token-cuts and tail repetition before those tests count. ``paired``
compares the same tasks and the same seeds with and without a candidate.
``chat_judge`` labels a live chat turn; that label can propose a candidate
and cannot accept one. ``tasks`` is the practice bank the gate scores.
"""

from .behaviors import classify_answer, detect_repetition, is_token_cut
from .grader import Grade, grade_submission
from .paired import PairedResult, paired_test
from .tasks import Task, load_bank, load_default_bank, task_by_id

__all__ = [
    "classify_answer",
    "detect_repetition",
    "is_token_cut",
    "Grade",
    "grade_submission",
    "PairedResult",
    "paired_test",
    "Task",
    "load_bank",
    "load_default_bank",
    "task_by_id",
]
