"""Harness: practice-session capture for the idle loop.

Live OpenChamber chats are snapshotted by ``.opencode/plugins/jorobot`` and
folded into the ledger by ``harness/opencode.py``. This module records the
practice-task session the idle loop runs itself.
"""

from __future__ import annotations

import json
import time
import uuid

from ..config import JoroConfig
from ..eval.grader import Grade, grade_submission
from ..eval.tasks import Task
from ..ledger.schema import FailureRecord, SessionRecord
from ..ledger.store import new_id, transcript_path


def open_session(cfg: JoroConfig, model: str, task_ids: list[str]) -> SessionRecord:
    """Open the practice-task session the idle loop is about to grade."""
    rec: SessionRecord = {
        "session_id": f"sess_{uuid.uuid4().hex[:10]}",
        "model": model,
        "created_at": _now(),
        "transcript_path": "",
        "task_ids": task_ids,
    }
    rec["transcript_path"] = str(transcript_path(cfg, rec["session_id"]))
    return rec


def record_answer(
    cfg: JoroConfig,
    session: SessionRecord,
    task: Task,
    answer_text: str,
    finish_reason: str,
    grade: Grade | None = None,
) -> tuple[Grade, FailureRecord | None]:
    """Store one answer + its grade; return the failure record when it fails."""
    transcript_path(cfg, session["session_id"]).parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": time.time(),
        "task_id": task.task_id,
        "answer": answer_text,
        "finish_reason": finish_reason,
    }
    with transcript_path(cfg, session["session_id"]).open("a") as fh:
        fh.write(json.dumps(entry) + "\n")

    if grade is None:
        grade = grade_submission(task, answer_text, finish_reason=finish_reason)
    if grade.correct == 1:
        return grade, None
    failure: FailureRecord = {
        "failure_id": new_id("fail"),
        "session_id": session["session_id"],
        "model": session["model"],
        "task_id": task.task_id,
        "failure_class": grade.failure_class or "wrong",
        "excerpt": answer_text[-200:],
        "evidence": grade.detail,
    }
    return grade, failure


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
