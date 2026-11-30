"""Harvest OpenChamber session snapshots (written by the joroBot plugin)
into the ledger.

The plugin snapshots every live session to data/transcripts/<sessionID>.json
on each model dispatch. Harvest converts new snapshots into SessionRecords
and FailureRecords. Repetition is detected by the mechanical classifier.
Other failure classes come from the model judge (the worker, asked with a
fixed seed) when the endpoint is a real model. The fake backend is skipped:
its replies are a calibrated demo, not a judgment of someone else's chat.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import JoroConfig
from ..eval.behaviors import detect_repetition
from ..ledger.schema import FailureRecord, SessionRecord
from ..ledger.store import append_event, load_state, new_id, save_state


def _snapshot_dir(cfg: JoroConfig) -> Path:
    return cfg.transcripts


def harvest(cfg: JoroConfig, state=None, endpoint=None) -> dict[str, int]:
    """Ingest plugin snapshots the ledger has not seen.

    A snapshot is skipped when ``oc_<filename>`` is already a session id, or
    when its ``model`` field is set and differs from ``cfg.model``. The
    second case leaves the file for that model's own idle session; ingesting
    it here would mark it known and the owning model would never propose
    from it.

    Pass the idle session's ``state`` so this mutation is the one
    ``run_idle_session`` saves. Called with no state, harvest loads and
    saves itself.

    Returns ``sessions``, ``failures``, ``judged``, and ``failure_counts``.
    ``failure_counts`` is what ``node_diagnose`` adds to the proposal. A
    malformed snapshot is skipped and retried next harvest.
    """
    cfg.ensure_dirs()
    owns_state = state is None
    if owns_state:
        state = load_state(cfg)
    known = {s["session_id"] for s in state["sessions"]}
    use_model = _judge_live_chats(cfg, endpoint)

    n_sessions = n_failures = n_judged = 0
    class_counts: dict[str, int] = {}
    for snap in sorted(_snapshot_dir(cfg).glob("*.json")):
        oc_id = f"oc_{snap.stem}"
        if oc_id in known:
            continue
        try:
            data = json.loads(snap.read_text())
        except (json.JSONDecodeError, OSError):
            continue  # snapshot mid-write; picked up next harvest

        # Leave another model's transcript for that model's idle session.
        # Harvesting it here would mark it known and it would never be proposed
        # for the model that actually produced it.
        snap_model = data.get("model") or ""
        if snap_model and snap_model != cfg.model:
            continue

        record: SessionRecord = {
            "session_id": oc_id,
            "model": data.get("model") or cfg.model,
            "created_at": _fmt(data.get("updated_at")),
            "transcript_path": str(snap),
            "task_ids": [],
        }
        state["sessions"].append(record)
        known.add(oc_id)
        n_sessions += 1

        last_user = ""
        for msg in data.get("messages", []):
            role = msg.get("role")
            text = msg.get("text", "") or ""
            if role == "user":
                last_user = text
                continue
            if role != "assistant" or not text:
                continue
            if detect_repetition(text):
                _add_failure(state, record, "repetition", text, "tail-repetition classifier on live chat answer")
                class_counts["repetition"] = class_counts.get("repetition", 0) + 1
                n_failures += 1
                continue
            if not use_model or n_judged >= cfg.chat_judge_limit:
                continue
            n_judged += 1
            try:
                from ..eval.chat_judge import judge_exchange

                verdict = judge_exchange(endpoint, last_user, text, seed=cfg.seed)
            except Exception:
                verdict = None
            if verdict is None:
                continue
            failure_class, evidence = verdict
            _add_failure(state, record, failure_class, text, evidence or "model judge on live chat answer")
            class_counts[failure_class] = class_counts.get(failure_class, 0) + 1
            n_failures += 1

    summary = {
        "sessions": n_sessions,
        "failures": n_failures,
        "judged": n_judged,
        "failure_counts": class_counts,
    }
    if n_sessions or n_failures:
        if owns_state:
            save_state(cfg, state)
        append_event(
            cfg,
            "harvest",
            {"sessions": n_sessions, "failures": n_failures, "judged": n_judged},
        )
    return summary


def _judge_live_chats(cfg: JoroConfig, endpoint) -> bool:
    if endpoint is None or not cfg.grade_live_chats:
        return False
    # The fake backend's text is the offline demo, not a grade of a chat.
    return getattr(endpoint, "name", "") != "fake"


def _add_failure(state, record: SessionRecord, failure_class: str, text: str, evidence: str) -> None:
    failure: FailureRecord = {
        "failure_id": new_id("fail"),
        "session_id": record["session_id"],
        "model": record["model"],
        "task_id": "chat",
        "failure_class": failure_class,
        "excerpt": text[-200:],
        "evidence": evidence,
    }
    state["failures"].append(failure)


def _fmt(ts: float | None) -> str:
    import time

    if not ts:
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ts))
