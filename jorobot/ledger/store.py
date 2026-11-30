"""Persistence for the ledger: a JSON event log plus a state snapshot.

``state.json`` is the current lists (fast load). ``ledger.jsonl`` is the
append-only audit of decisions. Nodes mutate the in-memory snapshot; the
session saves it once at the end. ``append_event`` is the audit line and does
not update the snapshot.

Do not hand-edit ``state.json``. A writer that changes a list without an
event leaves the audit and the snapshot disagreeing. Swap this module for a
database later; the graph and the record types should not need to change.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..config import JoroConfig
from .schema import LedgerState, empty_state


def load_state(cfg: JoroConfig) -> LedgerState:
    """Return the snapshot, or ``empty_state()`` when the file is absent.

    Does not create directories and does not validate keys. A truncated file
    raises ``json.JSONDecodeError`` on purpose: hiding it would drop history.
    """
    snap = cfg.ledger_snapshot
    if not snap.exists():
        return empty_state()
    data = json.loads(snap.read_text())
    return data  # type: ignore[no-any-return]


def save_state(cfg: JoroConfig, state: LedgerState) -> None:
    """Overwrite ``state.json``. Caller must already have finished mutating ``state``."""
    cfg.ensure_dirs()
    cfg.ledger_snapshot.write_text(json.dumps(state, indent=2))


def append_event(cfg: JoroConfig, kind: str, payload: dict[str, Any]) -> None:
    """Append one JSON object to ``ledger.jsonl``.

    ``kind`` is a short name (``steering_decision``, ``edit_decision``,
    ``idle_session``, ``harvest``). ``payload`` must be JSON-serializable.
    This does not write ``state.json``.
    """
    cfg.ensure_dirs()
    event = {"ts": time.time(), "kind": kind, "payload": payload}
    with cfg.ledger_events.open("a") as fh:
        fh.write(json.dumps(event) + "\n")


def replay_events(cfg: JoroConfig, limit: int = 20) -> list[dict[str, Any]]:
    """Return the last ``limit`` audit events, oldest of that window first."""
    if not cfg.ledger_events.exists():
        return []
    lines = cfg.ledger_events.read_text().strip().splitlines()
    return [json.loads(ln) for ln in lines[-limit:]]


def new_id(prefix: str) -> str:
    """``prefix_<milliseconds hex>``.

    Two calls in the same millisecond share an id. Callers that allocate
    several ids in one tight loop should not assume uniqueness under load.
    """
    return f"{prefix}_{int(time.time() * 1000):x}"


def transcript_path(cfg: JoroConfig, session_id: str) -> Path:
    """Path of the practice-session JSONL file. Does not write it.

    The ``.json`` suffix is historical. Practice transcripts are one JSON
    object per line. Plugin snapshots are a single JSON object and use the
    OpenChamber session id as the filename. Harvest skips files that are not
    one JSON object, which is how these two writers share a directory.
    """
    cfg.ensure_dirs()
    return cfg.transcripts / f"{session_id}.json"
