"""Idle detection: run self-improvement sessions between chats.

The OpenChamber plugin writes ``data/last_activity.json`` on worker
dispatches and skips the ``jorobot-idle`` agent, so a scheduled run of
``run_if_idle`` can tell a quiet harness from one that is mid-chat.
"""

from __future__ import annotations

from ..config import JoroConfig
from .heartbeat import HEARTBEAT, idle_seconds, record_activity  # noqa: F401
from .session import run_idle_session


def run_if_idle(
    cfg: JoroConfig, *, idle_minutes: float = 15.0, dry_run: bool = False
) -> dict | None:
    """Run one idle session if the harness has been quiet long enough."""
    elapsed = idle_seconds(cfg)
    if elapsed is not None and elapsed < idle_minutes * 60:
        return None
    return run_idle_session(cfg, dry_run=dry_run)
