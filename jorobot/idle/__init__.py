"""One idle session: propose, test, and keep only what passes.

``session.run_idle_session`` loads the ledger, builds an endpoint, and runs
``nodes`` in order. ``judge.decide`` is the gate. ``scheduler`` checks the
heartbeat the plugin writes and skips the run when a chat is in progress.
"""

from .judge import Decision, decide
from .propose import STEERING_TEMPLATES, SteeringCandidate
from .scheduler import idle_seconds, record_activity, run_if_idle
from .session import run_idle_session

__all__ = [
    "Decision",
    "decide",
    "STEERING_TEMPLATES",
    "SteeringCandidate",
    "idle_seconds",
    "record_activity",
    "run_if_idle",
    "run_idle_session",
]
