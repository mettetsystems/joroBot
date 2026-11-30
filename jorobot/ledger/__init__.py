"""Shared memory and the idle-session runner.

``schema`` is the shape of ``data/state.json``. ``store`` reads and writes
that file plus ``data/ledger.jsonl``. ``state.run_pipeline`` executes the
five idle nodes. LangGraph is optional; the node functions are the contract,
the library is the runner.

The OpenChamber plugin reads this snapshot directly. Renaming a steering
field here requires the same rename in ``.opencode/plugins/jorobot/index.ts``.
"""

from .schema import FailureClass, LedgerState, empty_state
from .state import HAVE_LANGGRAPH, run_pipeline
from .store import append_event, load_state, new_id, replay_events, save_state

__all__ = [
    "FailureClass",
    "LedgerState",
    "empty_state",
    "run_pipeline",
    "HAVE_LANGGRAPH",
    "load_state",
    "save_state",
    "append_event",
    "replay_events",
    "new_id",
]
