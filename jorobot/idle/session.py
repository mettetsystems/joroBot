"""One idle-time self-improvement session, end to end.

``run_idle_session`` is the function ``scripts/run_idle_session.py`` and
``scheduler.run_if_idle`` call. It loads the ledger, builds the endpoint,
runs ``NODE_ORDER``, and saves the snapshot once. Nodes that need to persist
mid-loop (harvest audit events, accepted LoRA files) do that themselves;
they must not ``save_state``, or the final save would be racing a second copy.

The returned dict is what the script prints. Keys:

``backend``          endpoint.name
``trace``            node names in order
``langgraph``        whether the langgraph package imported
``diagnosis``        the diagnosis summary paragraph
``direction_layer``  int or None
``harvest``          counts from ``harness.opencode.harvest``
``accepted``         steering lines the gate kept
``withdrawn``        steering lines the gate rejected
``edits``            weight-edit id, status, and reason
``finished_at``      UTC timestamp
"""

from __future__ import annotations

import time
from typing import Any

from ..config import JoroConfig
from ..endpoint import get_endpoint
from ..eval.tasks import load_bank
from ..ledger.state import run_pipeline
from ..ledger.store import load_state, save_state
from .heartbeat import record_activity
from .nodes import node_commit, node_diagnose, node_ingest, node_propose, node_test

NODE_ORDER = ["ingest", "diagnose", "propose", "test", "commit"]
NODES = {
    "ingest": node_ingest,
    "diagnose": node_diagnose,
    "propose": node_propose,
    "test": node_test,
    "commit": node_commit,
}


def run_idle_session(cfg: JoroConfig, *, dry_run: bool = False) -> dict[str, Any]:
    """Assess prior chats and the practice bank, then keep what passes.

    ``dry_run=True`` forces ``FakeBackend`` even when ``JOROBOT_MODEL`` is
    set, and does not create a LoRA directory. A real weight session uses
    ``JOROBOT_MODEL=local:<hf-id>`` and ``dry_run=False``.
    """
    cfg.ensure_dirs()
    endpoint = get_endpoint(cfg, dry_run=dry_run)
    tasks = load_bank()
    state = load_state(cfg)

    ctx: dict[str, Any] = {"cfg": cfg, "endpoint": endpoint, "tasks": tasks}
    result = run_pipeline(state, NODES, NODE_ORDER, ctx)
    save_state(cfg, result.state)
    record_activity(cfg)

    return {
        "backend": endpoint.name,
        "trace": result.trace,
        "langgraph": _langgraph_active(),
        "diagnosis": ctx.get("diagnosis_summary", ""),
        "direction_layer": (ctx.get("direction").layer if ctx.get("direction") else None),
        "harvest": ctx.get("harvest", {}),
        "accepted": ctx.get("accepted", []),
        "withdrawn": ctx.get("withdrawn", []),
        "edits": [
            {"edit_id": e["edit_id"], "status": e["status"], "note": e["reason"]}
            for e in ctx.get("delta_candidates", [])
        ],
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
    }


def _langgraph_active() -> bool:
    try:
        from ..ledger.state import HAVE_LANGGRAPH

        return HAVE_LANGGRAPH
    except Exception:
        return False
