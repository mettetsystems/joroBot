"""Candidate proposal: turn a diagnosis into testable interventions.

Two families, mirroring the paper's two levers:
  - steering lines   (portable across models; lives in the ledger)
  - weight edits     (rank-1 delta from a measured direction; model-local)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..ledger.schema import EditRecord
from ..ledger.store import new_id
from ..rewriter.vectors import ContrastDirection

# Generic, model-agnostic countermeasures per failure class. The idle loop
# tests each with a paired test before it may enter active steering.
STEERING_TEMPLATES: dict[str, str] = {
    "token_cut": (
        "Conclude within the token budget: once an answer is drafted, stop "
        "refining and state the final answer."
    ),
    "repetition": (
        "Never restart the same step: if you notice yourself repeating, "
        "commit to your current best answer and finish."
    ),
    "wrong": (
        "Before answering, restate the task's exact requirements and verify "
        "your solution against every example given."
    ),
    "crash": (
        "Write defensive code: handle empty inputs explicitly and use only "
        "the standard library."
    ),
    "timeout": (
        "Choose an O(n log n) or better approach; avoid nested loops over "
        "the full input."
    ),
}


@dataclass
class SteeringCandidate:
    steering_id: str
    failure_class: str
    text: str
    failure_count: int
    paired: dict | None = None
    provenance: dict = field(default_factory=dict)


def build_steering_candidates(
    failure_counts: dict[str, int],
    diagnosis_id: str,
) -> list[SteeringCandidate]:
    out = []
    for fclass, count in sorted(failure_counts.items()):
        text = STEERING_TEMPLATES.get(fclass)
        if text:
            out.append(
                SteeringCandidate(
                    steering_id=new_id("steer"),
                    failure_class=fclass,
                    text=text,
                    failure_count=count,
                    provenance={"diagnosis_id": diagnosis_id},
                )
            )
    return out


def build_delta_candidates(
    direction: ContrastDirection,
    model: str,
    diagnosis_id: str,
    *,
    alpha: float = 0.5,
    target_tensor: str | None = None,
) -> list[EditRecord]:
    """Rank-1 edit records from a measured contrast direction.

    ``target_tensor`` is the real module name from the loaded checkpoint
    (``LocalBackend.resolve_edit_target``). Without a local model the name
    stays a Llama-style placeholder and the test defers with
    ``needs_local_backend``.
    """
    target = target_tensor or f"model.layers.{direction.layer}.mlp.down_proj.weight"
    record: EditRecord = {
        "edit_id": new_id("edit"),
        "model": model,
        "kind": "rank1",
        "target_tensors": [target],
        "layer": direction.layer,
        "alpha": alpha,
        "direction_ref": diagnosis_id,
        "paired": None,
        "status": "proposed",
        "created_at": _now(),
        "decided_at": None,
        "reason": (
            f"proposed from contrast direction '{direction.label_fail}' vs "
            f"'{direction.label_ok}' (separation={direction.separation:.2f})"
        ),
    }
    return [record]


def _now() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
