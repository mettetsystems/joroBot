"""Typed records that make up ``data/state.json``.

The ledger is model-agnostic: it survives a model swap. LoRA files are
model-local (``jorobot/rewriter/adapter_io.py``). Everything a later session
needs in order to remember a failure, a diagnosis, a steering line, or why an
edit was withdrawn lives in these dictionaries.

The OpenChamber plugin reads only ``steering``: a line is injected when
``active`` is true and ``model`` equals the chat's model id or ``"global"``.
Renaming those keys requires the same edit in
``.opencode/plugins/jorobot/index.ts``.

Records are plain dicts so the snapshot stays JSON. Do not put numpy arrays
on them; contrast vectors belong in the LoRA directory as ``direction.npy``.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, TypedDict


class FailureClass(str, Enum):
    """Why an answer did not count as correct.

    Behavioral flags (``token_cut``, ``repetition``) are decided before unit
    tests. ``wrong``, ``crash``, and ``timeout`` come from the grader.
    Adding a value also requires a template in ``idle/propose.py`` or the
    class will be counted and then silently dropped at proposal time.
    """

    TOKEN_CUT = "token_cut"      # thinking still open at the token budget
    REPETITION = "repetition"    # degenerate tail repetition (paper: 549x loop)
    WRONG = "wrong"              # finished, but the graded answer is incorrect
    CRASH = "crash"              # submission raised during execution
    TIMEOUT = "timeout"          # submission exceeded the execution budget


class SessionRecord(TypedDict):
    """One chat or one practice run.

    Idle practice sessions use ids ``sess_<hex>`` and a JSONL transcript
    written by ``harness/capture.py``. Harvested OpenChamber chats use ids
    ``oc_<sessionID>`` and point at the plugin's JSON snapshot. Harvest
    treats an id as already ingested, so the prefix must stay unique.
    """

    session_id: str
    model: str
    created_at: str
    transcript_path: str          # pointer into data/transcripts/
    task_ids: list[str]


class FailureRecord(TypedDict):
    """One observed failure. Proposal reads ``failure_class``; the rest is evidence.

    ``task_id`` is ``"chat"`` for a harvested OpenChamber turn and a practice
    task id otherwise. ``excerpt`` is the tail of the answer, capped by the
    writer. ``evidence`` is the classifier or grader detail a person can read.
    """

    failure_id: str
    session_id: str
    model: str
    task_id: str
    failure_class: str            # FailureClass value
    excerpt: str                  # short verbatim slice of the answer
    evidence: str                 # classifier output / test output


class SteeringRecord(TypedDict):
    """A system-prompt line that was paired-tested.

    ``active`` is the only switch the plugin honors. Withdrawing sets it
    false and keeps the record, including ``paired``, so a later session can
    see the rejection. ``model`` is the id the line was validated on;
    ``"global"`` injects into every chat. ``paired`` is
    ``PairedResult.as_dict()`` and must stay JSON-serializable.
    """

    steering_id: str
    model: str                    # model name, or "global" for cross-model guidance
    text: str
    source: str                   # which diagnosis / session produced it
    paired: dict                  # PairedResult.as_dict() at acceptance time
    accepted_at: str | None
    active: bool


class EditRecord(TypedDict):
    """A proposed weight edit and the decision that was made about it.

    Status moves in one direction during a session:

    ``proposed`` → ``accepted`` or ``withdrawn`` or ``needs_local_backend``.

    ``needs_local_backend`` means the endpoint cannot hot-swap a LoRA, so the
    edit was not tested. ``paired`` is filled once a test ran. ``reason``
    includes the paired-test sentence and, when the model was asked, the
    judge note. The note does not choose the status.
    """

    edit_id: str
    model: str
    kind: str                     # "rank1" | "rowsparse"
    target_tensors: list[str]     # module name, e.g. model.layers.0.mlp.down_proj
    layer: int | None
    alpha: float | None
    direction_ref: str | None     # diagnosis id that produced the contrast vector
    paired: dict | None           # PairedResult at test time, when tested
    status: Literal["proposed", "accepted", "withdrawn", "needs_local_backend"]
    created_at: str
    decided_at: str | None
    reason: str                   # why accepted / withdrawn, plus any judge note


class DiagnosisRecord(TypedDict):
    """What one idle session concluded before it proposed anything.

    ``accuracy`` is the practice-bank score only. ``failure_counts`` also
    includes classes harvested from this model's prior chats, because those
    classes are allowed to propose a candidate. ``direction`` is the summary
    from ``ContrastDirection.as_dict()`` and does not contain the vector.
    """

    diagnosis_id: str
    session_id: str
    model: str
    created_at: str
    accuracy: float
    failure_counts: dict          # FailureClass value -> count
    summary: str                  # one paragraph printed by run_idle_session.py
    direction: dict | None        # vectors.ContrastDirection.as_dict(), if extracted


class LedgerState(TypedDict):
    """The whole snapshot. Every list is append-only across sessions.

    Nodes return the same dict after mutating it. ``save_state`` writes it
    verbatim, so values must be JSON-safe.
    """

    sessions: list[SessionRecord]
    failures: list[FailureRecord]
    diagnoses: list[DiagnosisRecord]
    steering: list[SteeringRecord]
    edits: list[EditRecord]


def empty_state() -> LedgerState:
    """A ledger with every list present and empty. Missing keys break nodes."""
    return {
        "sessions": [],
        "failures": [],
        "diagnoses": [],
        "steering": [],
        "edits": [],
    }
