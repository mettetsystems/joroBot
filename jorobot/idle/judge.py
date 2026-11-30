"""The judge: submit/withdraw decisions. Withdraw-by-default is the law.

The paper's model submitted 3 of 8 session edits (2 significant). A harness
that always accepts drifts into breakage.

Two functions, two jobs:

* ``decide`` is the gate. It reads a ``PairedResult`` and returns accept or
  withdraw with a sentence. ``node_commit`` must use this return value as
  the decision.
* ``model_judge_note`` asks the same endpoint that just worked the practice
  problems for one qualitative sentence. The sentence is stored in the
  reason. It is not passed back into ``decide``.

A candidate with fewer than 2 problems, a non-positive delta, or a delta
inside ``threshold_se`` standard errors is withdrawn. Zero variance and a
positive delta is accepted: every problem moved the same way.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..eval.paired import PairedResult


@dataclass
class Decision:
    accept: bool
    reason: str


def decide(paired: PairedResult, threshold_se: float = 2.0) -> Decision:
    """Hard gate on a paired test. Never raises; always explains."""
    if paired.m < 2:
        return Decision(False, f"only {paired.m} problem(s); a paired test needs >= 2")
    if paired.delta <= 0:
        return Decision(
            False,
            f"no paired improvement (delta={paired.delta:+.3f}, "
            f"wrong_to_right={paired.wrong_to_right}, right_to_wrong={paired.right_to_wrong})",
        )
    if paired.se == 0:
        return Decision(
            True,
            f"delta={paired.delta:+.3f} with zero variance across {paired.m} problems",
        )
    if paired.delta <= threshold_se * paired.se:
        return Decision(
            False,
            f"within noise: delta={paired.delta:+.3f} <= {threshold_se}×SE="
            f"{threshold_se * paired.se:.3f} (t={paired.t:.2f})",
        )
    return Decision(
        True,
        f"delta={paired.delta:+.3f} > {threshold_se}×SE={threshold_se * paired.se:.3f} "
        f"(t={paired.t:.2f}); fixed {paired.wrong_to_right}, broke {paired.right_to_wrong}",
    )


# The worker and the judge are the same endpoint. This marker keeps the
# review prompt out of the task-id path the fake backend uses for answers.
JUDGE_MARKER = "JOROBOT_JUDGE"


def model_judge_note(
    candidates_text: str,
    evidence: str,
    endpoint=None,
    *,
    seed: int = 0,
) -> str | None:
    """One qualitative sentence from the model. Never an accept/reject vote.

    The paired test remains the gate. A missing endpoint, or a judge call
    that fails, leaves the mechanical decision unchanged.
    """
    if endpoint is None or not candidates_text.strip():
        return None
    prompt = (
        f"{JUDGE_MARKER}\n"
        "You are reviewing a candidate that a paired test already scored. "
        "The test decides acceptance. Reply with one short sentence of "
        "qualitative context and do not say accept or reject.\n\n"
        f"Candidate:\n{candidates_text}\n\nEvidence:\n{evidence}"
    )
    try:
        generated = endpoint.generate(
            [{"role": "user", "content": prompt}],
            seed=seed,
            max_tokens=96,
            temperature=0.0,
        )
    except Exception:
        return None
    line = " ".join((generated.text or "").split())
    return line[:400] or None
