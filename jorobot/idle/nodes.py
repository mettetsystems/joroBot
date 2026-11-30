"""The five idle-time nodes: ingest → diagnose → propose → test → commit.

Each node is ``(LedgerState, ctx) -> LedgerState``. ``session.py`` lists them
in ``NODE_ORDER``; ``ledger.state.run_pipeline`` calls them. A node may
mutate ``state`` and ``ctx`` and must return ``state``.

``ctx`` is process-local scratch. It is not written to ``state.json``.
Numpy vectors and the endpoint object live here. The keys each node reads
and writes are listed on that function. Adding a key is safe; renaming one
requires every later node that reads it.

Do not import torch at module level. Dry-run and API sessions import this
file without the ``local`` extra. Weight math is reached through the endpoint.

Seeds: every ``generate`` in ingest and test passes ``cfg.seed``. A path
that cannot take a seed cannot be added to the paired test.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from ..config import JoroConfig
from ..endpoint.base import ModelEndpoint
from ..eval.grader import grade_submission
from ..eval.paired import paired_test
from ..eval.tasks import Task
from ..harness.capture import open_session, record_answer
from ..ledger.schema import DiagnosisRecord, LedgerState
from ..ledger.store import append_event, new_id
from ..rewriter.vectors import mean_diff_direction
from .propose import SteeringCandidate, build_delta_candidates, build_steering_candidates


def _user_msg(task: Task) -> list[dict[str, str]]:
    return [{"role": "user", "content": task.prompt}]


# --------------------------------------------------------------------------
# 1. INGEST — answer the practice problems, grade, classify failures
# --------------------------------------------------------------------------

def node_ingest(state: LedgerState, ctx: dict[str, Any]) -> LedgerState:
    """Worker step. Harvest chats, then answer and grade the practice bank.

    Reads ``ctx["cfg"]``, ``ctx["endpoint"]``, ``ctx["tasks"]``.
    Writes ``ctx["problems"]``, ``ctx["harvest"]``, ``ctx["session"]``,
    ``ctx["baseline"]`` (task id → 0/1), ``ctx["baseline_results"]``,
    ``ctx["fresh_failures"]``.
    Appends one practice session and its failures onto ``state``.

    Harvest receives this same ``state`` so chat records survive the save at
    the end of the session. A harvest error is stored on ``ctx["harvest"]``
    and does not abort the practice run.
    """
    cfg: JoroConfig = ctx["cfg"]
    endpoint: ModelEndpoint = ctx["endpoint"]
    problems: list[Task] = ctx.get("problems", ctx["tasks"])[: cfg.practice_task_count]
    ctx["problems"] = problems

    # Real chat sessions first (OpenChamber plugin snapshots). Harvest mutates
    # this state so the snapshot at the end of the session keeps the chats;
    # a separate save here would be overwritten. Non-fatal when the plugin
    # has not written anything yet.
    try:
        from ..harness.opencode import harvest

        ctx["harvest"] = harvest(cfg, state, endpoint=endpoint)
    except Exception as exc:  # pragma: no cover - defensive
        ctx["harvest"] = {"sessions": 0, "failures": 0, "error": str(exc)}

    session = open_session(cfg, cfg.model, [t.task_id for t in problems])
    baseline: dict[str, int] = {}
    baseline_results: dict[str, dict] = {}
    failures = []
    for task in problems:
        gen = endpoint.generate(
            _user_msg(task), seed=cfg.seed, max_tokens=cfg.max_new_tokens
        )
        grade, failure = record_answer(cfg, session, task, gen.text, gen.finish_reason)
        baseline[task.task_id] = grade.correct
        baseline_results[task.task_id] = {"text": gen.text, "finish_reason": gen.finish_reason}
        if failure is not None:
            failures.append(failure)
            state["failures"].append(failure)

    state["sessions"].append(session)
    ctx.update(
        session=session,
        baseline=baseline,
        baseline_results=baseline_results,
        fresh_failures=failures,
    )
    return state


# --------------------------------------------------------------------------
# 2. DIAGNOSE — aggregate failures; extract a contrast direction if hiddens
# --------------------------------------------------------------------------

def node_diagnose(state: LedgerState, ctx: dict[str, Any]) -> LedgerState:
    """Summarize failures and, when the endpoint can, measure a contrast direction.

    Reads ``ctx["fresh_failures"]``, ``ctx["baseline"]``, ``ctx["problems"]``,
    ``ctx["harvest"]``, ``ctx["session"]``.
    Writes ``ctx["diagnosis_id"]``, ``ctx["failure_counts"]``,
    ``ctx["diagnosis_summary"]``, and ``ctx["direction"]`` when a separating
    layer exists.
    Appends one ``DiagnosisRecord``.

    ``failure_counts`` adds harvested chat classes for this model on top of
    the practice failures. Accuracy in the summary is the practice bank only.
    The direction's vector stays on the ``ContrastDirection`` in ``ctx``;
    the ledger record stores the summary fields.
    """
    cfg: JoroConfig = ctx["cfg"]
    endpoint: ModelEndpoint = ctx["endpoint"]
    failures = ctx["fresh_failures"]
    baseline = ctx["baseline"]
    problems: list[Task] = ctx["problems"]

    counts = Counter(f["failure_class"] for f in failures)
    # Prior chats have no unit test, so they propose candidates only. The
    # practice bank is still what the paired test scores.
    harvested = Counter((ctx.get("harvest") or {}).get("failure_counts") or {})
    proposal_counts = counts + harvested
    accuracy = sum(baseline.values()) / max(len(baseline), 1)

    diagnosis_id = new_id("diag")
    summary = (
        f"accuracy {accuracy:.0%} on {len(problems)} practice problems; "
        + (
            ", ".join(f"{k} x{v}" for k, v in sorted(counts.items()))
            if counts
            else "no failures observed"
        )
    )
    if harvested:
        summary += "; prior chats " + ", ".join(
            f"{k} x{v}" for k, v in sorted(harvested.items())
        )

    direction = None
    if endpoint.supports_hiddens and failures:
        fail_tasks = [t for t in problems if baseline[t.task_id] == 0]
        ok_tasks = [t for t in problems if baseline[t.task_id] == 1]
        if fail_tasks and ok_tasks:
            hiddens_fail = [endpoint.hidden_states(_user_msg(t)) for t in fail_tasks]
            hiddens_ok = [endpoint.hidden_states(_user_msg(t)) for t in ok_tasks]
            direction = mean_diff_direction(
                hiddens_fail,
                hiddens_ok,
                label_fail="failing",
                label_ok="passing",
                provenance={
                    "fail_tasks": [t.task_id for t in fail_tasks],
                    "ok_tasks": [t.task_id for t in ok_tasks],
                    "seed": cfg.seed,
                },
            )
            if direction is not None:
                ctx["direction"] = direction
                summary += (
                    f"; contrast direction found at layer {direction.layer} "
                    f"(separation {direction.separation:.2f})"
                )
        else:
            summary += "; no paired populations for contrast extraction"

    record: DiagnosisRecord = {
        "diagnosis_id": diagnosis_id,
        "session_id": ctx["session"]["session_id"],
        "model": cfg.model,
        "created_at": _now(),
        "accuracy": accuracy,
        "failure_counts": dict(proposal_counts),
        "summary": summary,
        "direction": direction.as_dict() if direction else None,
    }
    state["diagnoses"].append(record)
    ctx.update(
        diagnosis_id=diagnosis_id,
        failure_counts=dict(proposal_counts),
        diagnosis_summary=summary,
    )
    return state


# --------------------------------------------------------------------------
# 3. PROPOSE — steering lines for observed failure classes + rank-1 deltas
# --------------------------------------------------------------------------

def node_propose(state: LedgerState, ctx: dict[str, Any]) -> LedgerState:
    """Turn the diagnosis into candidates. Nothing here is accepted.

    Reads ``ctx["failure_counts"]``, ``ctx["diagnosis_id"]``, ``ctx["direction"]``.
    Writes ``ctx["steering_candidates"]`` and ``ctx["delta_candidates"]``.
    Appends edit records onto ``state``.

    One steering line per failure class that has a template. One rank-1 edit
    when a direction was measured. A local endpoint resolves the real module
    name; if that resolution fails the edit is stored as ``withdrawn`` and
    later nodes skip it. Fake and API endpoints keep a placeholder tensor
    name and defer the test.
    """
    cfg: JoroConfig = ctx["cfg"]
    candidates = build_steering_candidates(ctx["failure_counts"], ctx["diagnosis_id"])
    ctx["steering_candidates"] = candidates

    ctx["delta_candidates"] = []
    direction = ctx.get("direction")
    if direction is None:
        return state

    endpoint = ctx["endpoint"]
    target = None
    if endpoint.supports_adapters and hasattr(endpoint, "resolve_edit_target"):
        try:
            target = endpoint.resolve_edit_target(direction.layer)
        except ValueError as exc:
            record = _empty_edit(cfg.model, direction.layer, ctx["diagnosis_id"])
            record["status"] = "withdrawn"
            record["reason"] = str(exc)
            state["edits"].append(record)
            ctx["delta_candidates"] = [record]
            return state

    edits = build_delta_candidates(
        direction,
        cfg.model,
        ctx["diagnosis_id"],
        target_tensor=target,
    )
    for edit in edits:
        state["edits"].append(edit)
    ctx["delta_candidates"] = edits
    return state


# --------------------------------------------------------------------------
# 4. TEST — the paired test (paper Eq. 3): same problems, same seeds
# --------------------------------------------------------------------------

def node_test(state: LedgerState, ctx: dict[str, Any]) -> LedgerState:
    """Paired test. Same problems, same ``cfg.seed``, with and without the candidate.

    Reads ``ctx["problems"]``, ``ctx["baseline"]``, ``ctx["steering_candidates"]``,
    ``ctx["delta_candidates"]``, ``ctx["direction"]``.
    Writes ``ctx["test_results"]`` keyed by steering id, and for a tested
    weight edit ``ctx["edit_results"]`` plus ``ctx["edit_factors"]``.

    Steering is a ``system_suffix``. A weight edit is a trial adapter from
    ``endpoint.materialize_rank1`` passed as ``generate(..., adapter=)``.
    Practice grades here are not recorded as new session failures.
    An endpoint without adapters sets the edit to ``needs_local_backend``
    and does not call the model for it. This function does not accept or
    withdraw a tested candidate; ``node_commit`` does.
    """
    cfg: JoroConfig = ctx["cfg"]
    endpoint: ModelEndpoint = ctx["endpoint"]
    problems: list[Task] = ctx["problems"]
    grades_base = [[ctx["baseline"][t.task_id]] for t in problems]

    test_results: dict[str, Any] = {}
    for cand in ctx.get("steering_candidates", []):
        grades_edit = []
        for task in problems:
            gen = endpoint.generate(
                _user_msg(task),
                seed=cfg.seed,
                max_tokens=cfg.max_new_tokens,
                system_suffix=cand.text,
            )
            # practice evaluations are NOT recorded as session failures
            grade = grade_submission(task, gen.text, finish_reason=gen.finish_reason)
            grades_edit.append([grade.correct])
        result = paired_test(grades_base, grades_edit)
        cand.paired = result.as_dict()
        test_results[cand.steering_id] = result

    for edit in ctx.get("delta_candidates", []):
        if edit.get("status") == "withdrawn":
            continue
        if not endpoint.supports_adapters or not hasattr(endpoint, "materialize_rank1"):
            _update_edit(
                state,
                edit["edit_id"],
                status="needs_local_backend",
                reason=(
                    "paired-testing a weight edit requires adapter hot-swap; "
                    "run idle sessions against the local backend (hybrid design)"
                ),
            )
            continue
        direction = ctx.get("direction")
        if direction is None:
            _update_edit(state, edit["edit_id"], status="withdrawn", reason="no contrast direction to apply")
            continue
        try:
            from ..rewriter.adapter_io import adapter_dir

            info = endpoint.materialize_rank1(
                edit["target_tensors"][0],
                direction.vector,
                edit["alpha"] if edit["alpha"] is not None else 0.5,
                adapter_dir(cfg, cfg.model, edit["edit_id"]),
                rank_max=cfg.lora_rank_max,
                tol=cfg.svd_tolerance,
            )
        except ValueError as exc:
            _update_edit(state, edit["edit_id"], status="withdrawn", reason=str(exc))
            continue
        grades_edit = []
        for task in problems:
            gen = endpoint.generate(
                _user_msg(task),
                seed=cfg.seed,
                max_tokens=cfg.max_new_tokens,
                adapter=info["path"],
            )
            grade = grade_submission(task, gen.text, finish_reason=gen.finish_reason)
            grades_edit.append([grade.correct])
        result = paired_test(grades_base, grades_edit)
        _update_edit(state, edit["edit_id"], paired=result.as_dict())
        ctx.setdefault("edit_results", {})[edit["edit_id"]] = result
        ctx.setdefault("edit_factors", {})[edit["edit_id"]] = {
            "factors": info["factors"],
            "rank": int(info["rank"]),
            "explained": float(info["explained"]),
        }

    ctx["test_results"] = test_results
    return state


# --------------------------------------------------------------------------
# 5. COMMIT — the judge decides; the ledger records everything
# --------------------------------------------------------------------------

def node_commit(state: LedgerState, ctx: dict[str, Any]) -> LedgerState:
    """Apply ``judge.decide`` and persist the outcome. The model note is commentary.

    Reads ``ctx["test_results"]``, ``ctx["edit_results"]``, ``ctx["edit_factors"]``,
    ``ctx["steering_candidates"]``, ``ctx["delta_candidates"]``, ``ctx["direction"]``.
    Writes ``ctx["accepted"]`` and ``ctx["withdrawn"]`` (steering only).
    Appends steering records, updates edit status, and appends audit events.

    An accepted edit is merged into the model's serving adapter. A merge that
    exceeds ``lora_rank_max`` withdraws the edit after the paired test said
    yes; the reason says it was not stored. Edits that were never tested
    (``needs_local_backend``, or withdrawn during propose/test) are timestamped
    and left at that status.
    """
    from .judge import decide, model_judge_note

    cfg: JoroConfig = ctx["cfg"]
    endpoint = ctx["endpoint"]
    accepted, withdrawn = [], []

    for cand in ctx.get("steering_candidates", []):
        result = ctx["test_results"][cand.steering_id]
        decision = decide(result, cfg.significance_threshold_se)
        # The note is commentary. ``decision.accept`` is the paired test.
        note = model_judge_note(cand.text, decision.reason, endpoint, seed=cfg.seed)
        reason = decision.reason + (f"; judge note: {note}" if note else "")
        record = {
            "steering_id": cand.steering_id,
            "model": cfg.model,
            "text": cand.text,
            "source": ctx["diagnosis_id"],
            "paired": result.as_dict(),
            "accepted_at": _now() if decision.accept else None,
            "active": decision.accept,
        }
        if not decision.accept:
            record["paired"]["withdrawn_reason"] = reason
        state["steering"].append(record)
        entry = {"id": cand.steering_id, "class": cand.failure_class, "reason": reason}
        (accepted if decision.accept else withdrawn).append(entry)
        append_event(cfg, "steering_decision", {"accepted": decision.accept, **entry})

    for edit in ctx.get("delta_candidates", []):
        result = ctx.get("edit_results", {}).get(edit["edit_id"])
        if result is None:
            _update_edit(state, edit["edit_id"], decided_at=_now())
            append_event(
                cfg,
                "edit_decision",
                {"edit_id": edit["edit_id"], "status": edit["status"], "reason": edit["reason"]},
            )
            continue
        decision = decide(result, cfg.significance_threshold_se)
        note = model_judge_note(
            f"{edit['kind']} {edit['target_tensors']} alpha={edit['alpha']}",
            decision.reason,
            endpoint,
            seed=cfg.seed,
        )
        reason = decision.reason + (f"; judge note: {note}" if note else "")
        if decision.accept:
            try:
                _commit_edit(cfg, endpoint, edit, result, ctx)
            except ValueError as exc:
                decision = type(decision)(False, f"{reason}; not stored: {exc}")
                reason = decision.reason
        if not decision.accept:
            _update_edit(
                state,
                edit["edit_id"],
                status="withdrawn",
                reason=reason,
                paired=result.as_dict(),
                decided_at=_now(),
            )
        else:
            _update_edit(
                state,
                edit["edit_id"],
                status="accepted",
                reason=reason,
                paired=result.as_dict(),
                decided_at=_now(),
            )
        append_event(
            cfg,
            "edit_decision",
            {"edit_id": edit["edit_id"], "status": edit["status"], "reason": edit["reason"]},
        )

    append_event(
        cfg,
        "idle_session",
        {
            "session_id": ctx["session"]["session_id"],
            "diagnosis": ctx["diagnosis_summary"],
            "accepted": [e["id"] for e in accepted],
            "withdrawn": [e["id"] for e in withdrawn],
        },
    )
    ctx["accepted"] = accepted
    ctx["withdrawn"] = withdrawn
    return state


def _empty_edit(model: str, layer: int, diagnosis_id: str) -> dict:
    return {
        "edit_id": new_id("edit"),
        "model": model,
        "kind": "rank1",
        "target_tensors": [],
        "layer": layer,
        "alpha": None,
        "direction_ref": diagnosis_id,
        "paired": None,
        "status": "proposed",
        "created_at": _now(),
        "decided_at": None,
        "reason": "",
    }


def _commit_edit(cfg: JoroConfig, endpoint, edit: dict, result, ctx: dict[str, Any]) -> None:
    """Merge an accepted delta into the model's serving adapter.

    Numpy factors land first. The local backend then rewrites the PEFT
    adapter from those same factors. A failed rewrite rolls the numpy
    serving copy back so the next session does not load an edit the
    process refused to activate.
    """
    from ..rewriter.adapter_io import (
        load_factors_from,
        merge_factors,
        save_delta_tensors,
        save_factors_to,
        serving_dir,
        write_provenance,
    )

    info = ctx["edit_factors"][edit["edit_id"]]
    factors = info["factors"]
    destination = serving_dir(cfg, cfg.model)
    previous = load_factors_from(destination)
    merged = merge_factors(
        previous,
        factors,
        tol=cfg.svd_tolerance,
        rank_max=cfg.lora_rank_max,
    )
    save_factors_to(destination, merged)
    try:
        if hasattr(endpoint, "activate_serving"):
            endpoint.activate_serving(merged)
    except Exception:
        if previous:
            save_factors_to(destination, previous)
        else:
            npz = destination / "delta_factors.npz"
            if npz.exists():
                npz.unlink()
        raise
    direction = ctx.get("direction")
    write_provenance(
        cfg,
        cfg.model,
        edit["edit_id"],
        spec={
            "kind": edit["kind"],
            "target_tensors": list(edit["target_tensors"]),
            "layer": edit["layer"],
            "alpha": edit["alpha"],
            "rank": int(info["rank"]),
            "explained": float(info["explained"]),
        },
        paired=result.as_dict(),
        direction=None if direction is None else direction.vector,
    )
    save_delta_tensors(cfg, cfg.model, edit["edit_id"], factors)


def _update_edit(state: LedgerState, edit_id: str, **fields: Any) -> None:
    for e in state["edits"]:
        if e["edit_id"] == edit_id:
            e.update(fields)
            return


def _now() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
