import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from jorobot.config import JoroConfig
from jorobot.endpoint.base import GenerationResult, ModelEndpoint
from jorobot.eval.tasks import load_bank
from jorobot.idle.nodes import node_commit, node_propose, node_test
from jorobot.idle.session import run_idle_session
from jorobot.ledger.schema import empty_state
from jorobot.rewriter.adapter_io import list_adapters
from jorobot.rewriter.vectors import ContrastDirection


class ScriptedBackend(ModelEndpoint):
    """Adapter-capable stand-in. Helpful edits flip every task to its reference."""

    name = "scripted"
    supports_adapters = True
    supports_hiddens = False

    def __init__(self, helpful: bool, factors: dict | None = None):
        self.helpful = helpful
        self.factors = factors
        self.activated = None
        self.judge_calls = 0
        self.answers = {task.task_id: task.reference for task in load_bank()}

    def generate(
        self,
        messages,
        *,
        seed=0,
        max_tokens=2048,
        temperature=0.7,
        system_suffix="",
        adapter=None,
    ):
        blob = "\n".join(m.get("content", "") for m in messages)
        if "JOROBOT_JUDGE" in blob:
            self.judge_calls += 1
            return GenerationResult(
                text="REJECT this candidate",
                finish_reason="stop",
                model="scripted",
                seed=seed,
            )
        task_id = "unknown"
        for message in messages:
            first = (message.get("content") or "").splitlines()
            if first and first[0].startswith("TASK_ID:"):
                task_id = first[0].split(":", 1)[1].strip()
        if adapter and self.helpful:
            text = self.answers[task_id]
        else:
            text = "no code"
        return GenerationResult(text=text, finish_reason="stop", model="scripted", seed=seed)

    def resolve_edit_target(self, layer: int) -> str:
        return f"model.layers.{layer}.mlp.down_proj"

    def materialize_rank1(self, module_name, direction, alpha, dest, rank_max=16, tol=1e-3):
        factors = self.factors or {
            module_name: (np.ones((1, 4), np.float32), np.full((4, 1), 0.01, np.float32))
        }
        return {"path": str(Path(dest) / "trial"), "factors": factors, "rank": 1, "explained": 1.0}

    def activate_serving(self, factors):
        self.activated = factors


def _run(tmp_path, backend, *, rank_max=16):
    tasks = load_bank()[:2]
    cfg = JoroConfig(home=tmp_path, model="scripted-model", lora_rank_max=rank_max, svd_tolerance=1e-6)
    direction = ContrastDirection(
        layer=0,
        vector=np.ones(4) / 2,
        separation=1.0,
        label_fail="failing",
        label_ok="passing",
    )
    ctx = {
        "cfg": cfg,
        "endpoint": backend,
        "problems": tasks,
        "baseline": {task.task_id: 0 for task in tasks},
        "failure_counts": {},
        "diagnosis_id": "diag_test",
        "direction": direction,
        "session": {"session_id": "sess_test"},
        "diagnosis_summary": "test",
    }
    state = node_commit(node_test(node_propose(empty_state(), ctx), ctx), ctx)
    return cfg, state, ctx


def test_significant_edit_is_stored_even_if_the_judge_objects(tmp_path):
    backend = ScriptedBackend(helpful=True)
    cfg, state, ctx = _run(tmp_path, backend)
    edit = state["edits"][0]
    assert edit["status"] == "accepted"
    assert "REJECT" in edit["reason"]
    assert "judge note" in edit["reason"]
    assert backend.judge_calls == 1
    assert backend.activated
    assert len(list_adapters(cfg, cfg.model)) == 1
    assert ctx["accepted"] == []  # steering was not proposed; the edit is separate


def test_edit_without_improvement_is_withdrawn(tmp_path):
    backend = ScriptedBackend(helpful=False)
    _cfg, state, _ctx = _run(tmp_path, backend)
    edit = state["edits"][0]
    assert edit["status"] == "withdrawn"
    assert edit["paired"]["delta"] == 0
    assert backend.activated is None
    assert list_adapters(_cfg, _cfg.model) == []


def test_over_rank_merge_is_withdrawn_with_evidence(tmp_path):
    eye = {"model.layers.0.mlp.down_proj": (np.eye(8, dtype=np.float32), np.eye(8, dtype=np.float32))}
    backend = ScriptedBackend(helpful=True, factors=eye)
    _cfg, state, _ctx = _run(tmp_path, backend, rank_max=2)
    edit = state["edits"][0]
    assert edit["status"] == "withdrawn"
    assert "not stored" in edit["reason"]
    assert list_adapters(_cfg, _cfg.model) == []


def test_dry_run_still_accepts_steering_and_defers_weights(tmp_path):
    cfg = JoroConfig(home=tmp_path, model="fake")
    summary = run_idle_session(cfg, dry_run=True)
    assert summary["trace"] == ["ingest", "diagnose", "propose", "test", "commit"]
    assert {item["class"] for item in summary["accepted"]} == {"repetition", "token_cut", "wrong"}
    assert summary["withdrawn"] == []
    assert summary["edits"][0]["status"] == "needs_local_backend"
    assert all("judge note:" in item["reason"] for item in summary["accepted"])
    assert summary["direction_layer"] is not None
