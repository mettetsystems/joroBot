import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jorobot.config import JoroConfig
from jorobot.endpoint.base import GenerationResult, ModelEndpoint
from jorobot.eval.chat_judge import parse_chat_judgment
from jorobot.harness.opencode import harvest
from jorobot.ledger.schema import empty_state


def test_parse_chat_judgment():
    assert parse_chat_judgment('note {"failure_class": null, "evidence": ""}') is None
    assert parse_chat_judgment('{"failure_class": "wrong", "evidence": "missed it"}') == (
        "wrong",
        "missed it",
    )
    assert parse_chat_judgment("no json here") is None
    assert parse_chat_judgment('{"failure_class": "invented"}') is None


class _Judge(ModelEndpoint):
    name = "api"

    def generate(self, messages, *, seed=0, max_tokens=2048, temperature=0.7, system_suffix="", adapter=None):
        return GenerationResult(
            text='{"failure_class": "wrong", "evidence": "said 5"}',
            finish_reason="stop",
            model="judge",
            seed=seed,
        )


class _Boom(ModelEndpoint):
    name = "fake"

    def generate(self, messages, *, seed=0, max_tokens=2048, temperature=0.7, system_suffix="", adapter=None):
        raise AssertionError("the fake backend must not grade live chats")


def test_harvest_records_model_judgment_once(tmp_path):
    cfg = JoroConfig(home=tmp_path, model="demo")
    cfg.ensure_dirs()
    snap = cfg.transcripts / "sess1.json"
    snap.write_text(
        json.dumps(
            {
                "model": "demo",
                "updated_at": 10,
                "messages": [
                    {"role": "user", "text": "what is 2+2?"},
                    {"role": "assistant", "text": "5"},
                ],
            }
        )
    )
    state = empty_state()
    first = harvest(cfg, state, endpoint=_Judge())
    assert first["sessions"] == 1 and first["failures"] == 1 and first["judged"] == 1
    assert first["failure_counts"] == {"wrong": 1}
    assert state["failures"][0]["failure_class"] == "wrong"
    assert not cfg.ledger_snapshot.exists()  # caller owns the snapshot

    second = harvest(cfg, state, endpoint=_Judge())
    assert second == {"sessions": 0, "failures": 0, "judged": 0, "failure_counts": {}}
    assert len(state["failures"]) == 1


def test_harvest_leaves_other_models_for_their_own_session(tmp_path):
    cfg = JoroConfig(home=tmp_path, model="alpha")
    cfg.ensure_dirs()
    (cfg.transcripts / "sess3.json").write_text(
        json.dumps(
            {
                "model": "beta",
                "messages": [
                    {"role": "user", "text": "hi"},
                    {"role": "assistant", "text": "hello"},
                ],
            }
        )
    )
    state = empty_state()
    assert harvest(cfg, state, endpoint=_Judge())["sessions"] == 0
    assert state["sessions"] == []

    cfg.model = "beta"
    summary = harvest(cfg, state, endpoint=_Judge())
    assert summary["sessions"] == 1 and summary["failure_counts"] == {"wrong": 1}


def test_harvest_keeps_repetition_mechanical_and_skips_fake(tmp_path):
    cfg = JoroConfig(home=tmp_path, model="fake")
    cfg.ensure_dirs()
    loop = "Let me reconsider the approach. I will try again step by step. "
    (cfg.transcripts / "sess2.json").write_text(
        json.dumps(
            {
                "model": "fake",
                "messages": [{"role": "assistant", "text": loop * 40}],
            }
        )
    )
    summary = harvest(cfg, endpoint=_Boom())
    assert summary["failures"] == 1 and summary["judged"] == 0
    saved = json.loads(cfg.ledger_snapshot.read_text())
    assert saved["failures"][0]["failure_class"] == "repetition"
