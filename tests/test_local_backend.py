import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from jorobot.endpoint.local_backend import LocalBackend
from jorobot.rewriter.adapter_io import save_factors_to
from jorobot.rewriter.delta import rank1_delta


class _Tok:
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, return_tensors=None):
        ids = [((ord(ch) % 63) + 1) for ch in text[:16]] or [1]
        tensor = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}

    def decode(self, ids, skip_special_tokens=True):
        values = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return "".join(chr(int(i) % 26 + 97) for i in values)


def _llama():
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=0,
        pad_token_id=0,
    )
    return LlamaForCausalLM(config).eval(), config


def test_local_backend_seeds_hiddens_and_lora(tmp_path):
    model, config = _llama()
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    backend = LocalBackend.from_components(model, _Tok(), model_id="tiny", store_dir=tmp_path)

    greedy = backend.generate([{"role": "user", "content": "hello"}], seed=1, max_tokens=4, temperature=0.0)
    again = backend.generate([{"role": "user", "content": "hello"}], seed=1, max_tokens=4, temperature=0.0)
    sampled = backend.generate([{"role": "user", "content": "hello"}], seed=2, max_tokens=4, temperature=0.8)
    sampled_again = backend.generate(
        [{"role": "user", "content": "hello"}], seed=2, max_tokens=4, temperature=0.8
    )
    assert greedy.text == again.text
    assert sampled.text == sampled_again.text

    hidden = backend.hidden_states([{"role": "user", "content": "hello"}])
    assert len(hidden) == 2 and hidden[0].shape[1] == 32

    target = backend.resolve_edit_target(0)
    assert target == "model.layers.0.mlp.down_proj"
    assert backend.resolve_edit_target(1) == "model.layers.1.mlp.down_proj"

    weight = backend.read_weight(target)
    direction = np.zeros(weight.shape[0])
    direction[0] = 1.0
    info = backend.materialize_rank1(target, direction, 0.5, tmp_path / "edit")
    A, B = info["factors"][target]
    assert info["rank"] == 1
    assert np.allclose(np.asarray(B) @ np.asarray(A), rank1_delta(weight, direction, 0.5), atol=1e-5)
    assert np.allclose(backend.read_weight(target), weight, atol=1e-6)

    with pytest.raises(ValueError, match="frozen"):
        backend.materialize_rank1("lm_head", direction, 0.5, tmp_path / "nope")

    backend.activate_serving(info["factors"])
    effective = backend.read_effective_weight(target)
    assert np.allclose(effective, weight + rank1_delta(weight, direction, 0.5), atol=1e-5)

    lora = next(
        module
        for name, module in backend._model.named_modules()
        if hasattr(module, "lora_A") and name.endswith(target)
    )
    probe = torch.randn(1, 2, lora.in_features)
    with torch.no_grad():
        actual = lora(probe)
        base = torch.nn.functional.linear(probe, lora.base_layer.weight, lora.base_layer.bias)
        delta = torch.tensor(np.asarray(B) @ np.asarray(A), dtype=probe.dtype)
        expected = base + torch.nn.functional.linear(probe, delta)
    assert torch.allclose(actual, expected, atol=1e-5)

    save_factors_to(tmp_path / "serving", info["factors"])
    fresh = LlamaForCausalLM(config).eval()
    fresh.load_state_dict(state)
    reloaded = LocalBackend.from_components(fresh, _Tok(), model_id="tiny", store_dir=tmp_path)
    assert np.allclose(reloaded.read_effective_weight(target), effective, atol=1e-5)
