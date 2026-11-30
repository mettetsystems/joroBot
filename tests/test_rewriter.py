import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from jorobot.rewriter.delta import assert_editable_module, rank1_delta, svd_compress
from jorobot.rewriter.vectors import mean_diff_direction


def test_rank1_delta_weakens_direction():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(32, 16))
    u = rng.normal(size=32)
    u /= np.linalg.norm(u)
    dW = rank1_delta(W, u, alpha=0.5)
    # rank-1 by construction
    r, B, A, explained = svd_compress(dW, tol=1e-9, rank_max=4)
    assert r == 1
    assert explained > 0.999999
    # the direction's write is weakened by (1 - alpha)
    original = float(np.linalg.norm(u @ W))
    edited = float(np.linalg.norm(u @ (W + dW)))
    assert abs(edited - (1 - 0.5) * original) < 1e-9


def test_frozen_modules_are_refused():
    assert assert_editable_module("model.layers.0.mlp.down_proj.weight") == (
        "model.layers.0.mlp.down_proj"
    )
    for name in ("lm_head", "model.embed_tokens", "model.layers.0.input_layernorm"):
        with pytest.raises(ValueError, match="frozen"):
            assert_editable_module(name)


def test_svd_compress_rejects_high_rank():
    rng = np.random.default_rng(1)
    dW = rng.normal(size=(64, 64))  # full rank
    with pytest.raises(ValueError, match="rank"):
        svd_compress(dW, rank_max=16)


def test_mean_diff_direction_picks_separating_layer():
    rng = np.random.default_rng(2)
    d, seq, layers = 8, 4, 3
    shift = rng.normal(size=d) * 10  # strong fail-direction, layer 1 only

    def sample(with_shift):
        out = []
        for _l in range(layers):
            h = rng.normal(size=(seq, d))
            if with_shift and _l == 1:
                h = h + shift
            out.append(h)
        return out

    fail = [sample(True) for _ in range(3)]
    ok = [sample(False) for _ in range(3)]
    cd = mean_diff_direction(fail, ok, label_fail="failing", label_ok="passing")
    assert cd is not None
    assert cd.layer == 1
    # unit vector, aligned with the planted shift
    assert abs(np.linalg.norm(cd.vector) - 1.0) < 1e-9
    assert float(np.dot(cd.vector, shift / np.linalg.norm(shift))) > 0.99
