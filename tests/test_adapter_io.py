import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from jorobot.config import JoroConfig
from jorobot.rewriter.adapter_io import (
    ensure_model_slot,
    list_adapters,
    load_factors_from,
    merge_factors,
    model_dirname,
    save_factors_to,
    write_provenance,
)


def test_model_dirname_keeps_one_directory_per_model():
    assert model_dirname("fake") == "fake"
    assert model_dirname("local:Qwen/Qwen2.5-0.5B") == "local-Qwen--Qwen2.5-0.5B"


def test_factor_roundtrip_and_rank_cap(tmp_path):
    cfg = JoroConfig(home=tmp_path, model="m")
    slot = ensure_model_slot(cfg, "org/demo")
    assert (slot / "model.json").exists()
    factors = {
        "model.layers.0.mlp.down_proj": (
            np.ones((1, 4), np.float32),
            np.ones((3, 1), np.float32),
        )
    }
    save_factors_to(slot / "serving", factors)
    loaded = load_factors_from(slot / "serving")
    assert set(loaded) == set(factors)
    assert np.allclose(loaded["model.layers.0.mlp.down_proj"][0], factors["model.layers.0.mlp.down_proj"][0])

    merged = merge_factors({}, factors, tol=1e-6, rank_max=4)
    assert merged["model.layers.0.mlp.down_proj"][0].shape[0] == 1

    eye = {"model.layers.0.mlp.down_proj": (np.eye(8, dtype=np.float32), np.eye(8, dtype=np.float32))}
    with pytest.raises(ValueError, match="rank"):
        merge_factors({}, eye, tol=1e-6, rank_max=2)

    write_provenance(cfg, "org/demo", "edit_1", spec={"kind": "rank1"}, paired={"delta": 1.0})
    found = list_adapters(cfg, "org/demo")
    assert len(found) == 1 and found[0]["status"] == "accepted"
    assert list_adapters(cfg, "other") == []
