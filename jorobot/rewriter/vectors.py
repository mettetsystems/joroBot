"""Contrastive vector extraction — the rewriter's measurement instrument.

The paper's winning move: compute a *mean-difference direction* between
hidden states from paired behavioral populations (fail vs. success, same
problems, same seeds), then find the layer with maximal separation.

The math here is real. What is stubbed upstream: obtaining genuine hidden
states (LocalBackend.hidden_states). The FakeBackend provides deterministic
pseudo-hiddens so this code is exercised end-to-end in dry-runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ContrastDirection:
    """One unit direction u in residual-stream space, with its evidence."""

    layer: int
    vector: np.ndarray                    # unit norm
    separation: float                     # ||mean_diff||, the score that picked this layer
    label_fail: str                       # e.g. "token_cut"
    label_ok: str                         # e.g. "finished"
    provenance: dict = field(default_factory=dict)   # task ids, seeds, counts

    def as_dict(self) -> dict:
        return {
            "layer": self.layer,
            "separation": round(self.separation, 4),
            "label_fail": self.label_fail,
            "label_ok": self.label_ok,
            "provenance": self.provenance,
            # vector itself is stored in the LoRA store alongside the edit,
            # not in the ledger (it is a d_model float array)
        }


def mean_diff_direction(
    hiddens_fail: list[np.ndarray],
    hiddens_ok: list[np.ndarray],
    *,
    label_fail: str = "fail",
    label_ok: str = "ok",
    provenance: dict | None = None,
) -> ContrastDirection | None:
    """Pick the layer whose mean-difference is largest; return its unit vector.

    ``hiddens_fail`` / ``hiddens_ok``: list (per sample) of lists (per layer)
    of (seq_len, d_model) arrays. Samples are mean-pooled over sequence
    positions first — one vector per sample per layer, the paper's
    ``diff_vec = length_mean - finished_mean`` generalized to k samples.
    """
    fail_pooled = [_pool(h) for h in hiddens_fail]   # list of (layers, d)
    ok_pooled = [_pool(h) for h in hiddens_ok]
    if not fail_pooled or not ok_pooled:
        return None

    fail_arr = np.stack(fail_pooled)                 # (n_fail, layers, d)
    ok_arr = np.stack(ok_pooled)
    n_layers = fail_arr.shape[1]

    best: ContrastDirection | None = None
    for layer in range(n_layers):
        diff = fail_arr[:, layer, :].mean(axis=0) - ok_arr[:, layer, :].mean(axis=0)
        norm = float(np.linalg.norm(diff))
        if norm < 1e-9:
            continue
        if best is None or norm > best.separation:
            best = ContrastDirection(
                layer=layer,
                vector=diff / norm,
                separation=norm,
                label_fail=label_fail,
                label_ok=label_ok,
                provenance=provenance or {},
            )
    return best


def _pool(sample: list[np.ndarray]) -> np.ndarray:
    """(layers, d): mean over sequence positions for every layer."""
    return np.stack([h.mean(axis=0) for h in sample])
