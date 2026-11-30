"""Delta construction: turn a measured direction into a candidate edit.

Two edit kinds, both exactly LoRA-representable (paper Sec. 2.2 helper and
repair; see docs/ARCHITECTURE.md for the compression argument):

  rank1     W' = W - alpha * u (u^T W)          rank-1 outer product
  rowsparse W' rows replaced (e.g. outlier clipping)   rank <= #rows changed

The math (rank1_delta, svd_compress) is real. LocalBackend reads W and
adapter_io writes the PEFT adapter. Embeddings, norms, and lm_head are
refused here (paper Sec. 2.3) before any factor is stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class DeltaCandidate:
    """A proposed edit, not yet tested. Persists as an EditRecord once judged."""

    edit_id: str
    model: str
    kind: str                              # "rank1" | "rowsparse"
    target_tensors: list[str]
    layer: int | None = None
    alpha: float | None = None
    direction: np.ndarray | None = None    # for rank1 edits
    note: str = ""
    paired: dict | None = None             # filled by the paired test
    provenance: dict = field(default_factory=dict)

    def spec(self) -> dict:
        return {
            "edit_id": self.edit_id,
            "model": self.model,
            "kind": self.kind,
            "target_tensors": self.target_tensors,
            "layer": self.layer,
            "alpha": self.alpha,
            "note": self.note,
        }


# Paper Sec. 2.3: never edit embeddings, norms, or the output head, and never
# rescale a whole tensor. Callers that name a module pass through this gate.
_FROZEN_MODULE_TOKENS = ("embed", "lm_head", "norm")


def assert_editable_module(name: str) -> str:
    """Return the module name, or raise if the paper forbids editing it.

    Accepts either ``model.layers.0.mlp.down_proj`` or the parameter name
    with a ``.weight`` suffix. Matching is a substring check so
    ``input_layernorm`` and ``model.norm`` are frozen along with ``lm_head``.
    """
    module = name[:-7] if name.endswith(".weight") else name
    lowered = module.lower()
    if any(token in lowered for token in _FROZEN_MODULE_TOKENS):
        raise ValueError(
            f"refusing to edit {module}: embeddings, norms, and lm_head stay frozen"
        )
    return module


def rank1_delta(W: np.ndarray, u: np.ndarray, alpha: float) -> np.ndarray:
    """W - alpha * u u^T W — exactly the paper's session helper.

    Weaken by fraction ``alpha`` what matrix W writes along unit direction u.
    """
    u = u / np.linalg.norm(u)
    return -alpha * np.outer(u, u @ W)


def rows_to_sparse_delta(W: np.ndarray, rows: list[int], new_rows: np.ndarray) -> np.ndarray:
    """Row replacement as an additive delta (rank <= len(rows))."""
    dW = np.zeros_like(W)
    for i, r in enumerate(rows):
        dW[r, :] = new_rows[i, :] - W[r, :]
    return dW


def svd_compress(
    dW: np.ndarray,
    *,
    tol: float = 1e-3,
    rank_max: int = 16,
) -> tuple[int, np.ndarray, np.ndarray, float]:
    """Low-rank factorization dW ~= B @ A.

    Returns (r, B, A, explained_variance). Raises ValueError when the delta
    needs more than ``rank_max`` — the signal to fall back to storing the
    changed tensors instead of an adapter.
    """
    U, S, Vh = np.linalg.svd(dW, full_matrices=False)
    if S.size == 0 or S[0] == 0:
        return 0, np.zeros((dW.shape[0], 0)), np.zeros((0, dW.shape[1])), 1.0
    r = int((S > tol * S[0]).sum())
    if r == 0:
        return 0, np.zeros((dW.shape[0], 0)), np.zeros((0, dW.shape[1])), 1.0
    if r > rank_max:
        raise ValueError(
            f"delta needs rank {r} > rank_max {rank_max}; "
            "store changed tensors instead of a LoRA adapter"
        )
    explained = float((S[:r] ** 2).sum() / (S**2).sum())
    B = U[:, :r] * S[:r]          # (d_out, r)
    A = Vh[:r, :]                 # (r, d_in)
    return r, B, A, explained
