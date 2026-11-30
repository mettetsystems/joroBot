"""Turn a measured direction into a per-model LoRA, or refuse to.

``vectors`` picks the layer whose mean-difference between failing and passing
answers is largest. ``delta`` builds the rank-1 update and rejects frozen
modules and over-rank merges. ``adapter_io`` writes the directory layout the
local backend loads. The ledger stores the decision; this package stores the
weights.
"""

from .adapter_io import (
    adapter_dir,
    list_adapters,
    merge_factors,
    model_dir,
    save_delta_tensors,
    write_provenance,
)
from .delta import (
    DeltaCandidate,
    assert_editable_module,
    rank1_delta,
    rows_to_sparse_delta,
    svd_compress,
)
from .vectors import ContrastDirection, mean_diff_direction

__all__ = [
    "adapter_dir",
    "list_adapters",
    "merge_factors",
    "model_dir",
    "save_delta_tensors",
    "write_provenance",
    "DeltaCandidate",
    "assert_editable_module",
    "rank1_delta",
    "rows_to_sparse_delta",
    "svd_compress",
    "ContrastDirection",
    "mean_diff_direction",
]
