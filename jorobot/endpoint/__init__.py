"""How the idle loop talks to a model.

``get_endpoint`` is the only constructor callers should use. ``dry_run`` or
``model == "fake"`` returns ``FakeBackend`` and does not create a LoRA
directory. ``local:<hf-id>`` returns ``LocalBackend`` and creates
``data/lora_store/<model>/`` on first use. Any other model name returns
``ApiBackend`` and still creates that directory so a later local run for the
same id has a slot waiting. Hidden states and adapter hot-swap exist only on
the local backend.
"""

from .api_backend import ApiBackend
from .base import GenerationResult, ModelEndpoint, UnsupportedCapability
from .fake import FakeBackend
from .local_backend import LocalBackend

__all__ = [
    "ApiBackend",
    "FakeBackend",
    "LocalBackend",
    "ModelEndpoint",
    "GenerationResult",
    "UnsupportedCapability",
    "get_endpoint",
]


def get_endpoint(cfg, dry_run: bool = False) -> ModelEndpoint:
    """Factory implementing the hybrid decision:
    dry-run -> fake; 'local*' models -> LocalBackend; anything else -> API.

    A non-fake connection creates that model's LoRA directory on first use.
    The ledger stays where it is: one graph, one file, every model.
    """
    if dry_run or cfg.model == "fake":
        return FakeBackend(cfg.model)
    from ..rewriter.adapter_io import ensure_model_slot

    slot = ensure_model_slot(cfg, cfg.model)
    if cfg.model.startswith("local:"):
        return LocalBackend(
            cfg.model.split(":", 1)[1],
            device=cfg.device,
            dtype=cfg.dtype,
            trust_remote_code=cfg.trust_remote_code,
            store_dir=slot,
            rank_max=cfg.lora_rank_max,
            svd_tol=cfg.svd_tolerance,
        )
    return ApiBackend(cfg.api_base_url, cfg.api_key, cfg.model)
