"""LoRA store I/O: one directory per model, one folder per accepted edit.

The ledger is shared across models. Each model gets its own directory under
``data/lora_store/<model>/``. Accepted rank-1 deltas are stored as numpy
factors (the audit copy) and, when torch and peft are installed, as a real
PEFT adapter the local backend can hot-swap.

Layout::

    data/lora_store/<model>/model.json
    data/lora_store/<model>/serving/delta_factors.npz
    data/lora_store/<model>/serving/adapter_config.json
    data/lora_store/<model>/serving/adapter_model.safetensors
    data/lora_store/<model>/<edit_id>/provenance.json
    data/lora_store/<model>/<edit_id>/direction.npy
    data/lora_store/<model>/<edit_id>/delta_factors.npz
    data/lora_store/<model>/<edit_id>/trial/   # adapter used for the paired test

PEFT (Apache-2.0) applies ``scaling * B @ A`` with ``scaling = lora_alpha / r``.
Factors are written with ``lora_alpha == r`` so the scaling is 1 and the
adapter equals the compressed delta.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from ..config import JoroConfig
from .delta import svd_compress


def model_dirname(model: str) -> str:
    """Filesystem-safe model key. The ledger still stores the raw model id."""
    return model.replace("\\", "--").replace("/", "--").replace(":", "-")


def model_dir(cfg: JoroConfig, model: str) -> Path:
    return cfg.lora_store / model_dirname(model)


def serving_dir(cfg: JoroConfig, model: str) -> Path:
    return model_dir(cfg, model) / "serving"


def ensure_model_slot(cfg: JoroConfig, model: str) -> Path:
    """Create the per-model LoRA directory the first time a model is connected.

    The directory starts as a manifest only. Adapter weights appear when an
    edit passes the paired test. The ledger file is not touched: every model
    shares it.
    """
    cfg.ensure_dirs()
    directory = model_dir(cfg, model)
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "model.json"
    if not marker.exists():
        marker.write_text(
            json.dumps(
                {
                    "model": model,
                    "created_at": time.time(),
                    "ledger": "shared",
                    "weights": "per-model",
                },
                indent=2,
            )
        )
    return directory


def adapter_dir(cfg: JoroConfig, model: str, edit_id: str) -> Path:
    """``data/lora_store/<model>/<edit_id>/`` — one directory per edit."""
    directory = model_dir(cfg, model) / edit_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_provenance(
    cfg: JoroConfig,
    model: str,
    edit_id: str,
    *,
    spec: dict,
    paired: dict | None,
    direction: np.ndarray | None = None,
) -> Path:
    """Every accepted edit carries its evidence. Rollback reads this file."""
    directory = adapter_dir(cfg, model, edit_id)
    payload = {
        "edit_id": edit_id,
        "model": model,
        "created_at": time.time(),
        "status": "accepted",
        "spec": spec,
        "paired": paired,
    }
    if direction is not None:
        np.save(directory / "direction.npy", np.asarray(direction))
    out = directory / "provenance.json"
    out.write_text(json.dumps(payload, indent=2))
    return out


def save_factors_to(
    directory: Path,
    deltas: dict[str, tuple[np.ndarray, np.ndarray]],
) -> Path:
    """Write ``{module: (A, B)}`` into ``directory/delta_factors.npz``."""
    directory.mkdir(parents=True, exist_ok=True)
    flat: dict[str, np.ndarray] = {}
    for name, (A, B) in deltas.items():
        safe = name.replace(".", "__")
        flat[f"{safe}__A"] = np.asarray(A)
        flat[f"{safe}__B"] = np.asarray(B)
    out = directory / "delta_factors.npz"
    np.savez(out, **flat)
    return out


def load_factors_from(directory: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Inverse of :func:`save_factors_to`. Missing files are an empty adapter."""
    path = directory / "delta_factors.npz"
    if not path.exists():
        return {}
    grouped: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path) as data:
        for key in data.files:
            if key.endswith("__A"):
                grouped.setdefault(key[:-3], {})["A"] = np.array(data[key])
            elif key.endswith("__B"):
                grouped.setdefault(key[:-3], {})["B"] = np.array(data[key])
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for safe, pair in grouped.items():
        if "A" in pair and "B" in pair:
            out[safe.replace("__", ".")] = (pair["A"], pair["B"])
    return out


def save_delta_tensors(
    cfg: JoroConfig,
    model: str,
    edit_id: str,
    deltas: dict[str, tuple[np.ndarray, np.ndarray]],
) -> Path:
    """Audit copy of one edit's factors, next to its provenance."""
    return save_factors_to(adapter_dir(cfg, model, edit_id), deltas)


def merge_factors(
    left: dict[str, tuple[np.ndarray, np.ndarray]],
    right: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    tol: float,
    rank_max: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Sum two adapters module-wise and compress back under ``rank_max``.

    Sessions stack additively. If the sum needs more rank than
    ``lora_rank_max``, this raises and the caller withdraws the edit instead
    of storing a dense tensor rescale.
    """
    merged: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in sorted(set(left) | set(right)):
        parts: list[np.ndarray] = []
        for source in (left, right):
            if name not in source:
                continue
            A, B = source[name]
            A64 = np.asarray(A, dtype=np.float64)
            B64 = np.asarray(B, dtype=np.float64)
            parts.append(B64 @ A64)
        delta = parts[0] if len(parts) == 1 else parts[0] + parts[1]
        rank, B, A, _explained = svd_compress(delta, tol=tol, rank_max=rank_max)
        if rank == 0:
            continue
        merged[name] = (A.astype(np.float32), B.astype(np.float32))
    return merged


def list_adapters(cfg: JoroConfig, model: str) -> list[dict]:
    """Accepted edits for a model, newest directory name first."""
    base = model_dir(cfg, model)
    if not base.exists():
        return []
    out = []
    for directory in sorted(base.iterdir(), reverse=True):
        if not directory.is_dir() or directory.name in {"serving", "trial"}:
            continue
        provenance = directory / "provenance.json"
        if provenance.exists():
            out.append(json.loads(provenance.read_text()))
    return out


def write_peft_adapter(model, factors: dict[str, tuple[np.ndarray, np.ndarray]], dest: Path, *, base_model_name: str):
    """Inject ``factors`` into ``model`` as a LoRA and save it under ``dest``.

    Returns the unwrapped base module. ``factors`` map a full module name
    (``model.layers.0.mlp.down_proj``) to ``(A, B)`` with ``dW = B @ A``,
    ``A`` shaped ``(r, in)`` and ``B`` shaped ``(out, r)``.
    """
    if not factors:
        raise ValueError("no LoRA factors to write")
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:  # pragma: no cover - exercised when the extra is absent
        raise RuntimeError(
            "writing a PEFT adapter needs torch and peft (pip install -e '.[local]')"
        ) from exc

    padded, rank = _pad_factors(factors)
    dest = Path(dest)
    staging = dest.parent / f"{dest.name}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        lora_dropout=0.0,
        bias="none",
        target_modules=sorted(padded),
        task_type="CAUSAL_LM",
    )
    peft_model = None
    try:
        peft_model = get_peft_model(model, config)
        matched = _assign_lora_weights(peft_model, padded)
        missing = set(padded) - matched
        if missing:
            wrapped = [name for name, module in peft_model.named_modules() if hasattr(module, "lora_A")]
            raise ValueError(f"PEFT did not attach {sorted(missing)}; wrapped {wrapped}")
        _remember_base_model(peft_model, base_model_name)
        peft_model.save_pretrained(staging)
    except Exception:
        if peft_model is not None:
            _safe_unload(peft_model)
        shutil.rmtree(staging, ignore_errors=True)
        raise
    base = _safe_unload(peft_model)
    dest.mkdir(parents=True, exist_ok=True)
    for stale in dest.glob("adapter_*"):
        if stale.is_file():
            stale.unlink()
    for item in staging.iterdir():
        shutil.move(str(item), dest / item.name)
    shutil.rmtree(staging, ignore_errors=True)
    return base


def _remember_base_model(peft_model, base_model_name: str) -> None:
    """Record a real checkpoint id. Synthetic names make PEFT query the Hub."""
    if not base_model_name or not hasattr(peft_model, "peft_config"):
        return
    if "/" not in base_model_name and not Path(base_model_name).exists():
        return
    for peft_config in peft_model.peft_config.values():
        if not getattr(peft_config, "base_model_name_or_path", None):
            peft_config.base_model_name_or_path = base_model_name


def _pad_factors(
    factors: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
    """Pad every factor to the same rank so one LoraConfig can hold them.

    Zero singular directions do not change ``B @ A``.
    """
    rank = max(int(np.asarray(A).shape[0]) for A, _B in factors.values())
    padded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, (A, B) in factors.items():
        A32 = np.asarray(A, dtype=np.float32)
        B32 = np.asarray(B, dtype=np.float32)
        if A32.ndim != 2 or B32.ndim != 2 or A32.shape[0] != B32.shape[1]:
            raise ValueError(f"{name}: expected A (r, in) and B (out, r), got {A32.shape} {B32.shape}")
        if A32.shape[0] == rank:
            padded[name] = (A32, B32)
            continue
        A_pad = np.zeros((rank, A32.shape[1]), np.float32)
        B_pad = np.zeros((B32.shape[0], rank), np.float32)
        A_pad[: A32.shape[0]] = A32
        B_pad[:, : A32.shape[0]] = B32
        padded[name] = (A_pad, B_pad)
    return padded, rank


def _assign_lora_weights(peft_model, factors: dict[str, tuple[np.ndarray, np.ndarray]]) -> set[str]:
    import torch

    matched: set[str] = set()
    for name, module in peft_model.named_modules():
        if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
            continue
        key = _match_factor_key(name, factors)
        if key is None or key in matched:
            continue
        A, B = factors[key]
        a_weight = module.lora_A["default"].weight
        b_weight = module.lora_B["default"].weight
        if tuple(a_weight.shape) != tuple(A.shape) or tuple(b_weight.shape) != tuple(B.shape):
            raise ValueError(
                f"{key}: PEFT slots A{tuple(a_weight.shape)} B{tuple(b_weight.shape)} "
                f"!= factors A{A.shape} B{B.shape}"
            )
        with torch.no_grad():
            a_weight.copy_(torch.as_tensor(A, dtype=a_weight.dtype, device=a_weight.device))
            b_weight.copy_(torch.as_tensor(B, dtype=b_weight.dtype, device=b_weight.device))
        matched.add(key)
    return matched


def _match_factor_key(peft_name: str, factors: dict) -> str | None:
    if peft_name in factors:
        return peft_name
    prefix = "base_model.model."
    stripped = peft_name[len(prefix) :] if peft_name.startswith(prefix) else peft_name
    if stripped in factors:
        return stripped
    best: str | None = None
    for key in factors:
        if stripped == key or stripped.endswith("." + key) or peft_name.endswith("." + key):
            if best is None or len(key) > len(best):
                best = key
    return best


def _safe_unload(peft_model):
    unload = getattr(peft_model, "unload", None)
    if unload is None:
        return peft_model
    base = unload()
    return peft_model if base is None else base
