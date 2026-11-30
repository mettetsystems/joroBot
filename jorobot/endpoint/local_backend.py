"""Local-weights backend: hidden states, seeded generation, LoRA hot-swap.

This is the diagnosis path of the hybrid design. Serving chats can stay on
any OpenAI-compatible API; contrast directions and adapter tests need the
weights. Dependencies (install with ``pip install -e '.[local]'``):

* torch — BSD-3
* transformers, peft, safetensors, accelerate — Apache-2.0

Generation calls ``torch.manual_seed`` before every call so a paired test
sees the same sample with and without an edit.
The default device is CPU because that is the setting where those seeds
actually reproduce. Set ``JOROBOT_DEVICE=cuda`` or ``mps`` to move the model;
treat GPU paired tests as approximate unless the kernels you hit are
deterministic.

Embeddings, norms, and ``lm_head`` are never edited (paper Sec. 2.3).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from ..rewriter.adapter_io import load_factors_from, merge_factors, write_peft_adapter
from ..rewriter.delta import assert_editable_module, rank1_delta, svd_compress
from .base import GenerationResult, ModelEndpoint

_PREFER = ("down_proj", "c_proj", "dense_4h_to_h")


class LocalBackend(ModelEndpoint):
    """transformers + PEFT backend. Weights load on the first call.

    The idle loop uses five methods:

    * ``generate`` — seeded completion. ``adapter`` is a trial directory and
      is loaded for that call only, then the serving adapter is restored.
    * ``hidden_states`` — one array per transformer block. Index 0 is block 0.
    * ``resolve_edit_target`` — a residual output projection at that block.
      Embeddings, norms, and ``lm_head`` are never returned.
    * ``materialize_rank1`` — write a trial adapter that is the serving LoRA
      plus ``W - alpha u u^T W``, and return the new factors alone.
    * ``activate_serving`` — replace ``store_dir/serving`` with the merged
      factors and load them. ``node_commit`` calls this only after the gate
      accepts.

    ``read_weight`` is the base matrix. ``read_effective_weight`` adds the
    serving factors, which is the matrix the next edit is computed against.
    """

    name = "local"
    supports_hiddens = True
    supports_adapters = True

    def __init__(
        self,
        model_id: str,
        device: str = "cpu",
        dtype: str = "float32",
        trust_remote_code: bool = False,
        store_dir: Path | None = None,
        rank_max: int = 16,
        svd_tol: float = 1e-3,
    ):
        self.model_id = model_id
        self.device = device
        self.dtype_name = dtype
        self.trust_remote_code = trust_remote_code
        self.store_dir = Path(store_dir) if store_dir is not None else None
        self.rank_max = rank_max
        self.svd_tol = svd_tol
        self._model = None
        self.tok = None
        self._serving_factors: dict = {}
        self._active_path: str | None = None

    @classmethod
    def from_components(
        cls,
        model,
        tokenizer,
        *,
        model_id: str = "local-test",
        device: str = "cpu",
        store_dir: Path | None = None,
        rank_max: int = 16,
        svd_tol: float = 1e-3,
    ) -> LocalBackend:
        """Bind an already-built model. Tests use this to avoid a hub download."""
        self = cls(
            model_id,
            device=device,
            store_dir=store_dir,
            rank_max=rank_max,
            svd_tol=svd_tol,
        )
        self._model = model.eval()
        self.tok = tokenizer
        if self.store_dir is not None:
            self._serving_factors = load_factors_from(self.store_dir / "serving")
        if self._serving_factors:
            self._install_peft(self.store_dir / "serving", self._serving_factors, keep_loaded=True)
        return self

    # -- loading ----------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "local backend needs torch, transformers, and peft "
                "(pip install -e '.[local]'; torch is BSD-3, the rest Apache-2.0)"
            ) from exc

        dtype = _torch_dtype(torch, self.dtype_name)
        device = self._resolve_device(torch)
        self.tok = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=self.trust_remote_code,
        )
        if getattr(self.tok, "pad_token_id", None) is None and getattr(self.tok, "eos_token", None):
            self.tok.pad_token = self.tok.eos_token
        kwargs = {"trust_remote_code": self.trust_remote_code, "low_cpu_mem_usage": True}
        try:
            model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=dtype, **kwargs)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=dtype, **kwargs)
        if dtype != "auto":
            model = model.to(device=device, dtype=dtype)
        else:
            model = model.to(device)
        self._model = model.eval()
        if self.store_dir is not None:
            self._serving_factors = load_factors_from(self.store_dir / "serving")
        if self._serving_factors:
            self._install_peft(self.store_dir / "serving", self._serving_factors, keep_loaded=True)

    def _resolve_device(self, torch):
        name = self.device or "cpu"
        if name == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        if name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("JOROBOT_DEVICE=cuda but CUDA is not available")
        mps = getattr(torch.backends, "mps", None)
        if name == "mps" and not (mps is not None and mps.is_available()):
            raise RuntimeError("JOROBOT_DEVICE=mps but MPS is not available")
        return torch.device(name)

    def _place(self, model):
        import torch

        device = self._resolve_device(torch)
        param = next(model.parameters(), None)
        if param is not None and param.device != device:
            model = model.to(device)
        return model

    # -- module inspection ------------------------------------------------

    def _inner(self):
        model = self._model
        try:
            from peft import PeftModel
        except ImportError:
            return model
        if isinstance(model, PeftModel):
            return model.get_base_model()
        return model

    def _unwrap(self):
        model = self._model
        try:
            from peft import PeftModel
        except ImportError:
            return model
        if isinstance(model, PeftModel):
            base = model.unload()
            self._model = model if base is None else base
        return self._model

    def _hidden_size(self) -> int:
        config = self._inner().config
        for attr in ("hidden_size", "n_embd", "d_model"):
            value = getattr(config, attr, None)
            if isinstance(value, int):
                return value
        raise RuntimeError(f"{self.model_id} config has no hidden size")

    def resolve_edit_target(self, layer: int) -> str:
        """A residual-stream output projection at ``layer``, never a frozen module.

        Hidden states from this backend are block outputs, so ``layer`` 0 is
        the first transformer block (``model.layers.0`` / ``transformer.h.0``),
        not the embedding table.
        """
        self._ensure_loaded()
        hidden = self._hidden_size()
        best: tuple[int, str] | None = None
        for name, module in self._inner().named_modules():
            if not _is_editable_linear(module):
                continue
            try:
                assert_editable_module(name)
            except ValueError:
                continue
            if _layer_index(name) != layer:
                continue
            if _out_features(module) != hidden:
                continue
            lowered = name.lower()
            score = 0
            if any(token in lowered for token in _PREFER):
                score += 10
            if "mlp" in lowered or "ffn" in lowered:
                score += 5
            if best is None or score > best[0]:
                best = (score, name)
        if best is None:
            raise ValueError(
                f"no residual output projection at layer {layer} with out_features={hidden}"
            )
        return best[1]

    def read_weight(self, name: str) -> np.ndarray:
        """Base weight as ``(out_features, in_features)`` float64. No adapter."""
        self._ensure_loaded()
        module_name = assert_editable_module(name)
        module = _require_module(self._inner(), module_name)
        weight = module.weight.detach().float().cpu().numpy()
        if type(module).__name__ == "Conv1D":
            weight = np.ascontiguousarray(weight.T)
        return weight

    def read_effective_weight(self, name: str) -> np.ndarray:
        """Base weight plus the serving adapter, the matrix the next edit sees."""
        module_name = assert_editable_module(name)
        weight = self.read_weight(module_name).astype(np.float64)
        if module_name in self._serving_factors:
            A, B = self._serving_factors[module_name]
            weight = weight + np.asarray(B, dtype=np.float64) @ np.asarray(A, dtype=np.float64)
        return weight

    # -- adapters ---------------------------------------------------------

    def materialize_rank1(
        self,
        module_name: str,
        direction,
        alpha: float,
        dest,
        rank_max: int | None = None,
        tol: float | None = None,
    ) -> dict:
        """Build ``W - alpha u u^T W``, compress it, and write a trial adapter.

        The trial adapter is the serving adapter plus this delta, which is
        what the paired test must generate with. Returned ``factors`` are the
        new delta only; the commit step merges those into serving.
        """
        self._ensure_loaded()
        module_name = assert_editable_module(module_name)
        rank_cap = self.rank_max if rank_max is None else rank_max
        tolerance = self.svd_tol if tol is None else tol
        weight = self.read_effective_weight(module_name)
        vector = np.asarray(direction, dtype=np.float64).reshape(-1)
        if vector.shape[0] != weight.shape[0]:
            raise ValueError(
                f"direction length {vector.shape[0]} != out_features {weight.shape[0]} of {module_name}"
            )
        delta = rank1_delta(weight, vector, float(alpha))
        rank, B, A, explained = svd_compress(delta, tol=tolerance, rank_max=rank_cap)
        if rank == 0:
            raise ValueError("rank-1 delta is numerically zero")
        factors = {module_name: (A.astype(np.float32), B.astype(np.float32))}
        combined = merge_factors(
            self._serving_factors,
            factors,
            tol=tolerance,
            rank_max=rank_cap,
        )
        trial = Path(dest) / "trial"
        if trial.exists():
            shutil.rmtree(trial)
        self._install_peft(trial, combined, keep_loaded=False)
        return {
            "path": str(trial),
            "factors": factors,
            "rank": int(rank),
            "explained": float(explained),
        }

    def activate_serving(self, factors: dict) -> None:
        """Replace the model's serving adapter with ``factors`` and load it."""
        self._ensure_loaded()
        if self.store_dir is None:
            raise RuntimeError("LocalBackend has no LoRA store directory")
        serving = self.store_dir / "serving"
        if not factors:
            self._serving_factors = {}
            self._model = self._unwrap()
            self._active_path = None
            if serving.exists():
                shutil.rmtree(serving)
            return
        self._install_peft(serving, factors, keep_loaded=True)

    def attach_adapter(self, adapter_path: str) -> None:
        """Pin an adapter for later ``generate`` calls. Empty path restores serving."""
        self._ensure_loaded()
        if not adapter_path:
            self._activate(None)
            return
        self._activate(adapter_path)

    def _install_peft(self, dest: Path, factors: dict, *, keep_loaded: bool) -> None:
        base = self._unwrap()
        self._active_path = None
        try:
            base = write_peft_adapter(base, factors, dest, base_model_name=self.model_id)
        except Exception:
            self._model = base.eval()
            self._restore_serving()
            raise
        self._model = base.eval()
        if keep_loaded:
            self._serving_factors = dict(factors)
            self._model = self._wrap(dest)
        else:
            self._restore_serving()

    def _wrap(self, path: Path):
        from peft import PeftModel

        base = self._unwrap()
        model = PeftModel.from_pretrained(base, str(path), is_trainable=False)
        model.eval()
        return self._place(model)

    def _restore_serving(self) -> None:
        serving = None if self.store_dir is None else self.store_dir / "serving"
        if self._serving_factors and serving is not None and (serving / "adapter_config.json").exists():
            self._model = self._wrap(serving)
        else:
            self._model = self._unwrap()
        self._active_path = None

    def _activate(self, path: str | None) -> None:
        """Load ``path``, or return to the serving adapter when ``path`` is empty.

        ``_active_path is None`` means the live model is already the serving
        adapter (or the bare base, when nothing has been accepted).
        """
        if path:
            if self._active_path == str(path):
                return
            self._model = self._wrap(Path(path))
            self._active_path = str(path)
            return
        if self._active_path is None:
            return
        self._restore_serving()

    # -- generation -------------------------------------------------------

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        seed: int = 0,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        system_suffix: str = "",
        adapter: str | None = None,
    ) -> GenerationResult:
        self._ensure_loaded()
        override = adapter is not None
        previous = self._active_path
        if override:
            self._activate(adapter)
        try:
            text, finish, usage = self._sample(
                messages,
                seed=seed,
                max_tokens=max_tokens,
                temperature=temperature,
                system_suffix=system_suffix,
            )
        finally:
            if override:
                self._activate(previous)
        return GenerationResult(
            text=text,
            finish_reason=finish,
            model=self.model_id,
            seed=seed,
            usage=usage,
        )

    def hidden_states(self, messages: list[dict[str, str]]) -> list:
        """One array per transformer block, shape ``(seq, hidden)``.

        The embedding output is dropped so layer 0 is the first block, which
        is the index :meth:`resolve_edit_target` edits.
        """
        self._ensure_loaded()
        import torch

        inputs = self._encode(messages, "")
        inputs = self._batch_to_device(inputs)
        with torch.no_grad():
            out = self._model(**inputs, output_hidden_states=True, use_cache=False)
        states = list(out.hidden_states)
        n_layers = getattr(self._inner().config, "num_hidden_layers", None) or getattr(
            self._inner().config, "n_layer", None
        )
        if n_layers and len(states) == n_layers + 1:
            states = states[1:]
        arrays = []
        for hidden in states:
            array = hidden.detach().float().cpu().numpy()
            if array.ndim == 3:
                array = array[0]
            arrays.append(array)
        return arrays

    def _sample(self, messages, *, seed: int, max_tokens: int, temperature: float, system_suffix: str):
        import torch

        inputs = self._batch_to_device(self._encode(messages, system_suffix))
        prompt_len = int(inputs["input_ids"].shape[-1])
        # torch.manual_seed before every call is the paired-test contract.
        # transformers 5 no longer accepts a Generator argument on generate().
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        do_sample = temperature > 0
        kwargs = {
            "max_new_tokens": max(1, int(max_tokens)),
            "do_sample": do_sample,
            "pad_token_id": self._pad_id(),
        }
        if do_sample:
            kwargs["temperature"] = max(float(temperature), 1e-5)
        with torch.no_grad():
            produced = self._model.generate(**inputs, **kwargs)
        new_tokens = produced[0, prompt_len:]
        text = self.tok.decode(new_tokens, skip_special_tokens=True)
        finish = "length" if int(new_tokens.shape[-1]) >= max(1, int(max_tokens)) else "stop"
        usage = {"prompt_tokens": prompt_len, "completion_tokens": int(new_tokens.shape[-1])}
        return text, finish, usage

    def _encode(self, messages: list[dict[str, str]], system_suffix: str):
        msgs = _with_system(messages, system_suffix)
        tokenizer = self.tok
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                encoded = tokenizer.apply_chat_template(
                    msgs,
                    return_tensors="pt",
                    add_generation_prompt=True,
                    return_dict=True,
                )
                if hasattr(encoded, "keys"):
                    return {key: encoded[key] for key in encoded}
            except Exception:
                pass
        text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs)
        encoded = tokenizer(text, return_tensors="pt")
        if hasattr(encoded, "keys"):
            return {key: encoded[key] for key in encoded}
        return encoded

    def _batch_to_device(self, inputs: dict):
        device = next(self._model.parameters()).device
        return {key: value.to(device) for key, value in inputs.items() if hasattr(value, "to")}

    def _pad_id(self) -> int:
        for owner in (self.tok, getattr(self._inner(), "config", None)):
            if owner is None:
                continue
            for attr in ("pad_token_id", "eos_token_id"):
                value = getattr(owner, attr, None)
                if isinstance(value, int):
                    return value
        return 0


def _torch_dtype(torch, name: str):
    table = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "auto": "auto",
    }
    if name not in table:
        raise RuntimeError(f"unknown JOROBOT_DTYPE {name!r} (float32, float16, bfloat16, auto)")
    return table[name]


def _with_system(messages: list[dict[str, str]], suffix: str) -> list[dict[str, str]]:
    out = [dict(message) for message in messages]
    if not suffix:
        return out
    if out and out[0].get("role") == "system":
        out[0]["content"] = f"{out[0]['content']}\n\n{suffix}"
    else:
        out.insert(0, {"role": "system", "content": suffix})
    return out


def _layer_index(name: str) -> int | None:
    parts = name.split(".")
    for index, part in enumerate(parts):
        if part in {"layers", "h", "blocks"} and index + 1 < len(parts) and parts[index + 1].isdigit():
            return int(parts[index + 1])
    return None


def _is_editable_linear(module) -> bool:
    kind = type(module).__name__
    if kind == "Conv1D":
        return True
    return hasattr(module, "in_features") and hasattr(module, "out_features")


def _out_features(module) -> int | None:
    if hasattr(module, "out_features"):
        return int(module.out_features)
    weight = getattr(module, "weight", None)
    if weight is None or getattr(weight, "ndim", 0) != 2:
        return None
    if type(module).__name__ == "Conv1D":
        return int(weight.shape[1])
    return int(weight.shape[0])


def _require_module(model, name: str):
    for module_name, module in model.named_modules():
        if module_name == name:
            return module
    raise ValueError(f"no module named {name}")
