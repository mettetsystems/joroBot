"""Endpoint interface. Every backend speaks this protocol.

The hybrid design (user decision, 2026-11-29):
  - serving (chats)      -> any OpenAI-compatible API
  - idle-time diagnosis  -> local weights, because contrastive vector
                            extraction needs *hidden states* and *per-request
                            seeds*, which hosted APIs do not expose.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class UnsupportedCapability(NotImplementedError):
    """Raised when a backend cannot do something (e.g. hiddens over an API)."""


@dataclass
class GenerationResult:
    """One completion.

    ``finish_reason`` is ``"stop"``, ``"length"``, or ``"error"``. The grader
    treats ``"length"`` as a token-cut before it looks for code. ``seed`` is
    the seed the caller asked for, echoed so a log can show the pair.
    ``usage`` is whatever the backend counted; the fake backend reports word
    counts, the API backend forwards the server's usage object.
    """

    text: str
    finish_reason: str          # "stop" | "length" | "error"
    model: str
    seed: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


class ModelEndpoint(ABC):
    """What the idle loop is allowed to ask a model for.

    ``name`` is ``"fake"``, ``"api"``, or ``"local"``. Harvest uses it to
    skip chat grading on the fake backend. ``supports_hiddens`` and
    ``supports_adapters`` are capabilities, not hints: nodes check them
    before calling the optional methods. A backend that reports a capability
    it does not implement will fail the session instead of withdrawing.

    ``generate`` is the only required method. ``seed`` must change the sample
    and must be honored on both sides of a paired test. ``system_suffix`` is
    how a steering candidate is applied. ``adapter`` is a directory path
    returned by ``materialize_rank1``; API and fake backends raise if it is
    set. ``temperature <= 0`` means greedy on the local backend.
    """

    name: str = "endpoint"
    supports_hiddens: bool = False
    supports_adapters: bool = False

    @abstractmethod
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
        """One completion.

        ``system_suffix`` is appended to the system message, or inserted as
        one when the transcript has none. ``adapter`` is a LoRA directory;
        passing it on a backend with ``supports_adapters`` false raises
        ``UnsupportedCapability``.
        """

    def hidden_states(self, messages: list[dict[str, str]]) -> list[Any]:
        """Per-layer hidden states for one forward pass.

        Returns a list of arrays, one per transformer block, each
        ``(seq_len, d_model)``. Index 0 is the first block, not the embedding
        table. The local backend drops the embedding state so this index
        matches ``resolve_edit_target``.
        """
        raise UnsupportedCapability(
            f"{self.name}: hidden states require local weights. "
            "Vector extraction needs this; use a local backend for diagnosis."
        )

    def attach_adapter(self, adapter_path: str) -> None:
        """Pin a LoRA directory until the next ``attach_adapter`` or an overriding ``generate``.

        Empty ``adapter_path`` restores the serving adapter. The idle loop
        does not call this; it passes ``adapter=`` to ``generate`` for one call.
        """
        raise UnsupportedCapability(
            f"{self.name}: adapter hot-swap requires a local backend (PEFT)."
        )
