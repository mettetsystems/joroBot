"""OpenAI-compatible chat backend, the serving path.

Uses the stdlib ``urllib`` client against ``{base_url}/chat/completions``.
The request sends ``seed``, ``temperature``, and ``max_tokens``. There are
no hidden states and no adapter hot-swap: a call with ``adapter`` set raises
``UnsupportedCapability``. Idle sessions that need a contrast direction or a
LoRA test belong on ``LocalBackend``.
"""

from __future__ import annotations

import json
import urllib.request

from .base import GenerationResult, ModelEndpoint


class ApiBackend(ModelEndpoint):
    name = "api"
    supports_hiddens = False
    supports_adapters = False

    def __init__(self, base_url: str, api_key: str = "", model: str = ""):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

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
        if adapter is not None:
            raise self.UnsupportedCapability(
                "api backend cannot attach LoRA adapters; serve the merged "
                "model or use the local backend."
            )
        if system_suffix:
            messages = _append_system(messages, system_suffix)
        body = {
            "model": self.model,
            "messages": messages,
            "seed": seed,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        data = _post(
            f"{self.base_url}/chat/completions",
            body,
            {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {},
        )
        choice = data["choices"][0]
        return GenerationResult(
            text=choice["message"]["content"] or "",
            finish_reason=choice.get("finish_reason", "stop"),
            model=data.get("model", self.model),
            seed=seed,
            usage=data.get("usage", {}) or {},
        )


def _append_system(messages: list[dict[str, str]], suffix: str) -> list[dict[str, str]]:
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        out[0]["content"] = f"{out[0]['content']}\n\n{suffix}"
    else:
        out.insert(0, {"role": "system", "content": suffix})
    return out


def _post(url: str, body: dict, headers: dict[str, str]) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())  # type: ignore[no-any-return]
