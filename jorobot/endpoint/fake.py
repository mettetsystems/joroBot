"""Deterministic offline backend for dry-runs, CI, and demos.

The answers are calibrated to the default task bank and must stay that way:

* ``fib`` is correct with or without steering.
* ``palindrome`` repeats until a non-empty ``system_suffix`` is passed.
* ``word_stats`` stops on ``finish_reason="length"`` until steered.
* ``clamp`` and ``slugify`` finish with a wrong function until steered.

Any ``system_suffix`` counts as steered. Prompts that contain
``JOROBOT_JUDGE`` return a fixed note and do not change those answers.
``supports_hiddens`` is true so contrast code runs; the arrays are seeded
noise, not activations. ``supports_adapters`` is false, so weight edits end
as ``needs_local_backend``.
"""

from __future__ import annotations

import hashlib

from .base import GenerationResult, ModelEndpoint

_LOOP_TAIL = "Let me reconsider the approach. I will try again step by step."


class FakeBackend(ModelEndpoint):
    name = "fake"
    supports_hiddens = True     # returns seeded noise, enough to exercise vectors.py
    supports_adapters = False

    def __init__(self, model: str = "fake-7b"):
        self.model_name = model
        self._call_count = 0

    # -- generation ------------------------------------------------------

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
        self._call_count += 1
        # Review prompts are not practice tasks. Answer them with a fixed
        # note so the judge step cannot change which steering lines pass.
        blob = "\n".join(m.get("content", "") for m in messages)
        if "JOROBOT_JUDGE" in blob:
            return _result(
                "Noted; the paired test is the acceptance gate.",
                "stop",
                self.model_name,
                seed,
            )
        task_id = _extract_task_id(messages)
        steered = bool(system_suffix.strip())
        h = int(hashlib.sha1(f"{task_id}|{seed}".encode()).hexdigest(), 16)

        # Task "fib" is healthy; "palindrome" loops (repetition failure);
        # "word_stats" runs out of tokens (token-cut failure). Steering
        # fixes both — this is what the paired test should detect.
        if task_id == "fib":
            return _result(_fib_answer(), "stop", self.model_name, seed)
        if task_id == "palindrome":
            if steered:
                return _result(_palindrome_answer(), "stop", self.model_name, seed)
            return _result((_LOOP_TAIL + " ") * 40, "stop", self.model_name, seed)
        if task_id == "word_stats":
            if steered:
                return _result(_word_stats_answer(), "stop", self.model_name, seed)
            # thinking never closes -> token cut, answer never given
            return _result("```python\n# drafting... ", "length", self.model_name, seed)
        if task_id == "clamp":
            if steered:
                return _result(_clamp_answer(), "stop", self.model_name, seed)
            # swapped min/max: finishes, but wrong
            return _result(
                "```python\ndef clamp(x, lo, hi):\n    return min(lo, max(hi, x))\n```\nDONE",
                "stop",
                self.model_name,
                seed,
            )
        if task_id == "slugify":
            if steered:
                return _result(_slugify_answer(), "stop", self.model_name, seed)
            # ignores case/punctuation: finishes, but wrong
            return _result(
                "```python\ndef slugify(s):\n    return s.replace(' ', '-')\n```\nDONE",
                "stop",
                self.model_name,
                seed,
            )
        # unknown task: deterministic coin flip, keeps the loop honest
        text = f"answer {h % 2}"
        return _result(text, "stop", self.model_name, seed)

    # -- hidden states ------------------------------------------------------

    def hidden_states(self, messages: list[dict[str, str]]) -> list:
        """Seeded pseudo-hiddens: deterministic, wrong, shaped right.

        Enough to drive rewriter.vectors.mean_diff_direction through the
        pipeline. Real extraction is LocalBackend's job.
        """
        import numpy as np

        task_id = _extract_task_id(messages)
        rng = np.random.default_rng(abs(hash(task_id)) % (2**32))
        layers = 4
        d = 16
        seq = 8
        base = rng.normal(size=(layers, seq, d))
        # give "failing" tasks a strong, arbitrary late-layer direction so
        # the contrast step finds something with a large norm
        if task_id != "fib":
            base[-1] += 5.0 * rng.normal(size=(1, d))
        return [base[i] for i in range(layers)]


# -- helpers -----------------------------------------------------------------


def _result(text: str, finish: str, model: str, seed: int) -> GenerationResult:
    return GenerationResult(
        text=text,
        finish_reason=finish,
        model=model,
        seed=seed,
        usage={"total_tokens": len(text.split())},
    )


def _extract_task_id(messages: list[dict[str, str]]) -> str:
    for m in messages:
        content = m.get("content", "")
        first_line = content.splitlines()[0] if content else ""
        if first_line.startswith("TASK_ID:"):
            return first_line.split(":", 1)[1].strip()
    return "unknown"


def _fib_answer() -> str:
    return (
        "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n"
        "        a, b = b, a + b\n    return a\n```\nDONE"
    )


def _palindrome_answer() -> str:
    return (
        "```python\ndef is_palindrome(s):\n    s = ''.join(c.lower() for c in s "
        "if c.isalnum())\n    return s == s[::-1]\n```\nDONE"
    )


def _word_stats_answer() -> str:
    return (
        "```python\ndef word_stats(text):\n    words = text.split()\n"
        "    return {'count': len(words), 'longest': max(words, key=len) if words else ''}\n```\nDONE"
    )


def _clamp_answer() -> str:
    return (
        "```python\ndef clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n```\nDONE"
    )


def _slugify_answer() -> str:
    return (
        "```python\nimport re\n\ndef slugify(s):\n"
        "    return re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')\n```\nDONE"
    )
