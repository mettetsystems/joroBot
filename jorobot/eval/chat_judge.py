"""Grade one live chat turn when no unit test exists.

The practice bank has an objective grader. OpenChamber chats do not, so the
same model that answered (the worker) is asked, with a fixed seed, to label
a failure class. A reply that is not a known class is ignored: the harness
does not invent failures from a malformed judgment.
"""

from __future__ import annotations

import json

CHAT_MARKER = "JOROBOT_CHAT_GRADE"

_CLASSES = {"wrong", "repetition", "token_cut", "crash", "timeout"}


def parse_chat_judgment(text: str) -> tuple[str, str] | None:
    """Return ``(failure_class, evidence)`` or None when the reply is adequate.

    None also means "no usable judgment" — the caller records nothing.
    """
    if not text:
        return None
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _end = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    failure_class = obj.get("failure_class")
    if failure_class is None or failure_class == "null":
        return None
    if not isinstance(failure_class, str):
        return None
    failure_class = failure_class.strip().lower()
    if failure_class not in _CLASSES:
        return None
    evidence = obj.get("evidence") or ""
    if not isinstance(evidence, str):
        evidence = str(evidence)
    return failure_class, evidence[:300]


def judge_exchange(endpoint, user_text: str, assistant_text: str, *, seed: int = 0) -> tuple[str, str] | None:
    """Ask ``endpoint`` whether this reply failed. Returns None when it did not."""
    prompt = (
        f"{CHAT_MARKER}\n"
        "Grade the assistant reply against the user message. "
        "Reply with one JSON object and no other text: "
        '{"failure_class": null, "evidence": ""}. '
        "failure_class is null when the reply is adequate, otherwise one of "
        "wrong, repetition, token_cut, crash, timeout.\n\n"
        f"USER:\n{user_text[:2000]}\n\nASSISTANT:\n{assistant_text[:2000]}"
    )
    generated = endpoint.generate(
        [{"role": "user", "content": prompt}],
        seed=seed,
        max_tokens=160,
        temperature=0.0,
    )
    return parse_chat_judgment(generated.text or "")
