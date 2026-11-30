"""Behavioral failure classifiers.

The paper's starting diagnosis reports: accuracy, answers that run out of
tokens or end in repetition, and how often finished answers are right.
These functions are the harness-side equivalent — they run before/instead
of grading.
"""

from __future__ import annotations

import re

# A "sentence" tail of this many words, repeated this many times at the very
# end, is a degenerate loop (paper Fig. 1c: one sentence repeated 549 times).
_MIN_BLOCK_WORDS = 4
_MAX_BLOCK_WORDS = 40
_MIN_REPEATS = 4

_THINK_OPEN_RE = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think\s*>", re.IGNORECASE)


def is_token_cut(finish_reason: str, text: str) -> bool:
    """Thinking still open at the budget, or the server reported truncation."""
    if finish_reason == "length":
        return True
    return bool(_THINK_OPEN_RE.search(text)) and not _THINK_CLOSE_RE.search(text)


def detect_repetition(text: str) -> bool:
    """True if a short word-block repeats consecutively at the very end."""
    words = text.split()
    n = len(words)
    for block in range(_MIN_BLOCK_WORDS, min(_MAX_BLOCK_WORDS, n // 2) + 1):
        tail = words[n - block:]
        repeats = 0
        i = n - block
        while i - block >= 0 and words[i - block:i] == tail:
            repeats += 1
            i -= block
        if repeats >= _MIN_REPEATS:
            return True
    return False


def classify_answer(finish_reason: str, text: str) -> list[str]:
    """All behavioral flags for one answer (a token-cut can also be degenerate)."""
    flags: list[str] = []
    if is_token_cut(finish_reason, text):
        flags.append("token_cut")
    if detect_repetition(text):
        flags.append("repetition")
    return flags
