"""Central configuration for JoroBot.

Every environment variable the process honors is read here, once, when the
dataclass is constructed. Callers pass a ``JoroConfig`` down; they should
not call ``os.environ`` themselves for these names.

``JOROBOT_HOME``           ledger, transcripts, and LoRA root (default ``data``)
``JOROBOT_MODEL``          ``fake``, ``local:<hf-id>``, or an API model id
``JOROBOT_API_BASE_URL``   OpenAI-compatible origin, including ``/v1``
``JOROBOT_API_KEY``        bearer token; empty when the server does not need one
``JOROBOT_DEVICE``         ``cpu`` (default), ``cuda``, ``mps``, or ``auto``
``JOROBOT_DTYPE``          ``float32`` (default), ``float16``, ``bfloat16``, ``auto``
``JOROBOT_TRUST_REMOTE_CODE``  ``1`` to pass ``trust_remote_code`` into transformers
``JOROBOT_GRADE_CHATS``    ``0`` skips the live-chat model judge
``JOROBOT_CHAT_JUDGE_LIMIT``  cap on judged assistant turns per harvest

``seed`` is not an environment variable. Paired tests use this one value on
both sides. Changing it between the baseline call and the candidate call
breaks the comparison.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name, default)


@dataclass
class JoroConfig:
    """Runtime configuration for one process.

    ``model`` selects the endpoint inside ``get_endpoint``:

    * ``fake`` — deterministic offline generator, used by ``--dry-run`` and CI.
    * ``local:<hf-id>`` — transformers + PEFT. Hidden states, per-request
      seeds, adapter hot-swap.
    * anything else — OpenAI-compatible API. Chats and steering only.

    ``significance_threshold_se`` is how many standard errors a paired
    improvement must clear before ``judge.decide`` accepts it.
    ``lora_rank_max`` is the largest rank ``svd_compress`` will store.
    ``practice_task_count`` slices the task bank; the fake backend is
    calibrated for the default of 5.
    """

    # --- paths ---------------------------------------------------------
    home: Path = field(default_factory=lambda: Path(_env("JOROBOT_HOME", "data")))

    # --- model / endpoint ----------------------------------------------
    model: str = field(default_factory=lambda: _env("JOROBOT_MODEL", "fake") or "fake")
    api_base_url: str = field(
        default_factory=lambda: _env("JOROBOT_API_BASE_URL", "http://localhost:8000/v1") or ""
    )
    api_key: str = field(default_factory=lambda: _env("JOROBOT_API_KEY", "") or "")

    # --- generation ------------------------------------------------------
    seed: int = 13
    max_new_tokens: int = 2048
    temperature: float = 0.7
    # CPU is the default because paired tests need the seed to reproduce.
    # Set JOROBOT_DEVICE=cuda or mps when the weights do not fit.
    device: str = field(default_factory=lambda: _env("JOROBOT_DEVICE", "cpu") or "cpu")
    dtype: str = field(default_factory=lambda: _env("JOROBOT_DTYPE", "float32") or "float32")
    trust_remote_code: bool = field(
        default_factory=lambda: (_env("JOROBOT_TRUST_REMOTE_CODE", "") or "") == "1"
    )

    # --- idle-time session budgets (paper Sec. 2.2: B passes, C code runs) ---
    max_forward_passes: int = 20
    max_code_runs: int = 200
    practice_task_count: int = 5

    # --- judge (withdraw-by-default) --------------------------------------
    # Accept an edit only when paired delta exceeds this many standard errors
    # (paper Eq. 3; the paper accepted 2 of 8 session edits).
    significance_threshold_se: float = 2.0

    # --- LoRA store ---------------------------------------------------------
    lora_rank_max: int = 16          # refuse to store edits needing more rank
    svd_tolerance: float = 1e-3      # numerical rank cut-off, relative to largest sv

    # --- live chat grading --------------------------------------------------
    # The practice bank is graded by unit tests. OpenChamber turns have no
    # tests, so the model judges them. Set JOROBOT_GRADE_CHATS=0 to skip.
    grade_live_chats: bool = field(
        default_factory=lambda: (_env("JOROBOT_GRADE_CHATS", "1") or "1") != "0"
    )
    chat_judge_limit: int = field(
        default_factory=lambda: int(_env("JOROBOT_CHAT_JUDGE_LIMIT", "8") or "8")
    )

    @property
    def ledger_snapshot(self) -> Path:
        return self.home / "state.json"

    @property
    def ledger_events(self) -> Path:
        return self.home / "ledger.jsonl"

    @property
    def transcripts(self) -> Path:
        return self.home / "transcripts"

    @property
    def lora_store(self) -> Path:
        return self.home / "lora_store"

    def ensure_dirs(self) -> None:
        for p in (self.home, self.transcripts, self.lora_store):
            p.mkdir(parents=True, exist_ok=True)
