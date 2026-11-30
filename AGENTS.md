# AGENTS.md — context for agents working on JoroBot

JoroBot is an agentic harness for **assisted self-improvement across
sessions**, grounded in [Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885)
("self-rewriting"). During idle time it assesses prior sessions' successes and
failures, proposes interventions (steering prompts + rank-1 weight edits),
validates them with paired tests, and commits only what the evidence supports.
Full design: `docs/ARCHITECTURE.md`.

## Non-negotiables

1. **Withdraw by default.** No edit or steering line becomes active without a
   significant paired test (same problems, same seeds, with vs. without;
   delta > `significance_threshold_se` × SE). The paper's model accepted only
   3 of 8 session edits — treat every acceptance as exceptional.
2. **Seeds are sacred.** Paired tests require identical seeds on both sides.
   Any generation path that cannot take a seed cannot participate in testing.
3. **Evidence travels with decisions.** Every accepted/withdrawn record keeps
   its paired-test numbers and reason in the ledger. Never commit without one.
4. **No whole-tensor rescales, no embed/norm/lm_head edits** (paper Sec. 2.3).
   Rank of stored deltas must be verified by `svd_compress` before writing.

## Map

```
jorobot/
  ledger/      LangGraph state machine + JSONL audit log (model-agnostic; survives model swaps)
  endpoint/    hybrid backends: api (serving) · local (transformers+PEFT) · fake (offline)
  eval/        grader g(x,y) · cut/repetition classifiers · paired test (paper Eq. 3) · task bank
  rewriter/    contrast vectors · rank-1 Δ + SVD compression · PEFT LoRA store
  idle/        ingest → diagnose → propose → test → commit · judge · scheduler
  harness/     capture + OpenChamber harvest + process control (opencode.py, server.py)
.opencode/plugins/jorobot/index.ts   OpenChamber plugin: heartbeat, capture, steering injection
scripts/run_idle_session.py          one idle session (--dry-run = fake backend)
scripts/show_ledger.py               inspect decisions, active steering, edits
docs/ARCHITECTURE.md                 design
```

## Commands

```bash
make install                                      # venv + dev/ledger extras
make start                                        # OpenChamber for this repo
make stop                                         # idle evaluation, then shut it down
.venv/bin/python -m pytest tests/ -q              # tests (36, must stay green)
.venv/bin/python scripts/run_idle_session.py --dry-run   # offline end-to-end demo
.venv/bin/python scripts/show_ledger.py           # what the harness learned
```

## Decisions made (do not relitigate without cause)

- **Hybrid backend** (2026-11-29): any OpenAI-compatible API serves chats;
  idle-time diagnosis requires local weights (hidden states + per-request
  seeds + adapter hot-swap are API-exclusive).
- **Coding-task evals first**: objective test-passing grades power the paired
  test. Live chats add a model-judge label only when the mechanical
  repetition classifier did not already fire, and only on a real endpoint.
- **LangGraph runs a session, the ledger remembers** (2026-11-29): the idle
  loop is a LangGraph `StateGraph` when installed. Cross-model memory is the
  JSON ledger plus one LoRA directory per model, not a graph checkpoint.

## Known gotchas

- **LangGraph + annotations**: never annotate the inner node wrapper in
  `ledger/state.py::_run_langgraph`. Under `from __future__ import
  annotations`, a stringified TypedDict hint makes langgraph degrade the
  node's input schema to `{}` (silent state loss, KeyError downstream).
- **Fake backend is calibrated**: `fib` passes; `palindrome` loops;
  `word_stats` token-cuts; `clamp`/`slugify` finish but are wrong — all
  fixed by steering. Changing task bank or fake answers breaks the demo
  narrative and possibly the significance math (m=5 tasks).
- `data/` is runtime state (ledger, transcripts, LoRA store) and gitignored;
  never hand-edit `state.json` — mutate via ledger APIs so the audit log and
  snapshot stay consistent.
- `make stop` runs `scripts/run_idle_session.py` to completion before it
  signals the OpenChamber process. Shutdown always evaluates and leaves the
  existing ledger in place. The 15-minute idle gate stays on the scheduled task.

## OpenChamber integration

- Plugin `.opencode/plugins/jorobot/index.ts` auto-loads. On every model
  dispatch it: writes the activity heartbeat (skipping the `jorobot-idle`
  agent), snapshots the transcript to `data/transcripts/<sessionID>.json`,
  and injects active model-scoped steering lines from the ledger into the
  system prompt. All three steps are try/except-wrapped — keep it that way;
  the plugin must never break host sessions.
- `jorobot-idle` agent (registered by the plugin) runs scheduled idle
  sessions; an OpenChamber scheduled task triggers it. Steering records are
  scoped to the model they were validated on: records from the fake backend
  never inject into real chats.

## Local weights

`pip install -e '.[local]'` (torch BSD-3; transformers, peft, safetensors,
accelerate Apache-2.0). Then `JOROBOT_MODEL=local:<hf-id>`. Default device is
CPU so paired-test seeds reproduce; `JOROBOT_DEVICE=cuda` or `mps` moves the
model. API and fake sessions still record weight edits as
`needs_local_backend`. Embeddings, norms, and `lm_head` are refused.
