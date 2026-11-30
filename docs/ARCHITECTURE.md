# JoroBot Architecture

An agentic harness for **assisted self-improvement across sessions**, grounded in
*Language Models Can Rewrite Their Own Weights* (arXiv:2611.21885). During idle
time, JoroBot assesses the successes and failures of previous sessions, proposes
interventions — contrastive steering prompts and rank-1 weight edits — validates
them with paired tests, and commits only what the evidence supports.

## Design decisions (2026-11-29)

| Decision | Choice | Consequence |
|---|---|---|
| Backend | **Hybrid** | Any OpenAI-compatible API serves chats; idle-time diagnosis runs on local weights (hidden states + seeds + adapter swap are API-exclusive) |
| Eval domain | **Coding tasks** | Test-passing grades are objective; powers the paired test |
| MVP | **Running harness** | Idle loop, ledger, paired test, local LoRA, and chat judge are real. Task bank stays small |
| Session runner | **LangGraph (MIT)** | One idle session is a 5-node graph. Cross-model memory is the JSON ledger plus one LoRA directory per model |
| Local weights | **torch (BSD-3) + transformers/peft (Apache-2.0)** | Diagnosis, seeds, and adapter hot-swap. CPU is the default device so seeds reproduce |

## Components

The diagram that names every box and file is in the [README](../README.md#architecture). This section is the contract behind that picture.

- **Ledger** — the portable knowledge. Survives model swaps: when JoroBot
  connects to a new model, a fresh per-model LoRA is created, but the failure
  diagnoses, steering memory, and edit provenance carry over. Adapters are
  model-local; the ledger is global — that is the federation.
- **Eval** — the paired test (paper Eq. 3) is the judge's hard gate: same
  problems, same seeds, with vs. without the candidate. Accept only when
  `delta > significance_threshold_se x SE`.
- **Idle loop** — `ingest -> diagnose -> propose -> test -> commit`, one node
  per stage; runs as a real LangGraph `StateGraph` when installed, else a
  linear runner over the same node functions.
- **Worker/judge alternation** — during an idle session the model answers
  practice problems (worker). ``judge.decide`` accepts or withdraws.
  ``model_judge_note`` then asks the same model for one sentence, which is
  stored beside the decision and cannot change it.

## The idle-time session

1. **Ingest** — fold new OpenChamber snapshots into the ledger, then answer
   the practice tasks, grade, and classify failures
   (`token_cut`, `repetition`, `wrong`, `crash`, `timeout`).
2. **Diagnose** — aggregate practice failures plus failure classes harvested
   from prior chats. Chat classes can propose a candidate; only the practice
   bank, which has unit tests, can pass it. When hidden states are available,
   extract a contrast direction: mean-difference between paired failing and
   passing populations, per layer, keeping the layer with maximal separation
   (the paper's `diff_vec = length_mean - finished_mean`).
3. **Propose** — one steering line per observed failure class; one rank-1
   `W - alpha*u(u^T W)` edit per measured direction.
4. **Test** — paired test per candidate. Steering is a system-prompt suffix.
   A weight edit is materialized as a trial PEFT adapter (serving weights plus
   the new rank-1 delta) and the same problems are regenerated with the same
   seed. API and fake backends record `needs_local_backend` instead of guessing.
5. **Commit** — the paired test decides. The model then writes one qualitative
   sentence; that note cannot flip the decision. Accepted steering enters the
   ledger as active. An accepted delta is merged into
   `data/lora_store/<model>/serving/` and withdrawn if the merge would exceed
   `lora_rank_max`. Everything else is withdrawn *with its evidence recorded*.

## Why withdraw-by-default

The paper's model submitted 3 of 8 session edits (2 significant). A harness
that always accepts drifts into breakage. Every withdrawal is logged with its
paired-test numbers so future sessions learn from rejected candidates too.

## LoRA storage of edits

Edits in this method are low-rank by construction:

- rank-1 direction edits (`W - alpha*u(u^T W)`) are exactly `B=−alpha*u`,
  `A=u^T W`;
- row-sparse repairs (outlier clipping) have rank <= #rows touched;
- sessions stack additively: accepted edits sum, so a session history merges
  into one adapter whose rank grows additively.

`rewriter.delta.svd_compress` verifies the numerical rank before accepting the
LoRA representation and refuses ranks above `lora_rank_max`. Refused merges
are withdrawn; the harness does not fall through to a dense rescale.
`rewriter.adapter_io.write_peft_adapter` writes a PEFT adapter with
`lora_alpha == r` so the served delta is exactly `B @ A`. The store layout is
`data/lora_store/<model>/<edit_id>/` (`provenance.json`, `direction.npy`,
`delta_factors.npz`) plus `serving/` for the adapter actually loaded.

## OpenChamber integration (live since 2026-11-30)

- **Plugin** (`.opencode/plugins/jorobot/index.ts`, server part): one
  `context` hook on every model dispatch does three jobs — writes the
  activity heartbeat (skipping the `jorobot-idle` agent), snapshots the
  session transcript to `data/transcripts/<sessionID>.json`, and injects
  active model-scoped steering lines from the ledger into the system prompt.
  Every step is try/except-wrapped: the plugin must never break host
  sessions. Verified loading via `/api/plugin?location[directory]=...` (note
  the deepObject query style).
- **Process**: `make install` creates `.venv` and installs the `dev` and
  `ledger` extras. `make start` runs `opencode serve` for this repository
  (default `127.0.0.1:4747`, override with `JOROBOT_HOST` and
  `JOROBOT_PORT`) and records the pid in `data/run/server.json`. `make stop`
  runs `scripts/run_idle_session.py` to completion while that server is
  still up, then sends SIGTERM and waits. The shutdown evaluation always
  runs. `JOROBOT_MODEL` unset or `fake` adds `--dry-run`. The scheduled
  task remains the path that waits for 15 quiet minutes.
- **Harvest** (`jorobot/harness/opencode.py`): the idle loop's ingest node
  converts new snapshots into SessionRecords. Repetition is mechanical.
  Other failure classes are a seeded model-judge label, skipped for the fake
  backend so the offline demo stays calibrated.
- **Scheduled trigger**: OpenChamber task `joroBot idle session`
  (`5eb3911f-79cf-4498-b77c-c2c454721c39`) runs the `jorobot-idle` agent on
  cron `0 */2 * * *` (America/New_York). The prompt uses
  `run_idle_session.py --if-idle 15`, so it no-ops unless the harness has
  been quiet for 15 minutes. Adjust cadence with schedule.update; the
  `jorobot-idle` agent (registered by the plugin) both charters the run and
  is the heartbeat-exclusion that makes idle detection possible.
- **Steering scoping**: records are scoped to the model they were validated
  on. Dry-run/fake acceptance never injects into real chats; set
  `JOROBOT_MODEL` to your serving model before running real idle sessions.

## What is real

- Local backend: seeded `generate`, per-block hidden states, rank-1 trial
  adapters, serving-adapter hot-swap. `JOROBOT_MODEL=local:<hf-id>`.
- PEFT writer and per-model LoRA directory (`model.json` on first connect,
  shared ledger left untouched).
- Paired test of weight edits, then merge-on-accept under `lora_rank_max`.
- Model judge note on every accept/withdraw that has a paired result.
- Live-chat grading: repetition is mechanical; other classes come from the
  model judge. The fake backend does not grade chats.

## Known trade-offs

- The grader's subprocess sandbox is fine for local dev, not for untrusted code.
- Practice/eval task banks are tiny; scale before drawing accuracy conclusions.
- Steering templates are generic; the diagnosis summary is where a
  model-written, session-specific proposal should replace them.
