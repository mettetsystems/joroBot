"""JoroBot: an agentic harness for assisted self-improvement across sessions.

Design grounded in "Language Models Can Rewrite Their Own Weights"
(arXiv:2611.21885): edits are proposed from contrastive evidence, validated
with paired tests, and committed only when the evidence supports them.
Withdraw-by-default is the safety posture.

Package map, matching the README diagram:

  ledger/     shared memory (JSON snapshot + JSONL audit) and the LangGraph runner
  endpoint/   fake (offline), api (OpenAI-compatible chats), local (weights + LoRA)
  eval/       coding-task grader, failure classifiers, paired test
  rewriter/   contrast directions, rank-1 deltas, PEFT store
  idle/       ingest → diagnose → propose → test → commit
  harness/    OpenChamber transcript harvest and practice-session capture

A new model gets a directory under data/lora_store/. The ledger file does not move.
"""

__version__ = "0.0.1"
