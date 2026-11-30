#!/usr/bin/env python3
"""Run one idle-time self-improvement session.

Examples:
    python scripts/run_idle_session.py --dry-run     # offline, fake backend
    JOROBOT_MODEL=qwen2.5-7b-instruct JOROBOT_API_BASE_URL=... \\
        python scripts/run_idle_session.py            # against an API
    JOROBOT_MODEL=local:Qwen/Qwen2.5-0.5B-Instruct ... # local weights + LoRA
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jorobot.config import JoroConfig  # noqa: E402
from jorobot.idle.session import run_idle_session  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="use the deterministic fake backend")
    ap.add_argument("--reset", action="store_true", help="wipe the ledger before running")
    ap.add_argument(
        "--if-idle",
        type=float,
        default=None,
        metavar="MINUTES",
        help="only run when the harness has been quiet this long (scheduled runs)",
    )
    args = ap.parse_args()

    cfg = JoroConfig()
    if args.reset:
        import shutil

        shutil.rmtree(cfg.home, ignore_errors=True)
        print(f"[reset] removed {cfg.home}")

    if args.if_idle is not None:
        from jorobot.idle.scheduler import run_if_idle

        summary = run_if_idle(cfg, idle_minutes=args.if_idle, dry_run=args.dry_run)
        if summary is None:
            print(f"[idle-gate] active within the last {args.if_idle:g}m — skipping")
            return 0
    else:
        summary = run_idle_session(cfg, dry_run=args.dry_run)

    print(f"backend:    {summary['backend']}  (langgraph: {summary['langgraph']})")
    print(f"pipeline:   {' -> '.join(summary['trace'])}")
    print(f"diagnosis:  {summary['diagnosis']}")
    harvested = summary.get("harvest") or {}
    if harvested:
        print(
            "harvest:    {sessions} OpenChamber session(s), {failures} live failure(s)".format(
                **{k: harvested.get(k, 0) for k in ("sessions", "failures")}
            )
        )
    if summary["direction_layer"] is not None:
        print(f"direction:  layer {summary['direction_layer']}")

    print("\n-- judge decisions --")
    for e in summary["accepted"]:
        print(f"  ACCEPT  [{e['class']}] {e['id']}")
        print(f"          {e['reason']}")
    for e in summary["withdrawn"]:
        print(f"  WITHDRAW [{e['class']}] {e['id']}")
        print(f"          {e['reason']}")
    for e in summary["edits"]:
        print(f"  EDIT     {e['edit_id']} -> {e['status']}")
        print(f"          {e['note']}")

    print(f"\nledger:     {cfg.ledger_snapshot}")
    print(json.dumps({"accepted": len(summary["accepted"]), "withdrawn": len(summary["withdrawn"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
