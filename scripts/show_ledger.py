#!/usr/bin/env python3
"""Inspect the ledger: recent decisions, active steering, edit records."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jorobot.config import JoroConfig  # noqa: E402
from jorobot.ledger.store import load_state, replay_events  # noqa: E402
from jorobot.rewriter.adapter_io import list_adapters, model_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--events", type=int, default=10, help="how many recent events to show")
    args = ap.parse_args()

    cfg = JoroConfig()
    state = load_state(cfg)

    print(f"== ledger @ {cfg.ledger_snapshot} ==")
    print(f"sessions:   {len(state['sessions'])}")
    print(f"failures:   {len(state['failures'])}")
    print(f"diagnoses:  {len(state['diagnoses'])}")

    active = [s for s in state["steering"] if s["active"]]
    print(f"steering:   {len(state['steering'])} total, {len(active)} active")
    for s in active:
        print(f"  [{s['model']}] {s['text'][:80]}...")
        p = s["paired"]
        print(f"    delta={p['delta']:+} se={p['se']} t={p['t']}")

    print(f"edits:      {len(state['edits'])}")
    for e in state["edits"]:
        print(f"  [{e['status']:>18}] {e['edit_id']} {e['kind']} layer={e['layer']}")

    adapters = list_adapters(cfg, cfg.model)
    print(f"adapters:   {len(adapters)} accepted edit(s) in {model_dir(cfg, cfg.model)}")

    print(f"\n== last {args.events} events ==")
    for ev in replay_events(cfg, limit=args.events):
        payload = ev["payload"]
        brief = {k: payload.get(k) for k in ("accepted", "edit_id", "status", "class") if k in payload}
        print(f"  {ev['kind']:<20} {brief}")

    latest = state["diagnoses"][-1]["summary"] if state["diagnoses"] else "(none)"
    print(f"\nlatest diagnosis: {latest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
