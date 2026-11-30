"""Activity heartbeat: how long has the harness been quiet?

Two writers share ``data/last_activity.json``:

* the OpenChamber plugin, on every worker model dispatch, with ``ts``,
  ``agent``, and ``sessionID``;
* ``record_activity``, at the end of an idle session, with ``ts`` only.

``idle_seconds`` reads ``ts`` and nothing else. The plugin skips the
``jorobot-idle`` agent so an idle run does not mark itself as fresh chat.
This module stays free of scheduler imports; ``scheduler.py`` imports it.
"""

from __future__ import annotations

import json
import time

from ..config import JoroConfig

HEARTBEAT = "last_activity.json"


def record_activity(cfg: JoroConfig) -> None:
    """Stamp "the harness just did something" so the next idle gate waits."""
    cfg.ensure_dirs()
    (cfg.home / HEARTBEAT).write_text(json.dumps({"ts": time.time()}))


def idle_seconds(cfg: JoroConfig) -> float | None:
    """Seconds since the last stamp, or None when no heartbeat file exists.

    None means "never seen activity", and the scheduler treats that as idle
    so the first scheduled run is allowed to proceed.
    """
    fp = cfg.home / HEARTBEAT
    if not fp.exists():
        return None
    return time.time() - json.loads(fp.read_text())["ts"]
