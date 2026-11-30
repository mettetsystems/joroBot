#!/usr/bin/env python3
"""Start and stop the OpenChamber server for this repository.

``make start``, ``make stop``, and ``make status`` call this script.
Shutdown order is fixed in ``jorobot.harness.server.stop``: one idle
evaluation runs to completion, then the server is signaled.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jorobot.harness.server import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
