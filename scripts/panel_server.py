"""Development launcher for the browser panel.

The panel itself lives in the installable package: `gauge_planner.panel`. Keep this file
for the habits that already point at it (`python scripts/panel_server.py --port 8765`).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "gauge_planner"))

from gauge_planner.panel import PanelCore, LiveSession, serve_main  # noqa: E402,F401

if __name__ == "__main__":
    raise SystemExit(serve_main())
