"""The HTTP layer of the browser panel.

/api/sample runs one plan, /api/track replays it under the MPCC controller, and the
/api/live routes run the same controller in real time: start, stop, speed, goal and a
polling snapshot. The response contracts are documented in docs/PANEL.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..mpcc import ControllerConfig
from .core import (DEFAULT_CLEARANCE_BETA, DEFAULT_MODEL, DEFAULT_SEARCH_ALPHA, NOISE_MODES,
                   MAP_SIZE_M, MODEL_PRESETS, NUM_TIMESTEPS, RESOLUTION_M, SWITCH_T,
                   PanelCore, model_config)

PANEL_DIR = Path(__file__).resolve().parent / "static"
"""The three files the page loads; they ship inside the package."""
STATIC_FILES = {"/": ("index.html", "text/html; charset=utf-8"),
                "/index.html": ("index.html", "text/html; charset=utf-8"),
                "/panel.js": ("panel.js", "application/javascript; charset=utf-8"),
                "/panel.css": ("panel.css", "text/css; charset=utf-8")}


class PanelServer(ThreadingHTTPServer):
    """Refuse a second instance on the same port.

    HTTP server classes set allow_reuse_address, and on Windows that lets a
    second process bind a port that is already listening. Both then accept
    requests at random, so an edited module can be shadowed by a stale process
    that still holds the old code. Telling the operator it is taken is better.
    """

    allow_reuse_address = False


class PanelHandler(BaseHTTPRequestHandler):
    core: PanelCore
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # keep the console for milestones
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: Any) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path in STATIC_FILES:
                name, content_type = STATIC_FILES[parsed.path]
                path = PANEL_DIR / name
                if not path.is_file():
                    self._json(404, {"error": "missing static file %s" % path})
                    return
                self._send(200, path.read_bytes(), content_type)
                return
            if parsed.path == "/api/health":
                self._json(200, {"ready": bool(self.core.ready), "controller": "mpcc.MPCCController",
                                 "brake_decel": ControllerConfig().brake_decel,
                                 "stop_speed_threshold": ControllerConfig().stop_speed_threshold,
                                 "stop_confirm_cycles": ControllerConfig().stop_confirm_cycles,
                                 "device": self.core.device,
                                 "error": self.core.error,
                                 "dataset": None if self.core.dataset is None
                                 else str(self.core.dataset.data_dir),
                                 "switch_t": SWITCH_T,
                                 "num_timesteps": NUM_TIMESTEPS,
                                 **model_config(DEFAULT_MODEL),
                                 "models": [model_config(key) for key in MODEL_PRESETS],
                                  "noise_modes": [{"noise": key, "noise_label": val[0]}
                                                  for key, val in NOISE_MODES.items()],
                                 "map_size_m": MAP_SIZE_M,
                                 "resolution_m": RESOLUTION_M})
                return
            if parsed.path == "/api/map":
                if not self.core.ready:
                    self._json(503, {"error": "the model is still loading"})
                    return
                self._json(200, self.core.map_payload(int(query.get("mid", ["233"])[0])))
                return
            if parsed.path == "/api/random-map":
                seed = query.get("seed", [None])[0]
                self._json(200, self.core.random_map_payload(None if seed is None else int(seed)))
                return
            if parsed.path == "/api/traj":
                if not self.core.ready:
                    self._json(503, {"error": "the model is still loading"})
                    return
                self._json(200, self.core.traj_payload(int(query.get("mid", ["233"])[0]),
                                                       int(query.get("k", ["14"])[0])))
                return
            if parsed.path == "/api/live":
                since = int(query.get("since", ["0"])[0])
                regions_since = int(query.get("regions_since", ["-1"])[0])
                self._json(200, self.core.live_snapshot(since, regions_since))
                return
            if parsed.path == "/api/track":
                if not self.core.ready:
                    self._json(503, {"error": "the model is still loading"})
                    return
                speed = query.get("speed", [None])[0]
                accel = query.get("accel_max", [None])[0]
                horizon = query.get("horizon", [None])[0]
                margin = query.get("margin", [None])[0]
                replan = query.get("replan", [None])[0]
                goal_text = query.get("goal", [None])[0]
                goal = None
                if goal_text:
                    parts = [float(part) for part in goal_text.split(",")]
                    if len(parts) != 2:
                        raise ValueError("goal must be 'x,y' in metres")
                    goal = np.asarray(parts, dtype=np.float64)
                self._json(200, self.core.track(
                    None if speed is None else float(speed),
                    None if accel is None else float(accel),
                    None if horizon is None else int(horizon),
                    None if margin is None else float(margin),
                    None if replan is None else float(replan),
                    goal))
                return
            self._json(404, {"error": "unknown path %s" % parsed.path})
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._json(404, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            self._json(500, {"error": "%s: %s" % (type(exc).__name__, exc)})

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        parsed = urlparse(self.path)
        if parsed.path not in ("/api/sample", "/api/live/start", "/api/live/stop",
                               "/api/live/goal", "/api/live/speed"):
            self._json(404, {"error": "unknown path %s" % parsed.path})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            if parsed.path == "/api/live/stop":
                self._json(200, self.core.live_stop())
                return
            if parsed.path == "/api/live/start":
                if not self.core.ready:
                    self._json(503, {"error": "the model is still loading"})
                    return
                self._json(200, self.core.live_start(
                    body["start_m"], body["goal_m"], body.get("speed"), body.get("margin"),
                    body.get("horizon"), body.get("mid"), body.get("random_map_seed")))
                return
            if parsed.path == "/api/live/speed":
                self._json(200, self.core.live_speed(float(body["speed"])))
                return
            if parsed.path == "/api/live/goal":
                self._json(200, self.core.live_goal(
                    np.asarray(body["goal_m"], dtype=np.float64)))
                return
            seed = body.get("seed")
            model = str(body.get("model", DEFAULT_MODEL))
            noise = body.get("noise")
            config = model_config(model, None if noise is None else str(noise))
            for field in ("guidance_steps", "constrained_steps"):
                if body.get(field) is not None and body[field] != config[field]:
                    raise ValueError("step counts are fixed by the selected model; reload the page")
            mid = body.get("mid")
            random_seed = body.get("random_map_seed")
            search_inflation = body.get("search_inflation", True)
            if not isinstance(search_inflation, bool):
                raise ValueError("search_inflation must be a boolean")
            accumulated = body.get("accumulated_field", False)
            if not isinstance(accumulated, bool):
                raise ValueError("accumulated_field must be a boolean")
            alpha = body.get("alpha")
            clearance_beta = body.get("clearance_beta")
            payload = self.core.sample(None if mid is None else int(mid), body["start_unit"],
                                       body["goal_unit"],
                                       None if seed is None else int(seed), model,
                                       noise=config["noise"],
                                       random_map_seed=None if random_seed is None else int(random_seed),
                                       search_inflation=search_inflation, accumulated_field=accumulated,
                                       alpha=None if alpha is None else float(alpha),
                                       clearance_beta=(None if clearance_beta is None
                                                       else float(clearance_beta)))
            self._json(200, payload)
        except (KeyError, ValueError, TypeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            self._json(500, {"error": "%s: %s" % (type(exc).__name__, exc)})


def serve(args) -> int:
    core = PanelCore(device=args.device, inflation=args.inflation, stations=args.stations,
                     clearance_beta=args.clearance_beta, alpha=args.alpha)
    PanelHandler.core = core
    try:
        server = PanelServer((args.host, args.port), PanelHandler)
    except OSError as exc:
        print("cannot listen on %s:%d (%s); another panel server is probably still running"
              % (args.host, args.port, exc), file=sys.stderr)
        return 1
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("panel: http://%s:%d  (loading models in the background)" % (args.host, args.port),
          flush=True)
    core.load()
    if core.error:
        print("model load failed: %s" % core.error, flush=True)
    while True:
        time.sleep(1.0)


def dump(args) -> int:
    core = PanelCore(device=args.device, inflation=args.inflation, stations=args.stations,
                     clearance_beta=args.clearance_beta, alpha=args.alpha)
    core.load()
    if core.error:
        print(core.error, file=sys.stderr)
        return 1
    traj = core.traj_payload(args.map, args.traj)
    payload = core.sample(args.map, traj["start_unit"], traj["goal_unit"], args.seed)
    path = Path(args.dump)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"frames": len(payload["frames"]),
                      "polygons": len(payload["regions"]["polygons"]),
                      "ellipses": len(payload["regions"]["ellipses"]),
                      "final_wall_hits": payload["final"]["wall_hits"],
                      "inside": payload["final"]["inside_fraction"],
                      "warnings": payload["warnings"],
                      "bytes": path.stat().st_size,
                      "wrote": str(path)}, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--inflation", type=int, default=3)
    parser.add_argument("--clearance-beta", type=float, default=DEFAULT_CLEARANCE_BETA,
                        help="obstacle-clearance weight of the guidance search; 0 disables it")
    parser.add_argument("--alpha", type=float, default=DEFAULT_SEARCH_ALPHA,
                        help="goal-distance weight of the guidance search; 0 keeps only the field")
    parser.add_argument("--stations", type=int, default=80)
    parser.add_argument("--dump", type=Path, default=None,
                        help="run one sample with the --map/--traj endpoints and write the "
                             "payload to this JSON file instead of serving")
    parser.add_argument("--map", type=int, default=233)
    parser.add_argument("--traj", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(f"Panel default: {DEFAULT_MODEL}", flush=True)
    return dump(args) if args.dump else serve(args)
