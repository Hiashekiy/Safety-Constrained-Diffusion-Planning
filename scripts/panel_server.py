"""Interactive panel: pick a map, click a start and a goal, watch the diffusion.

The panel is a local page served on 127.0.0.1; the browser draws it, this module
runs the pipeline. One request runs the whole main path: the network guidance
phase, the field-guided safe search, the Neural-IRIS regions, and the constrained
diffusion, recording the decoded clean estimate at every step.

    & $py scripts\panel_server.py --device cuda
    & $py scripts\panel_server.py --dump outputs\panel\payload_example.json

JSON contract (frozen; the front end in scripts/panel/ reads it):

GET /api/health
    {"ready": bool, "device": str, "error": str|null, "switch_t": int,
     "num_timesteps": int, "guidance_steps": int, "map_size_m": float,
     "resolution_m": float}

GET /api/map?mid=233
    {"mid": int, "width": int, "height": int, "resolution_m": float,
     "map_size_m": float, "blocked_b64": base64 of uint8 rows*cols,
     "traj_indices": [int]}

GET /api/traj?mid=233&k=14
    {"mid": int, "k": int, "start_unit": [x, y], "goal_unit": [x, y]}

POST /api/sample  body {"mid": int, "start_unit": [x, y], "goal_unit": [x, y],
                        "seed": int|null,
                        "centre_rule": "chebyshev_guide"|"centroid",  # 区域中心规则，默认 centroid
                        "constrained_steps": 1..80|null}  # 约束阶段步数，少于此数用 DDIM
    200 {"map": int, "seed": int, "centre_rule": str, "constrained_steps": int|null,
         "elapsed_s": float,
         "start_m": [x, y], "goal_m": [x, y],
         "frames": [{"t": int, "n": int, "stage": "guidance"|"gauge",
                     "lambda": float|null, "gate": float,
                     "noise_level": float,          # sqrt(1 - alpha_bar[t]) of the schedule
                     "regions_ready": bool,
                     "points_m": [[x, y], ...],     # clean estimate x0_hat of this step
                     "sample_m": [[x, y], ...]}],   # noisy sample entering this step
         "regions": {"ready_t": int,
                     "polygons": [{"index": int, "kind": str, "centre_m": [x, y],
                                   "radius_m": float, "points_m": [[x, y], ...]}],
                     "ellipses": [{"index": int, "centre_m": [x, y], "a_m": float,
                                   "b_m": float, "theta": float}],
                     "stations_m": [[x, y], ...]},
         "search": {"path_m": [[x, y], ...], "smoothed_m": [[x, y], ...],
                    "searched_length_m": float, "guide_length_m": float,
                    "guide_wall_hits": int, "status": str},
         "final": {"points_m": [[x, y], ...], "wall_hits": int,
                   "inside_fraction": float, "g_median": float},
         "guide": {"points_m": [[x, y], ...], "wall_hits": int},
         "warnings": [str]}
    400 {"error": str} on a malformed request or a start/goal on a wall cell.

Coordinates: the *_unit fields are in the network's [-1, 1] box, everything else
is in the map frame [0, 10] m with y up (the occupancy row index grows with y).
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data import MazeDataset
from safety_diffusion.data.gauge_dataset import trajectory_window
from safety_diffusion.data.traj_map import wall_hits
from safety_diffusion.gauge import diffusion_schedule, gauge_values
from safety_diffusion.gauge.schedule import (GUIDANCE_STEPS, NUM_TIMESTEPS,
                                             phase_table)
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.sampling.neural_iris_adapter import NeuralIRISAdapter
from safety_diffusion.sampling.regions import (regions_from_guide_detailed,
                                              regions_to_unit_box)
from safety_diffusion.sampling.safe_guide import (inflate_occupancy,
                                                 search_safe_path, simplify_path,
                                                 smooth_path)
from safety_diffusion.training import GaugeSampler

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
SIDE_CHECKPOINT = ROOT / "outputs/gauge_train_160c_s0p1/gauge_side_branch.pt"
PANEL_DIR = Path(__file__).resolve().parent / "panel"
RESOLUTION_M = 0.1
MAP_SIZE_M = 10.0
TRAJECTORY_LENGTH = 160
SWITCH_T = NUM_TIMESTEPS - GUIDANCE_STEPS
STATIC_FILES = {"/": ("index.html", "text/html; charset=utf-8"),
                "/index.html": ("index.html", "text/html; charset=utf-8"),
                "/panel.js": ("panel.js", "application/javascript; charset=utf-8"),
                "/panel.css": ("panel.css", "text/css; charset=utf-8")}


def to_metres(points_unit: np.ndarray) -> np.ndarray:
    return (np.asarray(points_unit, dtype=np.float64) + 1.0) * (MAP_SIZE_M / 2.0)


def unit_from_dataset(points_m: np.ndarray) -> np.ndarray:
    """Dataset metres [-5, 5] to the network's unit box: the map is 10 m wide."""
    return np.asarray(points_m, dtype=np.float64) * (2.0 / MAP_SIZE_M)


def jsonable(value: Any) -> Any:
    """numpy to plain python; non-finite floats become null (JSON has no NaN)."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(float(value)) else round(float(value), 6)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def points_payload(points_m: np.ndarray) -> List[List[Optional[float]]]:
    return jsonable(np.asarray(points_m, dtype=np.float64))


class PanelCore:
    """Holds the loaded models and runs one sample per request."""

    def __init__(self, device: str = "cuda", inflation: int = 3, stations: int = 80):
        self.device = device
        self.inflation = int(inflation)
        self.stations = int(stations)
        self.dataset: Optional[MazeDataset] = None
        self.adapter: Optional[NeuralIRISAdapter] = None
        self.sampler: Optional[GaugeSampler] = None
        self.ready = False
        self.error: Optional[str] = None
        self._run_lock = threading.Lock()

    def load(self) -> None:
        try:
            self.dataset = MazeDataset()
            # Neural-IRIS on the same device as the policy: its 80-station forward
            # pass costs 0.26 s on the CPU and 0.02 s on the GPU, and the GPU is
            # idle anyway while the regions are built.
            self.adapter = NeuralIRISAdapter(crop_m=2.0, patch_size=128, device=self.device)
            policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device=self.device)
            policy.eval()
            policy.load_side_branch(SIDE_CHECKPOINT)
            policy.to(self.device)
            self._alphas = diffusion_schedule()["alphas_cumprod"]
            self.sampler = GaugeSampler(
                policy, alphas_cumprod=self._alphas,
                device=self.device, on_inverse_failure="mark",
                use_cuda_graph=(self.device == "cuda"))
            self.ready = True
            print("model ready on %s" % self.device, flush=True)
        except Exception as exc:  # keep the server alive so the page can show it
            self.error = "%s: %s" % (type(exc).__name__, exc)
            traceback.print_exc()

    # -- read-only endpoints -------------------------------------------------
    def map_payload(self, mid: int) -> Dict[str, Any]:
        blocked = np.asarray(self.dataset.blocked(int(mid)), dtype=np.uint8)
        height, width = blocked.shape
        indices = [k for k in range(100)
                   if (Path(self.dataset.data_dir) / ("maze_%d_traj_%d.npy" % (int(mid), k))).is_file()]
        return {
            "mid": int(mid), "width": int(width), "height": int(height),
            "resolution_m": RESOLUTION_M, "map_size_m": MAP_SIZE_M,
            "blocked_b64": base64.b64encode(blocked.tobytes()).decode("ascii"),
            "traj_indices": indices,
        }

    def traj_payload(self, mid: int, k: int) -> Dict[str, Any]:
        """Endpoints of the first 160-point window, the unit the network plans in.

        The dataset trajectory is far longer than one plan and its step is the
        ~0.05 m the base network was trained on, so the endpoints of the full
        trajectory would stretch the 160 output points over tens of metres.
        """
        points = np.asarray(self.dataset.trajectory(int(mid), int(k)), dtype=np.float64)
        window = trajectory_window(points, TRAJECTORY_LENGTH, start=0)
        return {"mid": int(mid), "k": int(k),
                "total_points": int(points.shape[0]),
                "window_points": int(window.shape[0]),
                "start_unit": jsonable(unit_from_dataset(window[0])),
                "goal_unit": jsonable(unit_from_dataset(window[-1]))}

    # -- the sample ----------------------------------------------------------
    def sample(self, mid: int, start_unit, goal_unit, seed: Optional[int],
               centre_rule: str = "centroid",
               constrained_steps: Optional[int] = None,
               guidance_steps: Optional[int] = None) -> Dict[str, Any]:
        if not self.ready:
            raise RuntimeError("the model is still loading")
        if centre_rule not in ("chebyshev_guide", "centroid"):
            raise ValueError("centre_rule must be 'chebyshev_guide' or 'centroid', got %r"
                             % (centre_rule,))
        mid = int(mid)
        start_unit = np.asarray(start_unit, dtype=np.float64).reshape(2)
        goal_unit = np.asarray(goal_unit, dtype=np.float64).reshape(2)
        blocked = np.asarray(self.dataset.blocked(mid))
        for name, point in (("start", start_unit), ("goal", goal_unit)):
            if np.any(np.abs(point) > 1.0 + 1e-9):
                raise ValueError(
                    "%s_unit [%.4f, %.4f] is outside the [-1, 1] unit box; map metres m "
                    "convert as u = m / 5 - 1" % ((name,) + tuple(point)))
            if not self._is_free(blocked, to_metres(point)):
                raise ValueError("%s (%.2f, %.2f m) sits on a blocked cell; move it off the walls"
                                 % ((name,) + tuple(to_metres(point))))
        warnings = self._clearance_warnings(blocked, start_unit, goal_unit)

        image = torch.as_tensor(self.dataset.condition_image(mid)).permute(2, 0, 1).unsqueeze(0).float()
        start = torch.tensor(start_unit[None], dtype=torch.float32)
        goal = torch.tensor(goal_unit[None], dtype=torch.float32)
        trace: Dict[str, Any] = {}

        def provider(guide_unit: np.ndarray, device_name: str):
            guide = np.asarray(guide_unit[0], dtype=np.float64)
            path_m, info = search_safe_path(blocked, guide, inflation_cells=self.inflation)
            smoothed = simplify_path(smooth_path(path_m, iterations=3), tolerance_m=0.05)
            seq, stations_m, iris = regions_from_guide_detailed(
                smoothed - 0.5 * MAP_SIZE_M, blocked, self.adapter,
                stations=self.stations, on_invalid="copy_previous", centre_rule=centre_rule)
            A, bias, centre, mask = regions_to_unit_box(seq)
            trace.update({"guide": guide, "path_m": path_m, "smoothed_m": smoothed,
                          "stations_m": stations_m, "seq": seq, "iris": iris,
                          "info": info, "regions": (A, bias, centre, mask)})
            return A[None], bias[None], centre[None], mask[None]

        sampler = self._sampler_for(constrained_steps, guidance_steps)

        with self._run_lock:
            started = time.perf_counter()
            result = sampler.sample(image=image, start=start, goal=goal,
                                         region_provider=provider, seed=seed,
                                         record_steps=True)
            elapsed = time.perf_counter() - started

        warnings.extend(self._region_warnings(trace, start_unit, goal_unit, result))
        return self._payload(mid, seed, start_unit, goal_unit, result, trace, elapsed, warnings,
                             centre_rule, sampler.constrained_steps,
                             len(sampler.timesteps) - sampler.constrained_steps)

    def _sampler_for(self, constrained_steps: Optional[int],
                    guidance_steps: Optional[int] = None):
        """The sampler for this request: its plan is picked per call.

        A sampler only carries the schedule arrays, so building one per
        request is cheaper than rebuilding the whole panel state.
        """
        if (constrained_steps is None or int(constrained_steps) == self.sampler.constrained_steps) \
                and (guidance_steps is None):
            return self.sampler
        return GaugeSampler(self.sampler.policy, alphas_cumprod=self._alphas,
                            device=self.device, on_inverse_failure="mark",
                            use_cuda_graph=self.sampler.use_cuda_graph,
                            constrained_steps=None if constrained_steps is None else int(constrained_steps),
                            guidance_steps=None if guidance_steps is None else int(guidance_steps))

    @staticmethod
    def _is_free(blocked: np.ndarray, point_m: np.ndarray) -> bool:
        height, width = blocked.shape
        col = int(np.floor(point_m[0] / RESOLUTION_M))
        row = int(np.floor(point_m[1] / RESOLUTION_M))
        return 0 <= row < height and 0 <= col < width and blocked[row, col] == 0

    def _clearance_warnings(self, blocked: np.ndarray, start_unit, goal_unit) -> List[str]:
        inflated = inflate_occupancy(blocked, self.inflation)
        out = []
        for name, point in (("start", start_unit), ("goal", goal_unit)):
            if not self._is_free(inflated, to_metres(point)):
                out.append("%s is closer than %.1f m to a wall; the safe search snaps it and "
                           "the first region may not contain it"
                           % (name, RESOLUTION_M * self.inflation))
        return out

    def _region_warnings(self, trace, start_unit, goal_unit, result) -> List[str]:
        out: List[str] = []
        seq = trace.get("seq")
        if seq is None:
            out.append("no regions were built: the guidance phase produced no guide")
            return out
        if not seq.valid:
            out.append("some regions could not be verified; the sequence is marked invalid")
        A, bias, centre, mask = trace["regions"]
        last = len(centre) - 1
        for name, index, point in (("start", 0, start_unit), ("goal", last, goal_unit)):
            values = np.asarray(gauge_values(np.asarray(point)[None], centre[index:index + 1],
                                             A[index:index + 1], bias[index:index + 1],
                                             mask[index:index + 1]))
            if float(values.max()) >= 1.0:
                out.append("%s lies outside its convex region (g=%.2f); the inverse Gauge map "
                           "cannot place it, so the trajectory may come back invalid"
                           % (name, float(values.max())))
        if not bool(result["valid"][0]):
            out.append("the sampler marked this sample invalid: %d inverse-map failure(s)"
                       % len(result["failures"]))
        return out

    # -- payload -------------------------------------------------------------
    def _payload(self, mid: int, seed: Optional[int], start_unit, goal_unit,
                 result, trace, elapsed: float, warnings: List[str],
                 centre_rule: str = "centroid",
                 constrained_steps: Optional[int] = None,
                 guidance_steps: Optional[int] = None) -> Dict[str, Any]:
        seq = trace["seq"]
        regions_ready = seq is not None
        frames = []
        for entry in result["trajectory_steps"]:
            points = to_metres(np.asarray(entry["x0_hat"][0], dtype=np.float64))
            state = to_metres(np.asarray(entry["x_t"][0], dtype=np.float64))
            lam = entry["lambda"]
            alpha = float(self.sampler.alphas_cumprod[int(entry["t"])])
            frames.append({
                "t": int(entry["t"]), "n": int(entry["n"]),
                "noise_level": round(float(np.sqrt(max(0.0, 1.0 - alpha))), 6),
                "stage": str(entry["stage"]),
                "lambda": None if not np.isfinite(lam) else round(float(lam), 6),
                "gate": round(float(entry["gate"]), 6),
                "regions_ready": bool(regions_ready and int(entry["t"]) <= SWITCH_T),
                "points_m": points_payload(points),
                "sample_m": points_payload(state),
            })

        polygons = [{"index": int(i), "kind": str(region.kind),
                     "centre_m": jsonable(region.centre),
                     "radius_m": round(float(region.radius), 6),
                     "points_m": points_payload(region.vertices)}
                    for i, region in enumerate(seq.regions)]
        ellipses = [{"index": int(i), "centre_m": jsonable(region.centre),
                     "a_m": round(float(region.a), 6), "b_m": round(float(region.b), 6),
                     "theta": round(float(region.theta), 6)}
                    for i, region in enumerate(trace["iris"])]

        blocked = np.asarray(self.dataset.blocked(mid))
        final = np.asarray(result["trajectory"][0], dtype=np.float64)
        final_m = to_metres(final)
        guide_m = to_metres(np.asarray(result["guide"][0], dtype=np.float64))
        A, bias, centre, mask = trace["regions"]
        values = np.asarray(gauge_values(final, centre, A, bias, mask)) if seq is not None \
            else np.array([np.nan])
        inside = float((values < 1.0).mean()) if seq is not None else None

        return jsonable({
            "map": int(mid), "seed": None if seed is None else int(seed),
            "centre_rule": centre_rule,
            "constrained_steps": None if constrained_steps is None else int(constrained_steps),
            "guidance_steps": None if guidance_steps is None else int(guidance_steps),
            "elapsed_s": round(float(elapsed), 2),
            "start_m": to_metres(start_unit), "goal_m": to_metres(goal_unit),
            "frames": frames,
            "regions": {"ready_t": SWITCH_T, "polygons": polygons,
                        "ellipses": ellipses,
                        "stations_m": points_payload(np.asarray(trace["stations_m"])
                                                     + 0.5 * MAP_SIZE_M)},
            "search": {"path_m": points_payload(trace["path_m"]),
                       "smoothed_m": points_payload(trace["smoothed_m"]),
                       "searched_length_m": trace["info"].get("searched_length_m"),
                       "guide_length_m": trace["info"].get("guide_length_m"),
                       "guide_wall_hits": trace["info"].get("guide_wall_hits"),
                       "status": trace["info"].get("status")},
            "final": {"points_m": points_payload(final_m),
                      "wall_hits": int(wall_hits(blocked, final_m - 0.5 * MAP_SIZE_M)),
                      "inside_fraction": inside,
                      "g_median": float(np.median(values)) if seq is not None else None},
            "guide": {"points_m": points_payload(guide_m),
                      "wall_hits": int(wall_hits(blocked, guide_m - 0.5 * MAP_SIZE_M))},
            "warnings": warnings,
        })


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
                self._json(200, {"ready": bool(self.core.ready),
                                 "device": self.core.device,
                                 "error": self.core.error,
                                 "switch_t": SWITCH_T,
                                 "num_timesteps": NUM_TIMESTEPS,
                                 "guidance_steps": GUIDANCE_STEPS,
                                 "map_size_m": MAP_SIZE_M,
                                 "resolution_m": RESOLUTION_M})
                return
            if parsed.path == "/api/map":
                if not self.core.ready:
                    self._json(503, {"error": "the model is still loading"})
                    return
                self._json(200, self.core.map_payload(int(query.get("mid", ["233"])[0])))
                return
            if parsed.path == "/api/traj":
                if not self.core.ready:
                    self._json(503, {"error": "the model is still loading"})
                    return
                self._json(200, self.core.traj_payload(int(query.get("mid", ["233"])[0]),
                                                       int(query.get("k", ["14"])[0])))
                return
            self._json(404, {"error": "unknown path %s" % parsed.path})
        except FileNotFoundError as exc:
            self._json(404, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            self._json(500, {"error": "%s: %s" % (type(exc).__name__, exc)})

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        parsed = urlparse(self.path)
        if parsed.path != "/api/sample":
            self._json(404, {"error": "unknown path %s" % parsed.path})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            seed = body.get("seed")
            steps = body.get("constrained_steps")
            gsteps = body.get("guidance_steps")
            payload = self.core.sample(int(body["mid"]), body["start_unit"],
                                       body["goal_unit"],
                                       None if seed is None else int(seed),
                                       str(body.get("centre_rule", "centroid")),
                                       None if steps is None else int(steps),
                                       None if gsteps is None else int(gsteps))
            self._json(200, payload)
        except (KeyError, ValueError, TypeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            self._json(500, {"error": "%s: %s" % (type(exc).__name__, exc)})


def serve(args) -> int:
    core = PanelCore(device=args.device, inflation=args.inflation, stations=args.stations)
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
    core = PanelCore(device=args.device, inflation=args.inflation, stations=args.stations)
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
    parser.add_argument("--stations", type=int, default=80)
    parser.add_argument("--dump", type=Path, default=None,
                        help="run one sample with the --map/--traj endpoints and write the "
                             "payload to this JSON file instead of serving")
    parser.add_argument("--map", type=int, default=233)
    parser.add_argument("--traj", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(phase_table(), indent=2), flush=True)
    return dump(args) if args.dump else serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
