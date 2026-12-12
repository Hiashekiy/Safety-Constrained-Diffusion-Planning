
"""Closed-loop validation of the HPIPM MPCC on a saved Gauge plan.

Reads a plan directory written by gauge_planner (trajectory.npy plus corridor.json),
rebuilds the corridor as constraints, simulates the drone as a velocity command
tracked with a first-order lag (the way PX4's velocity loop behaves), and reports
tracking accuracy together with constraint satisfaction, then draws the run.

    python scripts/validate_mpcc.py --plan-dir outputs/plan_coarse_100m --cruise-speed 2.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GAUGE = ROOT / "catkin_ws_rb2025_team1/src/graduation_robocup/scripts/gauge"
sys.path.insert(0, str(GAUGE))

from mpcc_core import ArcLengthPath, MpccConfig      # noqa: E402
from mpcc_hpipm import Corridor, HpipmMpccController  # noqa: E402


def load_corridor(plan_dir: Path, trajectory: np.ndarray) -> Corridor:
    payload = json.loads((plan_dir / "corridor.json").read_text(encoding="utf-8"))
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(trajectory, axis=0), axis=1))])
    return Corridor.from_json({
        "arc_length": arc.tolist(),
        "regions": [{"A": region["halfspaces"]["A"], "bias": region["halfspaces"]["bias"]}
                    for region in payload["regions"]],
        "margin_m": 0.0,
    })


def inside_tube(corridor: Corridor, points: np.ndarray, arc: np.ndarray, window_m: float) -> float:
    """Fraction of positions inside some region whose sample is within window_m of its progress."""
    hits = 0
    for point, s in zip(points, arc):
        near = np.where(np.abs(corridor.arc_length - s) <= window_m)[0]
        ok = False
        for index in near:
            normals, biases = corridor.normals[index], corridor.biases[index]
            if np.all(normals @ point <= biases + 1e-9):
                ok = True
                break
        hits += int(ok)
    return hits / max(len(points), 1)


def run(plan_dir: Path, cruise_speed: float, rate: float, tau: float, horizon: int,
        max_steps: int, plot: bool, accel_max: float = None,
        blend: float = 1.0, overrides: dict = None,
        return_trace: bool = False) -> dict:
    trajectory = np.load(plan_dir / "trajectory.npy")
    corridor = load_corridor(plan_dir, trajectory)
    settings = dict(horizon=horizon, dt=1.0 / rate, cruise_speed=cruise_speed,
                    speed_max=1.5 * cruise_speed,
                    accel_max=accel_max if accel_max is not None else 1.5 * cruise_speed,
                    reference_blend=blend, weight_accel=0.5, weight_jerk=0.2,
                    # the simulated plant is the same first order lag, so the controller
                    # compensates exactly what the harness makes it suffer
                    lag_tau=tau)
    # the acceleration and jerk costs match the panel's, so a validated number is the
    # number the panel shows
    settings.update(overrides or {})
    config = MpccConfig(**settings)
    path = ArcLengthPath(trajectory, sample_ds=0.5)
    controller = HpipmMpccController(path, config, corridor)
    gain = (config.dt / tau) / (1.0 + config.dt / tau)

    position = trajectory[0].copy()
    velocity = np.zeros(2)
    progress = 0.0
    yaw = 0.0
    trace, progress_log, contour, lag, speeds = [], [], [], [], []
    accelerations, jerks = [], []
    violations, statuses, corridor_used, solves = [], [], [], []
    relaxations = []
    started = time.perf_counter()
    for _ in range(max_steps):
        solve_started = time.perf_counter()
        command = controller.step(position, velocity, progress, yaw)
        solves.append(time.perf_counter() - solve_started)
        progress, yaw = command["s"], command["yaw"]
        velocity = velocity + (command["velocity"] - velocity) * gain
        position = position + config.dt * velocity
        trace.append(position.copy())
        progress_log.append(progress)
        contour.append(command["contour_error"])
        lag.append(command["lag_error"])
        speeds.append(float(np.linalg.norm(velocity)))
        accelerations.append(np.asarray(command["acceleration"], dtype=np.float64))
        jerks.append(np.asarray(command["acceleration"], dtype=np.float64))
        violations.append(command["prediction_violation"])
        statuses.append(command["hpipm_status"])
        corridor_used.append(command["corridor_active"])
        relaxations.append(float(command.get("corridor_relax_m", 0.0)))
        if path.length - progress < max(0.1, 0.005 * path.length):
            break
    elapsed = time.perf_counter() - started

    trace = np.asarray(trace)
    progress_log = np.asarray(progress_log)
    accelerations = np.asarray(accelerations)
    if len(accelerations) > 1:
        jerk = np.diff(accelerations, axis=0) / config.dt
    else:
        jerk = np.zeros((0, 2))
    if len(trace) > 2:
        crease = np.linalg.norm(trace[2:] - 2.0 * trace[1:-1] + trace[:-2], axis=1)
    else:
        crease = np.zeros(0)
    inside = inside_tube(corridor, trace, progress_log, window_m=5.0)
    metrics = {
        "plan": str(plan_dir.relative_to(ROOT)) if plan_dir.is_relative_to(ROOT) else str(plan_dir),
        "path_length_m": round(float(path.length), 2),
        "cruise_speed": cruise_speed,
        "accel_max": config.accel_max,
        "reference_blend": blend,
        "horizon": horizon,
        "rate_hz": rate,
        "arrived": bool(path.length - progress < max(0.1, 0.005 * path.length)),
        "progress_m": round(float(progress), 2),
        "progress_fraction": round(float(progress / path.length), 4),
        "flight_time_s": round(len(trace) * config.dt, 2),
        "flown_distance_m": round(float(np.linalg.norm(np.diff(np.vstack([trajectory[0], trace]), axis=0), axis=1).sum()), 2),
        "contour_rms_m": round(float(np.sqrt(np.mean(np.square(contour)))), 4),
        "contour_max_m": round(float(np.max(np.abs(contour))), 4),
        "lag_rms_m": round(float(np.sqrt(np.mean(np.square(lag)))), 4),
        "speed_mean_ms": round(float(np.mean(speeds)), 3),
        "speed_max_ms": round(float(np.max(speeds)), 3),
        "crease_rms_m": round(float(np.sqrt(np.mean(np.square(crease)))), 5) if len(crease) else 0.0,
        "crease_max_m": round(float(np.max(np.abs(crease))), 5) if len(crease) else 0.0,
        "accel_rms_ms2": round(float(np.sqrt(np.mean(np.sum(np.square(accelerations), axis=1)))), 4),
        "accel_max_ms2": round(float(np.max(np.linalg.norm(accelerations, axis=1))), 4),
        "jerk_rms_ms3": round(float(np.sqrt(np.mean(np.sum(np.square(jerk), axis=1)))), 3) if len(jerk) else 0.0,
        "jerk_max_ms3": round(float(np.max(np.linalg.norm(jerk, axis=1))), 3) if len(jerk) else 0.0,
        "qp_prediction_violation_max_m": round(float(np.max(violations)), 8),
        "hpipm_status_all_ok": bool(all(status == 0 for status in statuses)),
        "corridor_active_fraction": round(float(np.mean(corridor_used)), 4),
        "corridor_relax_max_m": round(float(max(relaxations)), 4) if relaxations else 0.0,
        "inside_tube_fraction": round(float(inside), 4),
        "solve_ms_mean": round(1000.0 * float(np.mean(solves)), 3),
        "solve_ms_max": round(1000.0 * float(np.max(solves)), 3),
        "real_time_factor": round(elapsed / max(len(trace) * config.dt, 1e-9), 3),
        "control_steps": len(trace),
    }

    if return_trace:
        metrics["_trace"] = {
            "model": trajectory, "flown": trace, "contour": np.asarray(contour),
            "lag": np.asarray(lag), "speed": np.asarray(speeds),
            "accel": accelerations, "jerk": jerk, "progress": progress_log,
            "dt": config.dt,
            "corridor": ((corridor.arc_length, corridor.normals, corridor.biases)
                         if not isinstance(corridor, type(None)) else None),
        }

    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=140)
        ax = axes[0]
        for index in range(0, len(corridor.normals), 4):
            normals, biases = corridor.normals[index], corridor.biases[index]
            polygon = corridor_polygon(normals, biases)
            if polygon is not None:
                ax.plot(np.append(polygon[:, 0], polygon[0, 0]), np.append(polygon[:, 1], polygon[0, 1]),
                        color="#1f77b4", lw=0.4, alpha=0.45)
        ax.plot(trajectory[:, 0], trajectory[:, 1], "--", color="#2ca02c", lw=1.4, label="model trajectory")
        ax.plot(trace[:, 0], trace[:, 1], "-", color="#d62728", lw=1.8, label="drone under MPCC")
        ax.plot(trajectory[0, 0], trajectory[0, 1], "o", color="#2ca02c", ms=6, label="start")
        ax.plot(trajectory[-1, 0], trajectory[-1, 1], "*", color="#ff7f0e", ms=12, label="goal")
        ax.set_aspect("equal")
        ax.set_xlabel("x / m")
        ax.set_ylabel("y / m")
        ax.set_title("corridor, model path, flown path", fontsize=10)
        ax.legend(fontsize=8, loc="best")

        ax = axes[1]
        seconds = np.arange(len(trace)) * config.dt
        ax.plot(seconds, contour, color="#d62728", lw=1.4, label="contour error")
        ax.plot(seconds, lag, color="#9467bd", lw=1.2, label="lag error")
        ax.plot(seconds, speeds, color="#1f77b4", lw=1.2, label="speed")
        ax.plot(seconds, progress_log, color="#2ca02c", lw=1.2, label="progress s")
        ax.set_xlabel("time / s")
        ax.set_ylabel("m, or m/s")
        ax.set_title("tracking over the run", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        figure.tight_layout()
        out = plan_dir / "mpcc_validation.png"
        figure.savefig(out)
        plt.close(figure)
        metrics["figure"] = str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out)
    return metrics


def corridor_polygon(normals: np.ndarray, biases: np.ndarray):
    """Vertices of A x <= b from the pairwise line intersections (2D only)."""
    count = len(normals)
    if count < 3:
        return None
    points = []
    for i in range(count):
        for j in range(i + 1, count):
            matrix = np.array([normals[i], normals[j]])
            determinant = np.linalg.det(matrix)
            if abs(determinant) < 1e-9:
                continue
            point = np.linalg.solve(matrix, np.array([biases[i], biases[j]]))
            if np.all(normals @ point <= biases + 1e-7):
                points.append(point)
    if len(points) < 3:
        return None
    points = np.asarray(points)
    centre = points.mean(axis=0)
    angle = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
    return points[np.argsort(angle)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--cruise-speed", type=float, nargs="+", required=True)
    parser.add_argument("--rate", type=float, default=10.0)
    parser.add_argument("--lag-tau", type=float, default=0.15)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--accel-max", type=float, nargs="+", default=None)
    parser.add_argument("--blend", type=float, nargs="+", default=None)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if len(args.cruise_speed) not in (1, len(args.plan_dir)):
        parser.error("give one cruise speed or one per plan directory")

    report = []
    for index, plan_dir in enumerate(args.plan_dir):
        speed = args.cruise_speed[index] if len(args.cruise_speed) > 1 else args.cruise_speed[0]
        accel = None
        if args.accel_max:
            accel = args.accel_max[index] if len(args.accel_max) > 1 else args.accel_max[0]
        blend = None
        if args.blend:
            blend = args.blend[index] if len(args.blend) > 1 else args.blend[0]
        metrics = run(plan_dir, speed, args.rate, args.lag_tau, args.horizon,
                      args.max_steps, not args.no_plot, accel_max=accel,
                      blend=1.0 if blend is None else blend)
        report.append(metrics)
        print(json.dumps(metrics, indent=2), flush=True)
    out = ROOT / "outputs" / "mpcc_validation" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("summary:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
