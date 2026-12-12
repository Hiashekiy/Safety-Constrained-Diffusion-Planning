"""Overnight distillation pipeline: the rounds of the plan, one after another.

Each round trains one student (all weights trainable), evaluates it on the frozen
ruler, appends a row and keeps the checkpoint. A failing round stops the pipeline
without touching the rounds already finished. Everything is written under --out;
the log is <out>/pipeline.log so the run survives the session that started it.

    & $py scripts\\distill_pipeline.py --out outputs\\distill_pipeline
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
INITIAL = ROOT / "outputs" / "gauge_train_200maps" / "gauge_side_branch.pt"

ROUNDS = [
    ("g10", "guidance", 20, 10, 20000),
    ("g05", "guidance", 10, 5, 20000),
    ("g02", "guidance", 5, 2, 20000),
    ("c40", "constrained", 79, 40, 12000),
    ("c20", "constrained", 40, 20, 12000),
    ("c10", "constrained", 20, 10, 12000),
    ("c04", "constrained", 10, 4, 12000),
]


def log(handle, text):
    line = "[%s] %s" % (time.strftime("%H:%M:%S", time.localtime()), text)
    print(line, flush=True)
    handle.write(line + "\n")
    handle.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "distill_pipeline")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "sample_cache_160c")
    ap.add_argument("--init-from", type=Path, help="full checkpoint for the first selected round")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--only", type=str, default="",
                    help="comma separated round tags to run, e.g. g10,g05; empty runs all")
    ap.add_argument("--steps-scale", type=float, default=1.0,
                    help="multiply every round's step budget; 0.001 is a plumbing smoke test")
    args = ap.parse_args()
    if args.init_from is not None and not args.init_from.is_file():
        ap.error(f"checkpoint does not exist: {args.init_from}")
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "pipeline.log"
    rows_path = args.out / "rounds.jsonl"

    current_side = INITIAL            # side-branch file for the first round
    current_full = args.init_from.resolve() if args.init_from is not None else None
    with log_path.open("a", encoding="utf-8") as handle:
        log(handle, "pipeline start, cache %s" % args.cache_dir)
        wanted = {t.strip() for t in args.only.split(",") if t.strip()}
        for tag, stage, teacher_steps, student_steps, steps in ROUNDS:
            if wanted and tag not in wanted:
                continue
            round_dir = args.out / tag
            cmd = [PY, str(ROOT / "scripts" / "distill_gauge.py"),
                   "--stage", stage,
                   "--cache-dir", str(args.cache_dir),
                   "--teacher-steps", str(teacher_steps),
                   "--student-steps", str(student_steps),
                   "--steps", str(max(2, int(steps * args.steps_scale))),
                   "--device", args.device,
                   "--out", str(round_dir)]
            if current_full is not None:
                cmd += ["--init", str(current_full)]
            else:
                cmd += ["--teacher", str(current_side)]
            log(handle, "round %s: %s" % (tag, " ".join(cmd[2:])))
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT)
            log(handle, "round %s finished rc=%d in %.0f s" % (tag, proc.returncode, time.time() - t0))
            if proc.returncode != 0:
                log(handle, "round %s failed, stopping" % tag)
                return 1
            current_full = round_dir / "full_state.pt"
            current_side = round_dir / "gauge_side_branch.pt"

            if not args.skip_eval:
                guidance_steps = student_steps if stage == "guidance" else 2
                constrained_steps = student_steps if stage == "constrained" else 4
                eval_cmd = [PY, str(ROOT / "scripts" / "eval_hard.py"),
                            "--side-checkpoint", str(current_side),
                            "--full-state", str(current_full),
                            "--guidance-steps", str(guidance_steps),
                            "--constrained-steps", str(constrained_steps),
                            "--device", args.device,
                            "--tag", "distill_" + tag,
                            "--out", str(args.out / "eval")]
                log(handle, "evaluating %s" % tag)
                subprocess.run(eval_cmd, cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT)
                eval_file = args.out / "eval" / ("distill_%s.json" % tag)
                if eval_file.is_file():
                    summary = json.loads(eval_file.read_text(encoding="utf-8"))
                    row = {k: summary[k] for k in ("tag", "calls", "n", "ade_m_mean", "ade_m_median",
                                                   "crease_m_mean", "crease_m_median", "inside_min",
                                                   "walls_total", "ms_median")}
                    with rows_path.open("a", encoding="utf-8") as rf:
                        rf.write(json.dumps(row) + "\n")
                    log(handle, "round %s eval: ADE %.3f crease %.3f inside %.2f walls %d %.0f ms"
                        % (tag, row["ade_m_mean"], row["crease_m_mean"], row["inside_min"],
                           row["walls_total"], row["ms_median"]))
        log(handle, "pipeline complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())