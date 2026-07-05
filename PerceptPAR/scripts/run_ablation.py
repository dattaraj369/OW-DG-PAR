#!/usr/bin/env python3
"""
Train shared_mlp and run per-attribute analysis with calibrated thresholds.

This script supersedes the old multi-variant ablation runner.  The
architecture is now fixed to shared_mlp; the calibration step that
was previously handled manually is now built into train.py and
automatically applied here.

Usage
-----
# Full run (train + calibrate + analyse):
python scripts/run_ablation.py --dataset-path /path/to/msp60k --device cuda:0

# Skip training (just re-analyse existing checkpoint):
python scripts/run_ablation.py --dataset-path /path/to/msp60k --skip-train --device cuda:0
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.paths import resolve_dataset_path


def load_config():
    with open(os.path.join(ROOT, "configs", "experiments.yaml")) as f:
        return yaml.safe_load(f)


def run_cmd(cmd, cwd=ROOT):
    print(f"\n>>> {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train + analyse shared_mlp")
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Only run analysis on existing checkpoint (skip training)",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_path = resolve_dataset_path(args.dataset_path)
    cfg = load_config()

    defaults = cfg["defaults"]
    exp_cfg  = {**defaults, **cfg["experiments"]["shared_mlp"]}

    checkpoint = os.path.join(ROOT, exp_cfg["checkpoint_dir"], exp_cfg["checkpoint_name"])
    run_id = os.path.splitext(exp_cfg["checkpoint_name"])[0]

    # ------------------------------------------------------------------
    # 1. Train
    # ------------------------------------------------------------------
    if not args.skip_train:
        cmd = [
            sys.executable, "train.py",
            "--experiment", "shared_mlp",
            "--dataset-path", dataset_path,
        ]
        if args.epochs is not None:
            cmd.extend(["--epochs", str(args.epochs)])
        if args.device is not None:
            cmd.extend(["--device", args.device])
        run_cmd(cmd)

    if not os.path.isfile(checkpoint):
        print(f"Checkpoint not found: {checkpoint}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Per-attribute analysis (calibrated thresholds auto-detected)
    # ------------------------------------------------------------------
    cmd = [
        sys.executable, "scripts/analyze_attributes.py",
        "--dataset-path", dataset_path,
        "--checkpoint", checkpoint,
        "--run-id", run_id,
    ]
    if args.device is not None:
        cmd.extend(["--device", args.device])
    run_cmd(cmd)

    # ------------------------------------------------------------------
    # 3. Print summary
    # ------------------------------------------------------------------
    summary_path = os.path.join(ROOT, "results", "analysis", run_id, "summary.json")
    if os.path.isfile(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)

        print("\n==============================")
        print("SHARED_MLP RESULTS")
        print("==============================")
        print(f"F1@0.3      : {summary.get('overall_f1', 'n/a'):.4f}")
        print(f"F1@optimal τ: {summary.get('overall_f1_optimal', 'n/a'):.4f}")
        cal_f1 = summary.get("calibrated_f1_overall")
        if cal_f1 is not None:
            print(f"F1@calibrated τ : {cal_f1:.4f}  "
                  f"(seen={summary.get('calibrated_f1_seen', 0):.4f}  "
                  f"unseen={summary.get('calibrated_f1_unseen', 0):.4f})")
        mAP = (summary.get("compute_metrics_fixed") or {}).get("mAP")
        if mAP is not None:
            print(f"mAP         : {mAP:.4f}")
        print(f"Seen F1     : {summary.get('seen_f1', 'n/a'):.4f}")
        print(f"Unseen F1   : {summary.get('unseen_f1', 'n/a'):.4f}")

        # Append to runs.csv
        import csv
        runs_path = os.path.join(ROOT, "results", "runs.csv")
        os.makedirs(os.path.dirname(runs_path), exist_ok=True)
        write_header = not os.path.isfile(runs_path)
        row = {
            "run_id": run_id,
            "experiment": "shared_mlp",
            "classifier_type": "shared_mlp",
            "checkpoint": checkpoint,
            "timestamp": datetime.now().isoformat(),
            "overall_f1": summary.get("overall_f1"),
            "overall_f1_optimal": summary.get("overall_f1_optimal"),
            "calibrated_f1_overall": summary.get("calibrated_f1_overall"),
            "calibrated_f1_seen": summary.get("calibrated_f1_seen"),
            "calibrated_f1_unseen": summary.get("calibrated_f1_unseen"),
            "overall_mA": summary.get("overall_mA"),
            "seen_f1": summary.get("seen_f1"),
            "unseen_f1": summary.get("unseen_f1"),
            "mAP": mAP,
        }
        with open(runs_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        print(f"\nResults appended to {runs_path}")


if __name__ == "__main__":
    main()
