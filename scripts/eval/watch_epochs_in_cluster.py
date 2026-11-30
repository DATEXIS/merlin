#!/usr/bin/env python3
"""Per-epoch dev eval -> best-epoch selection -> test eval for one run_plan.yaml
training job. Runs inside the cluster (e.g. k8s/watch_ft_32b_full_fsdp_mimic_2icd.yaml).
Settings: eval_config.yaml `Watch:`; logic: src/eval/epoch_watcher.py.

Run (from repo root):
    python scripts/eval/watch_epochs_in_cluster.py --job_name ft-32b-full-fsdp-mimic-2icd-v1-4
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.eval.epoch_watcher import watch  # noqa: E402
from src.kubernetes.yaml_spawner import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="scripts/configs/eval_config.yaml")
    ap.add_argument("--job_name", required=True, help="Training job_name from Watch.runs.")
    args = ap.parse_args()

    eval_cfg = load_config(args.config)
    watch(eval_cfg, load_config(eval_cfg["Watch"]["run_plan"]), args.job_name)


if __name__ == "__main__":
    main()
