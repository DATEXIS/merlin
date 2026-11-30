#!/usr/bin/env python3
"""Build the MIMIC-IV-Ext-MERLIN-DDx PhysioNet release.

    python scripts/data/export_physionet.py export   # write data/physionet/MIMIC-IV-Ext-MERLIN-DDx/
    python scripts/data/export_physionet.py phi      # regex PHI screen of the written release

Input: the per-model data/results/gen_data/<model>.pq files (output of
run_postprocessing.py step 1). Output is patient-level and gitignored.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.postprocessing.physionet_export import export_release, screen_phi

GEN_DATA_DIR = Path("data/results/gen_data")
SCHEMES_DIR = Path("data/medical_schemes")
RELEASE_SRC_DIR = Path("paper/physionet")  # README.md + code/
RELEASE_DIR = Path("data/physionet/MIMIC-IV-Ext-MERLIN-DDx")
PHI_REPORT = Path("data/physionet/phi_screen_examples.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["export", "phi"])
    args = parser.parse_args()

    if args.stage == "export":
        export_release(GEN_DATA_DIR, SCHEMES_DIR, RELEASE_SRC_DIR, RELEASE_DIR)
    else:
        counts = screen_phi(RELEASE_DIR, PHI_REPORT)
        print(counts.to_string(index=False))
        print(f"\nexample contexts -> {PHI_REPORT}")


if __name__ == "__main__":
    main()
