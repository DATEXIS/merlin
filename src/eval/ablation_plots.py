#!/usr/bin/env python3
"""8B data-construction ablation figure for the paper.

    python -m src.eval.ablation_plots

Reads data/results/eval/summary/results_dev.csv (dev split, one row per
dataset/epoch) and picks each variant's dev-selected best epoch from
checkpoint_best_epochs.csv -- exactly the same selection rule as
table_ablation, so figure and table can never disagree.

Lines over trace filter strictness, one per ICD-oversampling setting, with
label-only and the untuned base as reference lines whose values sit on a
right-hand axis. Label-only is deliberately not an x-position: it is the
infinite-strictness limit of the fallback, not the lax end. Layout, labels and colors are all in
ablation_plot_config.py; edit that file, not this one.

Note the `replace` variant's dev-selected best epoch is e1: epochs 2-4 of
that run collapse to near-zero (a known training instability, see
paper/EACL_2026_revision_notes.md). It is plotted as-is, consistent with
checkpoint_best_epochs.csv, and flagged in the paper caption.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eval import ablation_plot_config as cfg

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "data" / "results" / "eval" / "summary"
DEV_CSV = RESULTS_DIR / "results_dev.csv"
BEST_EPOCHS_CSV = RESULTS_DIR / "checkpoint_best_epochs.csv"
OUT_DIR = REPO_ROOT / "paper" / "figures" / "dataset_analyses"


def _load() -> tuple[dict, float | dict]:
    """Return {dataset: {metric: value}} at each variant's dev-selected best
    epoch, plus the untuned 8B base row as a dict of the same shape."""
    dev = pd.read_csv(DEV_CSV)
    best = pd.read_csv(BEST_EPOCHS_CSV)
    best = best[best["model_size"] == cfg.SIZE]

    runs = dev[(dev["model_size"] == cfg.SIZE) & (dev["mode"] == cfg.MODE)]
    out = {}
    for _, row in best.iterrows():
        hit = runs[(runs["dataset"] == row["dataset"]) & (runs["epoch"] == row["chosen_epoch"])]
        if hit.empty:
            continue
        out[row["dataset"]] = hit.iloc[0].to_dict()

    base_rows = dev[(dev["model_size"] == cfg.SIZE) & (dev["is_base"] == True)]  # noqa: E712
    base = base_rows.iloc[0].to_dict() if not base_rows.empty else {}
    return out, base


COLOR = {"plain": cfg.PLAIN_COLOR, "icd2": cfg.ICD2_COLOR}


def _value(ax, x, y, dx, dy, color, text=None, ha="left"):
    ax.annotate(text or f"{y:.1f}", (x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, fontsize=7, color=color)


def _trace_lines(ax, runs, metric):
    n = len(cfg.LEVELS)
    plain = [runs[p][metric] for _, p, _ in cfg.LEVELS]
    ax.plot(range(n), plain, "-o", color=cfg.PLAIN_COLOR, ms=5, zorder=3)
    for i, v in enumerate(plain):
        _value(ax, i, v, 4, -11, cfg.PLAIN_COLOR)

    icd2 = [(i, runs[d][metric]) for i, (_, _, d) in enumerate(cfg.LEVELS) if d]
    ax.plot(*zip(*icd2), "--o", color=cfg.ICD2_COLOR, ms=5, zorder=3)
    for i, v in icd2:
        _value(ax, i, v, -4, 5, cfg.ICD2_COLOR, ha="right")

    for ds, (i, label) in cfg.CONTROLS.items():
        v = runs[ds][metric]
        ax.plot(i, v, "o", mfc="white", mec=cfg.CONTROL_COLOR, mew=1.3, ms=6, zorder=4)
        _value(ax, i, v, -7, -3, cfg.CONTROL_COLOR, text=f"{label} {v:.1f}", ha="right")


def _reference_lines(ax, runs, base, metric):
    """Label-only and untuned as horizontal lines, values on a right axis."""
    refs = [(runs[ds][metric], COLOR[key], ":", 1.2) for ds, (_, key) in cfg.LABEL_ONLY.items()]
    refs.append((base[metric], cfg.BASE_COLOR, "--", 0.9))
    for v, color, ls, lw in refs:
        ax.axhline(v, color=color, ls=ls, lw=lw, zorder=2)

    right = ax.twinx()
    right.set_ylim(ax.get_ylim())
    right.set_yticks([v for v, *_ in refs])
    right.set_yticklabels([f"{v:.1f}" for v, *_ in refs], fontsize=7)
    for tick, (_, color, *_) in zip(right.get_yticklabels(), refs):
        tick.set_color(color)
    right.tick_params(axis="y", length=0, pad=2)
    right.spines[["top", "right", "left"]].set_visible(False)


def plot(out_dir: Path = OUT_DIR):
    runs, base = _load()
    fig, axes = plt.subplots(1, len(cfg.METRICS), figsize=(3.6 * len(cfg.METRICS), 2.9))
    axes = np.atleast_1d(axes)

    for ax, (metric, ylabel) in zip(axes, cfg.METRICS):
        _trace_lines(ax, runs, metric)
        ax.set_xticks(range(len(cfg.LEVELS)))
        ax.set_xticklabels([label for label, _, _ in cfg.LEVELS], fontsize=8)
        ax.set_xlim(-0.45, len(cfg.LEVELS) - 0.4)
        ax.set_ylim(0, max(runs[d][metric] for d in runs) * 1.08)
        ax.set_xlabel(cfg.X_LABEL, fontsize=8)
        ax.set_ylabel(cfg.PANEL_YLABELS.get(metric, ylabel), fontsize=8.5)
        ax.tick_params(axis="y", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", ls=":", lw=0.6, alpha=0.5, zorder=0)
        _reference_lines(ax, runs, base, metric)

    (lo_plain, _), (lo_icd2, _) = cfg.LABEL_ONLY.values()
    handles = [
        plt.Line2D([0], [0], color=cfg.PLAIN_COLOR, marker="o", label="traces"),
        plt.Line2D([0], [0], color=cfg.ICD2_COLOR, marker="o", ls="--", label="traces + ICD rows $\\times$2"),
        plt.Line2D([0], [0], color=cfg.PLAIN_COLOR, ls=":", lw=1.2, label=lo_plain),
        plt.Line2D([0], [0], color=cfg.ICD2_COLOR, ls=":", lw=1.2, label=lo_icd2),
        plt.Line2D([0], [0], marker="o", mfc="white", mec=cfg.CONTROL_COLOR, ls="",
                   label="drop instead of fallback"),
        plt.Line2D([0], [0], color=cfg.BASE_COLOR, ls="--", lw=0.9, label="untuned 8B"),
    ]
    fig.legend(handles=handles, fontsize=7.5, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.tight_layout(rect=[0, 0.12, 1, 1])

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{cfg.OUT_STEM}.{ext}", dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"ablation: saved {cfg.OUT_STEM} to {out_dir}")


if __name__ == "__main__":
    plot()
