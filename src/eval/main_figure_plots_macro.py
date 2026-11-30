#!/usr/bin/env python3
"""Single-panel cut of main_figure_plots.py: ICD macro-F1 only.

    python -m src.eval.main_figure_plots_macro

This is the figure the paper's \\S1 actually includes
(paper/figures/main/main_icd_by_size_macro.pdf) -- the same base-vs-MERLIN
bars per model size as the 3x1 headline figure, but restricted to the
primary metric so it fits a single column.

Panel title deliberately does NOT carry a "(long-tail)" qualifier (
2026-08-03): macro-F1 is defined in the text, and the parenthetical
pre-announces an interpretation the figure itself does not show. Frequency
strata live in the head/body/tail figure instead.

Third bar per size, blue (2026-11-20, camera-ready, GTJo C5): the case-matched
label-only control (same cases, gold codes and ICD x2, no traces), so the
figure separates task adaptation from the traces. Same rows and protocol as
Table 1: seed-42 checkpoint at its dev-selected epoch + eval repeats 43/44, except at 8B, where
both arms use their three training seeds (TRAINING_SEEDS_8B), as Table 1 does.
These rows are not in checkpoint_metrics.csv; they are read from the raw
eval CSV like src/eval/paper_tables.py does.

Everything else (colors, bar width, DPI, data source) comes from
main_figure_config.py.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eval import main_figure_config as cfg
from src.eval.paper_tables import TRAINING_SEEDS_8B
from src.eval.paper_plots import _agg_seeds_by_size, _bar_mean_err, _size_sort_key, ERROR_BAR_KW

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_CSV = REPO_ROOT / "data" / "results" / "eval" / "summary" / "checkpoint_metrics.csv"
RAW_CSV = REPO_ROOT / "data" / "results" / "eval" / "summary" / "eval_metrics_merlin-eval-1.4.csv"
OUT_DIR = REPO_ROOT / "paper" / "figures" / "main"

LABEL_ONLY_STEMS = {  # size -> dev-selected label-only checkpoint (Table 1's dagger rows)
    "0.6b": ("test-06b-mimic-icd2", 4),
    "8b": ("test-8b-mimic-icd2", 4),
    "14b": ("test-14b-mimic-icd2", 2),
    "32b": ("test-32b-mimic-icd2", 2),
}
# Grey / blue / orange: the paper's one palette (checkpoint_plots.LORA_COLOR blue, as in the
# ablation figure), no hatching (2026-11-20).
LABEL_ONLY_STYLE = dict(facecolor="#4C72B0")

METRIC = "ICD F1 Macro"
PANEL_TITLE = "ICD codes: macro-F1"
PANEL_YLABEL = "macro-F1 (%)"
FIGSIZE = (4.2, 2.15)  # ~ the 1.7 aspect the paper's \columnwidth slot already had
OUT_STEM = cfg.OUT_STEM + "_macro"


def _load():
    df = pd.read_csv(TEST_CSV)
    if "seed" not in df.columns:
        df["seed"] = 42
    test = df[df["is_test"] == True]  # noqa: E712
    base = test[(test["is_base"] == True) & (test["is_external"] != True)]  # noqa: E712
    full = test[(test["mode"] == "full") & (test["is_external"] != True)]  # noqa: E712
    return base, full


def _label_only(sizes) -> dict:
    """{size: (mean, std)} of METRIC over the seed-42 run and its two eval repeats."""
    raw = pd.read_csv(RAW_CSV, index_col=0)
    out = {}
    for size in sizes:
        stem, ep = LABEL_ONLY_STEMS[size]
        rows = [f"{stem}-e{ep}"] + [f"{stem}-seed{n}-e{ep}-seed{n}" for n in (43, 44)]
        vals = raw.loc[rows, METRIC]
        out[size] = (float(vals.mean()), float(vals.std(ddof=1)))
    return out


def _training_seeds_8b() -> dict:
    """{arm: (mean, std)} of METRIC over the three 8B training seeds."""
    raw = pd.read_csv(RAW_CSV, index_col=0)
    return {arm: (float(raw.loc[rows, METRIC].mean()), float(raw.loc[rows, METRIC].std(ddof=1)))
            for arm, rows in TRAINING_SEEDS_8B.items()}


def plot(out_dir: Path = OUT_DIR):
    base, full = _load()
    sizes = sorted(full["model_size"].dropna().unique(), key=_size_sort_key)
    base_agg = _agg_seeds_by_size(base)
    full_agg = _agg_seeds_by_size(full)
    label_only = _label_only(sizes)
    seeds_8b = _training_seeds_8b()
    label_only["8b"] = seeds_8b["label_only"]

    x = np.arange(len(sizes), dtype=float)
    fig, ax = plt.subplots(figsize=FIGSIZE)

    vals = []
    w = cfg.BAR_W * 2 / 3  # three bars fill the slot two bars used to
    for i, size in enumerate(sizes):
        group = [(*_bar_mean_err(base_agg, size, METRIC), dict(color=cfg.BASE_COLOR)),
                 (*label_only[size], LABEL_ONLY_STYLE),
                 (*(seeds_8b["merlin"] if size == "8b" else _bar_mean_err(full_agg, size, METRIC)),
                  dict(color=cfg.FULL_COLOR))]
        for j, (v, err, style) in enumerate(group):
            kw = dict(**style, zorder=3)
            if err:
                kw.update(yerr=err, error_kw=ERROR_BAR_KW)
            ax.bar(x[i] + (j - 1) * w, v, w * 0.92, **kw)
            vals.append(v + (err or 0))

    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in sizes], fontsize=8.5)
    ax.set_xlim(-0.6, len(sizes) - 0.4)
    # ax.set_title(PANEL_TITLE, fontsize=10)
    ax.set_ylabel(PANEL_YLABEL, fontsize=9)
    ax.set_ylim(0, max(vals) * 1.18 if vals else 1)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.5, zorder=0)

    handles = [plt.Rectangle((0, 0), 1, 1, color=cfg.BASE_COLOR, label="untuned base"),
               plt.Rectangle((0, 0), 1, 1, **LABEL_ONLY_STYLE, label="+ label-only"),
               plt.Rectangle((0, 0), 1, 1, color=cfg.FULL_COLOR, label="+ MERLIN")]
    fig.legend(handles=handles, fontsize=8.5, ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, 1.05), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext_ in ("png", "pdf"):
        fig.savefig(out_dir / f"{OUT_STEM}.{ext_}", dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"main figure (macro only): saved {OUT_STEM} to {out_dir}")


if __name__ == "__main__":
    plot()
