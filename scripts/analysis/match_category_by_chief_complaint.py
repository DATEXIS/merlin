"""
Match-category quality breakdown per chief complaint, from data/results/gen_data/combined.pq.

match_category (see src/preprocessing/note_ranking.py::categorize):
    0  exact match
    1  near match
    2  fuzzy match
    3  anything else
   -1  not found in predictions (should have been filtered out pre-generation)

Run from repo root:  python scripts/analysis/match_category_by_chief_complaint.py
"""
import matplotlib.pyplot as plt
import pandas as pd

# --- print sizing -------------------------------------------------------------
# The figure is embedded at 0.99\columnwidth in a two-column ACL/EACL layout,
# i.e. ~3.3in. Drawing it at 9in and letting LaTeX scale it down shrank every
# label by ~2.7x. Draw at the final size instead (1:1, no downscaling) and set
# fonts in true printed points. 2026-08-04.
COL_WIDTH_IN = 3.3
FIG_SIZE = (COL_WIDTH_IN, 2.45)
FS_TICK = 7      # chief-complaint / axis tick labels
FS_LABEL = 7.5   # x-axis label
FS_LEGEND = 6.5  # legend entries
FS_BARTEXT = 5.5  # in-bar counts
MIN_LABEL_SHARE = 0.09  # only print a count if the segment is wide enough for it

COMBINED_PATH = "data/results/gen_data/combined.pq"
CATEGORY_ORDER = [0, 1, 2, 3, -1]
CATEGORY_LABELS = {0: "0 exact", 1: "1 near", 2: "2 fuzzy", 3: "3 other", -1: "-1 unmatched"}
CATEGORY_COLORS = {0: "#2c7fb8", 1: "#7fcdbb", 2: "#edf8b1", 3: "#feb24c", -1: "#e31a1c"}

df = pd.read_parquet(COMBINED_PATH, columns=["hadm_id", "Chief Complaint", "match_category"])
# combined.pq has one row per (note, gen_model) -- 3 gen_models per note -- but
# match_category and Chief Complaint are properties of the note, not the model.
# Dedupe to one row per hadm_id so the figure counts notes, not note x model.
df = df.drop_duplicates(subset="hadm_id")

# --- Table: counts + row-% per chief complaint x match_category -----------------
counts = pd.crosstab(df["Chief Complaint"], df["match_category"])
counts = counts.reindex(columns=[c for c in CATEGORY_ORDER if c in counts.columns])
counts["total"] = counts.sum(axis=1)

pct = counts.drop(columns="total").div(counts["total"], axis=0).mul(100).round(1)
pct.columns = [f"{c}_%" for c in pct.columns]

table = pd.concat([counts, pct], axis=1).sort_values("total", ascending=False)
print(table)
table.to_csv("data/results/eval/summary/match_category_by_chief_complaint.csv")

# --- Diagram: 100%-stacked bar of match_category share per chief complaint ------
share = counts.drop(columns="total").div(counts["total"], axis=0).sort_values(0)
raw = counts.drop(columns="total").loc[share.index]  # same row order, absolute counts for labels

fig, ax = plt.subplots(figsize=FIG_SIZE)
bottom = pd.Series(0.0, index=share.index)
for cat in CATEGORY_ORDER:
    if cat not in share.columns:
        continue
    bars = ax.barh(share.index, share[cat], left=bottom, label=CATEGORY_LABELS[cat],
                    color=CATEGORY_COLORS[cat], height=0.75)
    for bar, cc in zip(bars, share.index):
        n = raw.loc[cc, cat]
        # At column width a thin segment can't hold its count without
        # overlapping its neighbours, so label only the wide ones.
        if n == 0 or bar.get_width() < MIN_LABEL_SHARE:
            continue
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_y() + bar.get_height() / 2,
                f"{n:,}", ha="center", va="center", fontsize=FS_BARTEXT)
    bottom += share[cat]

ax.set_xlim(0, 1)
ax.set_xlabel("Share of rows", fontsize=FS_LABEL)
ax.tick_params(axis="both", labelsize=FS_TICK, length=2, pad=1.5)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
# Title lives in the LaTeX caption; a Matplotlib title here would only eat
# vertical space and duplicate it. Legend goes above the axes in one row so it
# doesn't steal width from the bars at column size.
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=5, frameon=False,
          fontsize=FS_LEGEND, handlelength=1.0, handletextpad=0.4,
          columnspacing=0.9, borderpad=0.1)
fig.tight_layout()
fig.savefig("paper/figures/dataset_analyses/match_category_by_chief_complaint.png",
            dpi=400, bbox_inches="tight")
fig.savefig("paper/figures/dataset_analyses/match_category_by_chief_complaint.pdf",
            bbox_inches="tight")
