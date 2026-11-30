"""ARR R2 W3: paired case-level bootstrap for the final-ICD-only filtering control.

Headline (test-8b-full-e3) vs V4-only (test-8b-v4only-icd2-e4) vs label-only
(test-8b-mimic-icd2-e4), on ICD macro-F1 and V2 Recall@1. Reuses
src/eval/bootstrap_icd_deltas helpers so the ICD metric matches the paper's.
Resamples admissions, NOT training seeds (test-set sampling only; training-seed variance is reported separately).

Run from the repo root:  python scripts/analysis/bootstrap_v4only_deltas.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd
from src.eval.bootstrap_icd_deltas import macro_f1, load, safe_parse_list, convert_codes_to_short_codes, BASE_DIR

N_BOOT, SEED = 2000, 42
NAMES = {"merlin": "test-8b-full-e3", "v4only": "test-8b-v4only-icd2-e4", "label_only": "test-8b-mimic-icd2-e4"}

def pq(n): return BASE_DIR / f"eval_results_{n}" / f"eval_results_{n}.pq"

icd = {k: load(pq(v)) for k, v in NAMES.items()}
common = icd["merlin"].index
for df in icd.values(): common = common.intersection(df.index)
common = common.sort_values(); n = len(common)
print(f"common admissions: {n}")

gold = icd["merlin"].loc[common, "gold"].tolist()
pred = {k: np.array(df.loc[common, "pred"].tolist(), dtype=object) for k, df in icd.items()}
labels = set().union(*[set(g) for g in gold], *[set(p) for k in pred for p in pred[k]])
gold_arr = np.array(gold, dtype=object)
point = {k: 100*macro_f1(list(p), gold, labels=labels) for k, p in pred.items()}
print("macro-F1 point:", {k: round(v, 2) for k, v in point.items()})

# top-1 diagnosis hit per case (V2 Recall@1)
def top1(name):
    d = pd.read_parquet(pq(name), columns=["hadm_id", "disease", "v2_preds"]).set_index("hadm_id").loc[common]
    def hit(r):
        p = safe_parse_list(r["v2_preds"])
        return bool(p) and str(p[0]).strip().lower() == str(r["disease"]).strip().lower()
    return d.apply(hit, axis=1).to_numpy()
r1 = {k: top1(v) for k, v in NAMES.items()}
print("R@1 point:", {k: round(100*v.mean(), 2) for k, v in r1.items()})

rng = np.random.default_rng(SEED)
dm = {"merlin_minus_v4only": [], "v4only_minus_label_only": []}
dr = {"merlin_minus_v4only": [], "v4only_minus_label_only": []}
for _ in range(N_BOOT):
    idx = rng.integers(0, n, size=n); g = gold_arr[idx]
    f = {k: macro_f1(pred[k][idx], g, labels=labels) for k in pred}
    dm["merlin_minus_v4only"].append(f["merlin"] - f["v4only"])
    dm["v4only_minus_label_only"].append(f["v4only"] - f["label_only"])
    dr["merlin_minus_v4only"].append(r1["merlin"][idx].mean() - r1["v4only"][idx].mean())
    dr["v4only_minus_label_only"].append(r1["v4only"][idx].mean() - r1["label_only"][idx].mean())

print(f"\n{N_BOOT}-resample paired bootstrap (case-level, seed={SEED}):")
for label, dd, pt in (("ICD macro-F1", dm, point), ("V2 Recall@1", dr, {k: 100*v.mean() for k, v in r1.items()})):
    for key, vals in dd.items():
        a, b = key.split("_minus_"); v = np.array(vals)*100
        lo, hi = np.percentile(v, [2.5, 97.5])
        print(f"  {label:13s} {key:24s} point={pt[a]-pt[b]:+.2f}  95% CI=[{lo:+.2f}, {hi:+.2f}]")
