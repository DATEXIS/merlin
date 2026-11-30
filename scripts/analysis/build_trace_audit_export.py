"""Export the clinician trace-audit cohort: zero-shot vs rejection-sampled.

Same 350 annotated test admissions, same generator (Qwen3-32B), two arms:

  ZS    zero-shot        -- eval run test-32b-base (4 candidates, first valid JSON)
  LOOP  rejection-sampled -- gen_data (best of 30/round, up to 4 rounds)

Writes two parquet files for the annotation platform:
  trace_audit_cases.pq  -- 350 rows: note, gold codes, clinician labels, per-arm
                           verifier scores, loop outcome, full trace prose
  trace_audit_items.pq  -- long: one row per rateable rationale
                           (hadm_id, stage, arm, rank, code/diagnosis, reason)
"""
import ast, json, sys
import numpy as np, pandas as pd

sys.path.insert(0, ".")
from src.postprocessing.build_instructions import _convert_text_to_thinking, GEN_THRESHOLDS

R = "data/results/eval/runs/1_4"
ZS = f"{R}/eval_results_test-32b-base/eval_results_test-32b-base.pq"
GD = "data/results/gen_data/Qwen3-32B.pq"
ANN = "data/annotation/web_app_row_export_350.xlsx"
OUT = "data/annotation"


def parse(x):
    if x is None or isinstance(x, float): return None
    if isinstance(x, (list, dict)): return x
    try: return ast.literal_eval(x)
    except Exception:
        try: return json.loads(x)
        except Exception: return None


def short(c): return str(c).replace(".", "").strip().upper()[:3]


def entries(raw, stage):
    """Parsed JSON -> [(rank, key, reason)] in emission order."""
    obj = parse(raw)
    if not isinstance(obj, list): return []
    key = "icd_code" if stage == 4 else "name"
    out = []
    for i, e in enumerate(obj):
        if isinstance(e, dict) and e.get(key) is not None:
            out.append((i + 1, str(e[key]).strip(), str(e.get("reason", ""))))
    return out


def main():
    ann = pd.read_excel(ANN)
    cols = ["hadm_id", "subject_id", "split", "Chief Complaint", "admission_note", "ICD_CODES"]
    gcols = cols + [f"v{v}_{f}" for v in (2, 4) for f in ("score", "json", "text")]
    gd = pd.read_parquet(GD, columns=gcols)
    gd = gd[gd.hadm_id.isin(ann.hadm_id)].set_index("hadm_id")
    zs = pd.read_parquet(ZS, columns=["hadm_id"] + [f"v{v}_{f}" for v in (2, 4)
                                                    for f in ("score", "json", "text")]).set_index("hadm_id")
    ids = [h for h in ann.hadm_id if h in gd.index and h in zs.index]

    case_rows, item_rows = [], []
    for h in ids:
        g, z = gd.loc[h], zs.loc[h]
        gold_full = [str(c) for c in list(g["ICD_CODES"])]
        gold3 = sorted({short(c) for c in gold_full})
        a = ann[ann.hadm_id == h].iloc[0]

        c = {
            "hadm_id": h, "subject_id": g["subject_id"], "split": g["split"],
            "chief_complaint": g["Chief Complaint"], "admission_note": g["admission_note"],
            "gold_icd_full": gold_full, "gold_icd_3char": gold3,
            "konsti_selected_diseases": a.get("konsti_selected_diseases"),
            "roseli_selected_diseases": a.get("roseli_selected_diseases"),
            "jonas_selected_diseases": a.get("jonas_selected_diseases"),
            "discharge_diagnosis_text": a.get("discharge_diagnosis_text"),
            "icd_code_descriptions": a.get("icd_code_descriptions"),
        }
        for v in (2, 4):
            for arm, row in (("zs", z), ("loop", g)):
                s = row[f"v{v}_score"]
                c[f"{arm}_v{v}_score"] = float(s) if pd.notna(s) else np.nan
                c[f"{arm}_v{v}_prose"] = _convert_text_to_thinking(row[f"v{v}_text"])
            acc = pd.notna(g[f"v{v}_score"]) and g[f"v{v}_score"] > 0 and g[f"v{v}_score"] >= GEN_THRESHOLDS[v]
            c[f"loop_v{v}_accepted"] = bool(acc)
        case_rows.append(c)

        for v in (2, 4):
            for arm, row in (("zs", z), ("loop", g)):
                for rank, key, reason in entries(row[f"v{v}_json"], v):
                    item_rows.append({
                        "hadm_id": h, "chief_complaint": g["Chief Complaint"],
                        "stage": f"V{v}", "arm": arm, "rank": rank, "is_top1": rank == 1,
                        "icd_code" if v == 4 else "diagnosis": key,
                        "code_3char": short(key) if v == 4 else None,
                        "in_gold": (short(key) in set(gold3)) if v == 4 else None,
                        "reason": reason,
                        "verifier_score": float(row[f"v{v}_score"]) if pd.notna(row[f"v{v}_score"]) else np.nan,
                        "loop_accepted": c[f"loop_v{v}_accepted"],
                        "evidence_grounding_Q1": "", "clinical_support_Q2": "", "rater_comment": "",
                    })

    cases = pd.DataFrame(case_rows)
    items = pd.DataFrame(item_rows)
    cases.to_parquet(f"{OUT}/trace_audit_cases.pq", index=False)
    items.to_parquet(f"{OUT}/trace_audit_items.pq", index=False)
    items.to_csv(f"{OUT}/trace_audit_items.csv", index=False)

    print(f"cases: {len(cases)}  items: {len(items)}")
    print("\nitems by stage/arm:")
    print(items.groupby(["stage", "arm"]).size().to_string())
    print("\nV4 loop outcome over the cohort:",
          cases.loop_v4_accepted.value_counts().to_dict())
    v4 = items[items.stage == "V4"]
    print("\nV4 top-1 emitted code is in gold:")
    print(v4[v4.is_top1].groupby("arm").in_gold.agg(["size", "mean"]).round(3).to_string())
    print("\nV4 any GT-present predicted code, per admission:")
    cov = v4[v4.in_gold].groupby(["hadm_id", "arm"]).size().unstack(fill_value=0)
    print(f"  zs>0 and loop>0 (paired-eligible): {((cov.get('zs',0)>0)&(cov.get('loop',0)>0)).sum()} / {len(ids)}")
    print("\nV4 top-1 in gold in BOTH arms:",
          int(((v4[v4.is_top1].pivot_table(index='hadm_id', columns='arm', values='in_gold',
               aggfunc='first').fillna(False)).all(axis=1)).sum()), f"/ {len(ids)}")

if __name__ == "__main__":
    sys.exit(main())
