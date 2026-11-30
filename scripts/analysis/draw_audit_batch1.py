"""Draw batch 1 of the clinician trace audit: zero-shot vs rejection-sampled.

42 admissions = 7 chief complaints x 6, and within each complaint 3 drawn from
the V4 both-arms-top1-correct cell and 3 from the rest (so the code-matched
comparison has a protected cell while the batch stays representative).

Each admission yields two pairs -- V2 top-1 diagnosis rationale and V4 top-1 ICD
rationale -- giving 84 pairs. Arm->A/B position is randomised independently per
pair. Pairs are grouped by admission so the note is read once.
"""
import sys
import numpy as np, pandas as pd

N_PER_CC, N_MATCHED, SEED = 6, 3, 42
OUT = "data/annotation"


def main():
    rng = np.random.default_rng(SEED)
    cases = pd.read_parquet(f"{OUT}/trace_audit_cases.pq").set_index("hadm_id")
    items = pd.read_parquet(f"{OUT}/trace_audit_items.pq")
    gd = pd.read_parquet("data/results/gen_data/Qwen3-32B.pq", columns=["hadm_id", "disease"])
    confirmed = dict(zip(gd.hadm_id, gd.disease))

    top = items[items.is_top1].copy()
    v4 = top[top.stage == "V4"]
    matched = set(v4.pivot_table(index="hadm_id", columns="arm", values="in_gold", aggfunc="first")
                    .query("zs == True and loop == True").index)

    picked = []
    for cc, grp in cases.groupby("chief_complaint"):
        ids = list(grp.index)
        m = [h for h in ids if h in matched]
        r = [h for h in ids if h not in matched]
        picked += list(rng.choice(m, N_MATCHED, replace=False))
        picked += list(rng.choice(r, N_PER_CC - N_MATCHED, replace=False))
    rng.shuffle(picked)

    def one(h, stage, arm):
        s = top[(top.hadm_id == h) & (top.stage == stage) & (top.arm == arm)]
        return s.iloc[0] if len(s) else None

    rows = []
    for h in picked:
        c = cases.loc[h]
        for stage in ("V2", "V4"):
            a_row, b_row = one(h, stage, "zs"), one(h, stage, "loop")
            if a_row is None or b_row is None: continue
            zs_is_A = bool(rng.integers(2))
            A, B = (a_row, b_row) if zs_is_A else (b_row, a_row)
            key = "diagnosis" if stage == "V2" else "icd_code"
            rows.append({
                "hadm_id": h, "chief_complaint": c.chief_complaint, "stage": stage,
                "target_A": A[key], "reason_A": A.reason,
                "target_B": B[key], "reason_B": B.reason,
                "preference_A_B_equivalent": "",
                "A_Q1_evidence_grounded": "", "A_Q2_supports_target": "",
                "B_Q1_evidence_grounded": "", "B_Q2_supports_target": "",
                "rater_comment": "",
                "_A_arm": "zs" if zs_is_A else "loop",
                "_B_arm": "loop" if zs_is_A else "zs",
                "_zs_in_gold": a_row.in_gold, "_loop_in_gold": b_row.in_gold,
                "_v4_code_matched_cell": h in matched,
                "_zs_score": a_row.verifier_score, "_loop_score": b_row.verifier_score,
                "_loop_accepted": b_row.loop_accepted,
                "_confirmed_diagnosis": confirmed.get(h),
                "_words_A": len(str(A.reason).split()), "_words_B": len(str(B.reason).split()),
            })

    df = pd.DataFrame(rows)
    order = {h: i for i, h in enumerate(picked)}
    df = df.sort_values(["hadm_id", "stage"], key=lambda s: s.map(order) if s.name == "hadm_id" else s)
    df.insert(0, "pair_id", np.arange(1, len(df) + 1))

    vis = [c for c in df.columns if not c.startswith("_")]
    df[vis].to_csv(f"{OUT}/audit_batch1_blinded.csv", index=False)
    df.to_csv(f"{OUT}/audit_batch1_keyed.csv", index=False)
    cases.loc[picked, ["chief_complaint", "admission_note"]].reset_index().to_csv(
        f"{OUT}/audit_batch1_notes.csv", index=False)

    print(f"{len(df)} pairs over {len(picked)} admissions "
          f"({df.stage.value_counts().to_dict()})")
    print("\nadmissions per chief complaint:")
    print(cases.loc[picked].chief_complaint.value_counts().to_string())
    print(f"\nV4 code-matched cell: {df[df.stage=='V4']._v4_code_matched_cell.sum()} of "
          f"{(df.stage=='V4').sum()} V4 pairs")
    print(f"zero-shot shown as A in {df._A_arm.eq('zs').mean():.0%} of pairs "
          f"(position randomised per pair)")
    print(f"median reason words: A {df._words_A.median():.0f}, B {df._words_B.median():.0f}")

if __name__ == "__main__":
    sys.exit(main())
