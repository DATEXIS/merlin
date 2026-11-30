"""
WikiDoc mapping attrition (ARR R1 W4).

Rebuilds the pre-mapping candidate frame of scripts/data/run_preprocessing.py
(ICD-10, hosp, chief complaint matched to one of the seven complaints), reruns the
WikiDoc mapping (SBERT rank + ICD-regex rank -> match_category) and applies the same
retention rule (<=1 for abdominal pain / dyspnea, <=2 otherwise, never -1). Then
compares excluded vs retained candidates.

Unit of analysis: (admission, chief complaint) candidate pairs, as in the pipeline.
An admission can be a candidate under several complaints; the admission-level view
counts an admission as excluded only if it fails mapping under every complaint.

Age is not available locally (needs MIMIC-IV hosp/patients.csv anchor_age); sex
comes from the discharge-note header, admission descriptors from admissions.csv.

Run from repo root:  python scripts/analysis/wikidoc_attrition.py
"""
import ast
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
try:  # note_ranking imports seaborn only for its plot helper
    import seaborn  # noqa: F401
except ImportError:
    import types
    sys.modules["seaborn"] = types.ModuleType("seaborn")

from src.exp_args import ExpArgs
from src.preprocessing.chief_complaint_mapping import (
    add_system_and_chief_complaints_to_notes, extract_chief_complaint)
from src.preprocessing.disease_mapping import add_primary_diagnosis_column, add_disease_columns
from src.preprocessing.note_ranking import (
    add_rank_columns, calculate_disease_cossim_rank, match_disease_from_codes)
from src.utils import load_diseases_for_chief_complaint

CHIEF_COMPLAINTS = ['abdominal pain', 'back pain', 'chest pain', 'cough', 'diarrhea', 'dyspnea', 'headache']
FREQUENT_CCS = {'abdominal pain', 'dyspnea'}
CACHE_PATH = "data/results/eval/summary/wikidoc_mapping_candidates.pq"
OUT_DIR = "data/results/eval/summary"
COMBINED_PATH = "data/results/gen_data/combined.pq"
ADMISSIONS_PATH = "data/mimic-iv/lab_data/admissions.csv"

ICD10_CHAPTERS = [  # (first code, last 3-char code inclusive, label)
    ("A00", "B99", "I Infectious"), ("C00", "D49", "II Neoplasms"), ("D50", "D89", "III Blood/immune"),
    ("E00", "E89", "IV Endocrine/metabolic"), ("F01", "F99", "V Mental"), ("G00", "G99", "VI Nervous"),
    ("H00", "H59", "VII Eye"), ("H60", "H95", "VIII Ear"), ("I00", "I99", "IX Circulatory"),
    ("J00", "J99", "X Respiratory"), ("K00", "K95", "XI Digestive"), ("L00", "L99", "XII Skin"),
    ("M00", "M99", "XIII Musculoskeletal"), ("N00", "N99", "XIV Genitourinary"), ("O00", "O9A", "XV Pregnancy"),
    ("P00", "P96", "XVI Perinatal"), ("Q00", "Q99", "XVII Congenital"), ("R00", "R99", "XVIII Symptoms/signs"),
    ("S00", "T88", "XIX Injury/poisoning"), ("V00", "Y99", "XX External causes"), ("Z00", "Z99", "XXI Health status"),
    ("U00", "U85", "XXII Special purposes"),
]


def icd_chapter(code) -> str:
    if not isinstance(code, str) or not code:
        return "unknown"
    c3 = code[:3].upper()
    for lo, hi, label in ICD10_CHAPTERS:
        if lo <= c3 <= hi:
            return label
    return "unknown"


def load_candidates() -> pd.DataFrame:
    """ICD-10 hosp notes (all splits) with discharge note, cc_list and diagnose_string."""
    exp_args = ExpArgs()
    discharge = pd.concat([
        pd.read_parquet(exp_args.get_mimic_note_path('discharge', s, 10, 'hosp'))[['hadm_id', 'text']]
        for s in ['train', 'dev', 'test']]).rename(columns={'text': 'discharge_note'})
    frames = []
    for split in ['train', 'dev', 'test']:
        adm = pd.read_parquet(exp_args.get_mimic_note_path('admission', split, 10, 'hosp'))
        adm = adm.merge(discharge, on='hadm_id', how='left')
        adm['split'] = split
        frames.append(adm[['subject_id', 'hadm_id', 'LONG_CODES', 'discharge_note', 'split']])
    notes = pd.concat(frames, ignore_index=True).rename(columns={'LONG_CODES': 'ICD_CODES'})
    notes['ICD_CODES'] = notes['ICD_CODES'].apply(lambda x: list(x) if x is not None else [])
    print(f"ICD-10 hosp notes: {len(notes)}")

    cc_df = pd.read_csv('data/medical_schemes/cc_synonyms_systems.csv')
    cc_with_synonyms = dict(zip(cc_df['chief_complaint'], cc_df['synonyms'].map(ast.literal_eval)))
    cc_system_map = dict(zip(cc_df['chief_complaint'], cc_df['systems']))
    notes['cc_string'] = notes['discharge_note'].apply(extract_chief_complaint)
    annotated = add_system_and_chief_complaints_to_notes(notes, cc_with_synonyms, cc_system_map)
    add_primary_diagnosis_column(annotated)
    return annotated


def map_candidates(annotated: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cc in CHIEF_COMPLAINTS:
        sub = annotated[annotated['cc_list'].apply(lambda l: cc in l)].copy()
        wikidoc_df = load_diseases_for_chief_complaint(ExpArgs(), cc)
        add_disease_columns(sub, wikidoc_df)
        work = sub.copy()
        add_rank_columns(sub, wikidoc_df, False)
        # keep the two ranks for the exclusion-reason breakdown
        match_disease_from_codes(work, wikidoc_df)
        calculate_disease_cossim_rank(work)
        sub['disease_icd_rank'] = work['disease_icd_rank'].values
        sub['disease_cossim_rank'] = work['disease_cossim_rank'].values
        sub['Chief Complaint'] = cc
        sub['n_wikidoc_diseases'] = len(wikidoc_df)
        rows.append(sub[['subject_id', 'hadm_id', 'split', 'Chief Complaint', 'ICD_CODES', 'discharge_note',
                         'diagnose_string', 'disease', 'match_category', 'disease_icd_rank',
                         'disease_cossim_rank', 'n_wikidoc_diseases', 'cc_list']])
        print(f"{cc}: {len(sub)} candidates")
    out = pd.concat(rows, ignore_index=True)
    out['cc_list'] = out['cc_list'].apply(list)
    return out


def exclusion_reason(r) -> str:
    if r['retained']:
        return 'retained'
    if r['disease_icd_rank'] == -1:
        return 'no discharge code in WikiDoc list'
    if r['match_category'] == 3:
        return 'code matched, rank > 2 (worse than fuzzy)'
    return 'fuzzy match, not admitted for this complaint'  # category 2 under the <=1 rule


def main():
    if os.path.exists(CACHE_PATH):
        cand = pd.read_parquet(CACHE_PATH)
    else:
        cand = map_candidates(load_candidates())
        cand.drop(columns=['discharge_note']).to_parquet(CACHE_PATH, index=False)
        cand = pd.read_parquet(CACHE_PATH)

    max_rank = cand['Chief Complaint'].map(lambda c: 1 if c in FREQUENT_CCS else 2)
    cand['retained'] = (cand['match_category'] >= 0) & (cand['match_category'] <= max_rank)
    cand['reason'] = cand.apply(exclusion_reason, axis=1)
    cand['primary_chapter'] = cand['ICD_CODES'].apply(lambda c: icd_chapter(c[0]) if len(c) else 'unknown')
    cand['n_codes'] = cand['ICD_CODES'].apply(len)
    cand['has_diag_string'] = cand['diagnose_string'].notna()
    cand['n_cc'] = cand['cc_list'].apply(len)

    # sex from the discharge-note header (not cached with the note text -> reload once)
    exp_args = ExpArgs()
    dis = pd.concat([pd.read_parquet(exp_args.get_mimic_note_path('discharge', s, 10, 'hosp'))[['hadm_id', 'text']]
                     for s in ['train', 'dev', 'test']])
    dis['sex'] = dis['text'].str.extract(r'Sex:\s*([MF])', expand=False).fillna('unknown')
    cand = cand.merge(dis[['hadm_id', 'sex']].drop_duplicates('hadm_id'), on='hadm_id', how='left')

    adm = pd.read_csv(ADMISSIONS_PATH, usecols=['hadm_id', 'admittime', 'dischtime', 'admission_type',
                                                'insurance', 'hospital_expire_flag'])
    adm['los_days'] = (pd.to_datetime(adm['dischtime']) - pd.to_datetime(adm['admittime'])).dt.total_seconds() / 86400
    cand = cand.merge(adm[['hadm_id', 'los_days', 'admission_type', 'insurance', 'hospital_expire_flag']],
                      on='hadm_id', how='left')

    # ---- 1. attrition per complaint -------------------------------------------------
    per_cc = cand.groupby('Chief Complaint').agg(candidates=('hadm_id', 'size'), retained=('retained', 'sum'))
    per_cc.loc['all (pairs)'] = per_cc.sum()
    per_cc['excluded'] = per_cc['candidates'] - per_cc['retained']
    per_cc['excluded_%'] = (100 * per_cc['excluded'] / per_cc['candidates']).round(1)
    reasons = pd.crosstab(cand['Chief Complaint'], cand['reason'])
    reasons.loc['all (pairs)'] = reasons.sum()
    per_cc = per_cc.join(reasons.drop(columns='retained', errors='ignore'))

    adm_level = cand.groupby('hadm_id')['retained'].any()
    per_cc.loc['all (unique admissions)', ['candidates', 'retained']] = [len(adm_level), adm_level.sum()]
    per_cc.loc['all (unique admissions)', 'excluded'] = len(adm_level) - adm_level.sum()
    per_cc.loc['all (unique admissions)', 'excluded_%'] = round(100 * (1 - adm_level.mean()), 1)

    # final dataset cross-check
    final = pd.read_parquet(COMBINED_PATH, columns=['hadm_id', 'Chief Complaint']).drop_duplicates('hadm_id')
    key = cand.set_index(['hadm_id', 'Chief Complaint'])['retained']
    fk = pd.MultiIndex.from_frame(final[['hadm_id', 'Chief Complaint']])
    found = fk.isin(key.index)
    print(f"\nfinal dataset rows: {len(final)}; found in candidate frame: {found.sum()}; "
          f"of those marked retained: {key.reindex(fk[found]).sum()}")
    per_cc = per_cc.join(final.groupby('Chief Complaint').size().rename('in_final_dataset'))
    per_cc.loc['all (pairs)', 'in_final_dataset'] = len(final)

    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print("\n=== Attrition at WikiDoc mapping ===")
    print(per_cc)
    per_cc.to_csv(f"{OUT_DIR}/wikidoc_attrition_by_complaint.csv")

    # ---- 2. retained vs excluded characteristics -----------------------------------
    grp = cand['retained'].map({True: 'retained', False: 'excluded'})
    num = cand.groupby(grp).agg(
        n=('hadm_id', 'size'),
        female_pct=('sex', lambda s: 100 * (s == 'F').mean()),
        los_median_days=('los_days', 'median'),
        in_hosp_death_pct=('hospital_expire_flag', lambda s: 100 * s.mean()),
        emergency_pct=('admission_type', lambda s: 100 * s.fillna('').str.contains('EMER').mean()),
        n_codes_median=('n_codes', 'median'),
        multi_complaint_pct=('n_cc', lambda s: 100 * (s > 1).mean()),
        diag_section_found_pct=('has_diag_string', lambda s: 100 * s.mean()),
    ).round(1).T
    print("\n=== Retained vs excluded (candidate pairs) ===")
    print(num)
    num.to_csv(f"{OUT_DIR}/wikidoc_attrition_characteristics.csv")

    chap = pd.crosstab(cand['primary_chapter'], grp, normalize='columns').mul(100).round(1)
    chap['excluded_minus_retained_pp'] = (chap['excluded'] - chap['retained']).round(1)
    chap = chap.sort_values('excluded', ascending=False)
    print("\n=== Primary (first-listed) ICD-10 chapter, % of group ===")
    print(chap)
    chap.to_csv(f"{OUT_DIR}/wikidoc_attrition_icd_chapter.csv")

    # standardized mean differences for a compact "do they differ" statement
    def smd(a, b):
        a, b = a.dropna().astype(float), b.dropna().astype(float)
        return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
    ex, re_ = cand[~cand['retained']], cand[cand['retained']]
    print("\nSMD excluded-vs-retained: "
          f"female {smd(ex['sex'].eq('F'), re_['sex'].eq('F')):.2f}, "
          f"LOS {smd(np.log1p(ex['los_days']), np.log1p(re_['los_days'])):.2f} (log), "
          f"death {smd(ex['hospital_expire_flag'], re_['hospital_expire_flag']):.2f}, "
          f"n_codes {smd(ex['n_codes'], re_['n_codes']):.2f}")


if __name__ == "__main__":
    main()
