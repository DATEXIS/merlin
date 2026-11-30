"""Build the MIMIC-IV-Ext-MERLIN-DDx PhysioNet release from the per-model gen_data files.

Two tables, both CSV compressed with xz:
  admissions.csv.xz  one row per admission: note, labs, labels, WikiDoc mapping
  traces.csv.xz      one row per admission x generator x stage: response,
                     structured output, verifier score, acceptance flag
plus code/ (prompt rebuild) and README.md from paper/physionet/.

Discharge notes are deliberately left out: they are verbatim MIMIC-IV-Note and
users get them from the parent dataset via hadm_id.

Prompts are not shipped (~80 MB compressed): code/rebuild_prompts.py rebuilds
them byte for byte from the released columns plus the repo's
data/medical_schemes/, and export_release asserts this for every trace on the
written files. The WikiDoc schemas (CC BY-SA 3.0) stay in the code repository.

Known defect, documented in the release README: in many generation runs the V3/V4
prompt's lab block is the literal string "nan" although the admission has labs
in the 12 h window. Traces carry that lab block verbatim (`prompt_labs`) and a
`labs_in_prompt` flag, and the admissions table
carries labs recomputed from MIMIC-IV labevents. Where a prompt does contain
labs, it holds the same items as the recomputation (order may differ).
"""
import ast
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.postprocessing.build_instructions import GEN_THRESHOLDS, _parse_json
from src.preprocessing.lab_extraction import add_lab_data_to_notes

GENERATORS = ["Qwen3-32B", "medgemma-27b-it", "Llama-3.3-70B-Instruct"]

STAGES = {
    1: ("symptom_extraction", "normdot"),
    2: ("diagnosis_ranking", "reciprocal_rank"),
    3: ("lab_based_reranking", "reciprocal_rank"),
    4: ("icd_code_prediction", "micro_f1"),
}

ADMISSION_COLUMNS = {
    "subject_id": "subject_id",
    "hadm_id": "hadm_id",
    "split": "split",
    "Chief Complaint": "chief_complaint",
    "admission_note": "admission_note",
    "ICD_CODES": "icd10_codes",
    "diagnose_string": "discharge_diagnosis",
    "disease": "wikidoc_disease",
    "match_category": "wikidoc_match_category",
    "diseases": "wikidoc_candidate_diseases",
    "diseases_cossim_scores": "wikidoc_candidate_cossim",
    "disease_vector": "wikidoc_symptom_vector",
}

# Admission-level fields that must be identical across the three generator files.
# `labs` is excluded: it is inconsistent across runs (see module docstring).
SHARED_CHECK_COLUMNS = ["subject_id", "split", "Chief Complaint", "admission_note", "disease", "match_category"]

LAB_STAGES = (3, 4)
# Template layout: "...Time\n{laboratory_results}\n\n### ...". Captured verbatim (no strip).
LAB_BLOCK = re.compile(r"### Laboratory Results at Admission Time\n(.*?)\n\n###", re.S)
NO_LABS_TEXT = "No laboratory results available."


# ── High level ────────────────────────────────────────────────────────────────

def export_release(gen_data_dir: Path, schemes_dir: Path, release_src_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_model = {m: pd.read_parquet(gen_data_dir / f"{m}.pq") for m in GENERATORS}
    check_admissions_agree(per_model)

    labs = recompute_labs(per_model[GENERATORS[0]]["hadm_id"])
    admissions = build_admissions(per_model[GENERATORS[0]], labs)
    traces = pd.concat([build_traces(df, m, labs) for m, df in per_model.items()], ignore_index=True)

    shutil.copytree(release_src_dir / "code", out_dir / "code", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(release_src_dir / "README.md", out_dir / "README.md")

    stored_prompts = traces[["hadm_id", "generator", "stage", "prompt"]]
    traces = traces.drop(columns="prompt")
    write_xz_csv(admissions, out_dir / "admissions.csv")
    write_xz_csv(traces, out_dir / "traces.csv")
    check_prompts_rebuild(out_dir, schemes_dir, stored_prompts)
    print_summary(admissions, traces)


# ── Tables ────────────────────────────────────────────────────────────────────

def check_admissions_agree(per_model: dict[str, pd.DataFrame]) -> None:
    ref = per_model[GENERATORS[0]].set_index("hadm_id").sort_index()
    for model, df in per_model.items():
        other = df.set_index("hadm_id").sort_index()
        assert ref.index.equals(other.index), f"{model}: hadm_id set differs"
        for col in SHARED_CHECK_COLUMNS:
            assert ref[col].equals(other[col]), f"{model}: column {col} differs"


def recompute_labs(hadm_ids: pd.Series) -> pd.Series:
    """Labs within 12 h of admission, hadm_id-indexed, NaN where there are none."""
    return add_lab_data_to_notes(hadm_ids.to_frame(), hours=12).set_index("hadm_id")["labs"]


def build_admissions(df: pd.DataFrame, labs: pd.Series) -> pd.DataFrame:
    out = df[list(ADMISSION_COLUMNS)].rename(columns=ADMISSION_COLUMNS)
    out.insert(out.columns.get_loc("admission_note") + 1, "labs_first_12h", out["hadm_id"].map(labs))
    for col in ["icd10_codes", "wikidoc_candidate_diseases", "wikidoc_symptom_vector"]:
        out[col] = out[col].map(lambda a: json.dumps([_to_py(x) for x in a]))
    out["wikidoc_candidate_cossim"] = out["wikidoc_candidate_cossim"].map(
        lambda a: json.dumps([round(float(x), 4) for x in a]))
    return out.sort_values("hadm_id").reset_index(drop=True)


def build_traces(df: pd.DataFrame, model: str, labs: pd.Series) -> pd.DataFrame:
    has_labs = df["hadm_id"].map(labs).notna()
    stages = [build_stage(df, model, v, has_labs) for v in STAGES]
    return pd.concat(stages, ignore_index=True)


def build_stage(df: pd.DataFrame, model: str, v: int, has_labs: pd.Series) -> pd.DataFrame:
    name, metric = STAGES[v]
    parsed = df[f"v{v}_json"].map(_parse_json)
    score = df[f"v{v}_score"]
    return pd.DataFrame({
        "hadm_id": df["hadm_id"],
        "generator": model,
        "stage": v,
        "stage_name": name,
        "verifier_metric": metric,
        "threshold": GEN_THRESHOLDS[v],
        "verifier_score": score,
        "accepted": is_accepted(parsed, score, GEN_THRESHOLDS[v]),
        "labs_in_prompt": classify_prompt_labs(df[f"v{v}_prompt"], has_labs) if v in LAB_STAGES else None,
        "prompt_labs": df[f"v{v}_prompt"].map(lambda p: LAB_BLOCK.search(p).group(1))
        if v in LAB_STAGES else None,
        "candidate_scores": df[f"all_v{v}_scores"].map(candidate_scores_json),
        "prompt": df[f"v{v}_prompt"],
        "response": df[f"v{v}_text"],
        "structured_output": parsed.map(lambda o: None if o is None else json.dumps(o, ensure_ascii=False)),
        "predictions": df[f"v{v}_preds"].map(lambda s: json.dumps(_parse_json(s))),
    })


def candidate_scores_json(s: str | None) -> str | None:
    """'[0.25, nan, ...]' -> '[0.25, null, ...]'. None (no stage record) stays None."""
    if s is None:
        return None
    return json.dumps([None if x is None else float(x) for x in ast.literal_eval(s.replace("nan", "None"))])


def is_accepted(parsed: pd.Series, score: pd.Series, threshold: float) -> pd.Series:
    """Same rule as build_instructions._render_row's keep_trace."""
    return parsed.notna() & score.notna() & (score > 0) & (score >= threshold)


def classify_prompt_labs(prompts: pd.Series, has_labs: pd.Series) -> pd.Series:
    """present: prompt shows the labs | missing: admission has labs but the prompt
    shows "nan" | none: admission has no labs in the window (prompt shows "nan" or
    the no-labs sentence)."""
    block = prompts.map(lambda p: LAB_BLOCK.search(p).group(1).strip())
    shown = ~block.isin(["nan", NO_LABS_TEXT])
    assert not (shown & ~has_labs).any(), "prompt shows labs for an admission without labs"
    assert not ((block == NO_LABS_TEXT) & has_labs).any(), "no-labs sentence for an admission with labs"
    return pd.Series(np.select([shown, has_labs], ["present", "missing"], "none"), index=prompts.index)


def check_prompts_rebuild(release_dir: Path, schemes_dir: Path, stored: pd.DataFrame) -> None:
    """Rebuild prompts from the written release with the shipped script and
    require byte equality with the stored prompts."""
    rebuild = _load_module(release_dir / "code" / "rebuild_prompts.py")
    admissions, traces = rebuild.load_release(release_dir)
    rebuilt = rebuild.rebuild_prompts(admissions, traces, schemes_dir)
    merged = stored.merge(rebuilt, on=["hadm_id", "generator", "stage"], suffixes=("_stored", "_rebuilt"),
                          validate="one_to_one")
    assert len(merged) == len(stored), "rebuild is missing traces"
    mismatch = merged[merged.prompt_stored != merged.prompt_rebuilt]
    print(f"  prompt rebuild: {len(merged) - len(mismatch):,}/{len(merged):,} exact")
    assert mismatch.empty, mismatch.groupby(["generator", "stage"]).size()


def _load_module(path: Path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Files ─────────────────────────────────────────────────────────────────────

def write_xz_csv(df: pd.DataFrame, csv_path: Path) -> None:
    df.to_csv(csv_path, index=False)
    subprocess.run(["xz", "-9e", "-T0", "-f", str(csv_path)], check=True)
    print(f"  wrote {csv_path}.xz ({(csv_path.parent / (csv_path.name + '.xz')).stat().st_size / 1e6:.1f} MB)")


def print_summary(admissions: pd.DataFrame, traces: pd.DataFrame) -> None:
    print(f"\nadmissions: {len(admissions):,}  {admissions.split.value_counts().to_dict()}")
    print(f"traces: {len(traces):,}  scored: {traces.verifier_score.notna().sum():,}  "
          f"accepted: {traces.accepted.sum():,}")
    train_ids = set(admissions.loc[admissions.split == "train", "hadm_id"])
    train = traces[traces.hadm_id.isin(train_ids)]
    print(f"train accepted: {train.accepted.sum():,}")
    print(f"admissions with labs: {admissions.labs_first_12h.notna().sum():,}")
    print(traces.groupby(["stage", "generator"]).labs_in_prompt.value_counts().unstack().fillna(0).astype(int))
    print(traces.groupby(["stage", "generator"]).accepted.mean().unstack().round(3))


# ── PHI screening ─────────────────────────────────────────────────────────────

PHI_PATTERNS = {
    "date_slash": r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
    "date_iso": r"\b(?:19|20|21)\d{2}-\d{2}-\d{2}\b",
    "phone": r"\b\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b",
    "email": r"\b[\w.+-]+@[\w-]+\.[\w.]+\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "mrn_like": r"\b(?:MRN|Unit No|Medical Record)\b[^\n]{0,20}\d{5,}",
    "titled_name": r"\b(?:Mr|Mrs|Ms|Dr)\.? [A-Z][a-z]+\b",
}


def screen_phi(release_dir: Path, report_path: Path) -> pd.DataFrame:
    """Count regex hits per column and dump up to 30 example contexts per pattern."""
    admissions = pd.read_csv(release_dir / "admissions.csv.xz")
    traces = pd.read_csv(release_dir / "traces.csv.xz", usecols=["hadm_id", "generator", "stage", "response",
                                                                  "structured_output"])
    columns = {
        "admissions.admission_note": admissions["admission_note"],
        "admissions.discharge_diagnosis": admissions["discharge_diagnosis"],
        "traces.response": traces["response"],
        "traces.structured_output": traces["structured_output"],
    }
    rows, examples = [], []
    for col_name, series in columns.items():
        text = series.fillna("").astype(str)
        for pat_name, pat in PHI_PATTERNS.items():
            hits = text.str.findall(pat)
            n_rows = int(hits.map(len).gt(0).sum())
            rows.append({"column": col_name, "pattern": pat_name, "rows_with_hit": n_rows})
            for i in hits[hits.map(len) > 0].index[:30]:
                m = re.search(pat, text[i])
                examples.append({"column": col_name, "pattern": pat_name, "row": i,
                                 "context": text[i][max(0, m.start() - 60): m.end() + 60]})
    counts = pd.DataFrame(rows)
    pd.DataFrame(examples).to_csv(report_path, index=False)
    return counts


def _to_py(x):
    return x.item() if isinstance(x, np.generic) else x
