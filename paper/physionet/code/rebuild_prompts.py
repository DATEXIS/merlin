#!/usr/bin/env python3
"""Rebuild the exact generator prompts of MIMIC-IV-Ext-MERLIN-DDx.

Prompts are not shipped (they would double the release size); every input they
were built from is. This script reproduces the stored prompt of each trace
byte for byte:

    python rebuild_prompts.py <release_dir> <medical_schemes_dir> <out.csv>

writes hadm_id, generator, stage, prompt. Requires pandas and pyyaml.
<medical_schemes_dir> is data/medical_schemes/ of the code repository (the
WikiDoc-derived symptom and diagnosis schemas, CC BY-SA 3.0, not part of this
release).

Inputs per stage (generation-time templates in prompt_templates.py):
  V1  admission note + symptom schema of the chief complaint
  V2  admission note + WikiDoc differential of the chief complaint
  V3  admission note + V1 output + lab block + V2 output
  V4  admission note + lab block + V1 output + V3 output
The lab block is taken from traces.prompt_labs (verbatim, as the generator saw
it). The V2 prompt is the first-round prompt; see README, "Known issues".
"""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

import prompt_templates as T

MAX_PROMPT_CHARS = 25000  # generation-time truncation

DIAGNOSE_FORMAT_EXAMPLE = '''[
        {
            "name": "diagnosis_0",
            "reason": "Based on clinical evidence, diagnosis_0 is suspected."
        },
        {
            "name": "diagnosis_1",
            "reason": "Based on clinical evidence, diagnosis_1 is suspected."
        },
        ...
        {
            "name": "diagnosis_9",
            "reason": "Based on clinical evidence, diagnosis_9 is suspected."
        }
    ]'''

ICD_FORMAT_EXAMPLE = '''[
    {
        "icd_code": "icd_code_0",
        "reason": "Based on clinical evidence, icd_code_0 is suspected."
    },
    {
        "icd_code": "icd_code_1",
        "reason": "Based on clinical evidence, icd_code_1 is suspected."
    },
    ...
]'''


# ── High level ────────────────────────────────────────────────────────────────

def rebuild_prompts(admissions: pd.DataFrame, traces: pd.DataFrame, wikidoc_dir: Path) -> pd.DataFrame:
    chains = build_chains(admissions, traces)
    schemas = load_schemas(wikidoc_dir, admissions["chief_complaint"].unique())
    rows = []
    for chain in chains.itertuples(index=False):
        for stage in (1, 2, 3, 4):
            rows.append({"hadm_id": chain.hadm_id, "generator": chain.generator, "stage": stage,
                         "prompt": build_prompt(chain, stage, schemas[chain.chief_complaint])})
    return pd.DataFrame(rows)


def build_chains(admissions: pd.DataFrame, traces: pd.DataFrame) -> pd.DataFrame:
    """One row per (hadm_id, generator) with all inputs a prompt can draw on."""
    wide = traces.pivot(index=["hadm_id", "generator"], columns="stage", values="structured_output")
    wide.columns = [f"v{s}_out" for s in wide.columns]
    labs = traces[traces.stage == 4].set_index(["hadm_id", "generator"])["prompt_labs"]
    assert labs.equals(traces[traces.stage == 3].set_index(["hadm_id", "generator"])["prompt_labs"])
    wide["prompt_labs"] = labs
    adm = admissions[["hadm_id", "chief_complaint", "admission_note", "wikidoc_disease"]]
    return wide.reset_index().merge(adm, on="hadm_id", validate="many_to_one")


def build_prompt(chain, stage: int, schema: dict) -> str:
    fields = {
        "admission_note": chain.admission_note,
        "laboratory_results": chain.prompt_labs,
        "symptom_format_example": symptom_format_example(schema["symptoms"]),
        "diagnose_format_example": DIAGNOSE_FORMAT_EXAMPLE,
        "icd_format_example": ICD_FORMAT_EXAMPLE,
        "clinical_manifestations": manifestations(chain.v1_out),
        "potential_diagnoses": potential_diagnoses(chain, stage, schema["diseases"]),
    }
    return template_for(stage, chain.chief_complaint).format(**fields)[:MAX_PROMPT_CHARS]


# ── Fields ────────────────────────────────────────────────────────────────────

def template_for(stage: int, chief_complaint: str) -> str:
    if stage == 1:
        return T.EXTRACT_ABDOMINAL_PAIN_PROMPT if chief_complaint == "abdominal pain" else T.EXTRACT_PROMPT
    return {2: T.DIAGNOSE_MERLIN_PROMPT, 3: T.RERANK_MERLIN_PROMPT, 4: T.ICD_MERLIN_PROMPT}[stage]


def symptom_format_example(symptoms: dict) -> str:
    return json.dumps({s: {"value": 0,
                           "reasoning": f"Based on the admission note, {s} is suspected to be present / "
                                        f"absent / unmentioned."} for s in symptoms}, indent=4)


def manifestations(v1_out) -> str:
    if pd.isna(v1_out):
        return "Failed to extract manifestations"
    present, absent = ["\n#### Present Manifestations"], ["\n#### Absent Manifestations"]
    for name, details in json.loads(v1_out).items():
        entry = f"  - {name}: {details.get('reasoning', 'N/A')}"
        if details.get("value") == 1:
            present.append(entry)
        elif details.get("value") == -1:
            absent.append(entry)
    return "\n".join(present + absent)


def potential_diagnoses(chain, stage: int, differential: list[str]) -> str:
    """V2 sees the WikiDoc differential, V3 the V2 ranking, V4 the V3 ranking."""
    if stage == 4:
        return ranked_diagnoses(chain.v3_out, chain.wikidoc_disease, "Not assigned")
    if stage == 3:
        return ranked_diagnoses(chain.v2_out, chain.wikidoc_disease, differential)
    return differential


def ranked_diagnoses(out, label: str, fallback):
    if pd.isna(out):
        return fallback
    text = ""
    for i, d in enumerate(json.loads(out)):
        text += f"  {i+1}. {d['name']}: {d.get('reason', 'No reason provided.')}\n"
        if i > 4 and d["name"] == label:
            break
    return text


# ── IO ────────────────────────────────────────────────────────────────────────

def load_schemas(wikidoc_dir: Path, chief_complaints) -> dict:
    schemas = {}
    for cc in chief_complaints:
        key = cc.replace(" ", "_")
        symptoms = yaml.safe_load((wikidoc_dir / "symptoms" / f"{key}.yaml").read_text())
        diseases = pd.read_csv(wikidoc_dir / "diagnoses" / f"{key}.csv")["Disease"].tolist()
        schemas[cc] = {"symptoms": symptoms, "diseases": diseases}
    return schemas


def load_release(release_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    admissions = pd.read_csv(release_dir / "admissions.csv.xz", keep_default_na=False, na_values=[""])
    traces = pd.read_csv(release_dir / "traces.csv.xz", keep_default_na=False, na_values=[""],
                         usecols=["hadm_id", "generator", "stage", "structured_output", "prompt_labs"])
    return admissions, traces


def main():
    release_dir, schemes_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    admissions, traces = load_release(release_dir)
    prompts = rebuild_prompts(admissions, traces, schemes_dir)
    prompts.to_csv(out_path, index=False)
    print(f"wrote {len(prompts):,} prompts -> {out_path}")


if __name__ == "__main__":
    main()
