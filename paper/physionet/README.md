# MIMIC-IV-Ext-MERLIN-DDx

Language-model-generated diagnostic reasoning traces for 10,400 MIMIC-IV
hospital admissions, each step scored against an external clinical reference
(WikiDoc) or the recorded discharge codes. This is the dataset of

> *MERLIN-DDx: Learning Clinical Diagnostic Reasoning from Reference-Filtered
> Traces.* Findings of EACL 2027.

Code, pipeline and WikiDoc schemas: https://github.com/DATEXIS/merlin

The traces are synthetic: they record agreement with a reference, not
clinically validated reasoning.

## Construction

Admission notes were simulated from ICD-10-coded admissions in the MIMIC-IV
v2.2 `hosp` subset and their discharge summaries in MIMIC-IV-Note v2.2,
following van Aken et al. (2021), across the seven most frequent chief
complaints. Each admission was mapped to a diagnosis in WikiDoc's differential
table for its chief complaint.

A four-stage generator–verifier pipeline produced the traces. Per round, the
generator sampled 30 candidates and kept the best-scoring one; below the stage
threshold, the round repeated (raised temperature and token budget), up to 4
rounds. Thresholds sit at or just above each stage's mean verifier score.

| Stage | Task | Reference | Metric | Accept at |
| :--- | :--- | :--- | :--- | ---: |
| V1 | Symptom extraction | WikiDoc symptom profile of the confirmed disease | NormDot | ≥ 0.60 |
| V2 | Diagnosis ranking | Confirmed disease within the WikiDoc differential | Reciprocal rank | ≥ 0.50 |
| V3 | Lab-based reranking (labs ≤ 12 h) | as V2 | Reciprocal rank | ≥ 0.80 |
| V4 | ICD-code prediction | MIMIC-IV discharge codes, 3-character | micro-F1 | ≥ 0.55 |

NormDot(p, ℓ) = (pᵀℓ + ‖ℓ‖₀) / (2‖ℓ‖₀) over symptom vectors (present +1,
absent −1, not mentioned 0); an empty extraction scores 0.5. Three generators
processed every admission: Qwen3-32B, MedGemma-27B (`medgemma-27b-it`) and
Llama-3.3-70B-Instruct.

## Files

| File | Rows | Contents |
| :--- | ---: | :--- |
| `admissions.csv.xz` | 10,400 | One row per admission: admission note, labs, labels, WikiDoc mapping |
| `traces.csv.xz` | 124,800 | One row per admission × generator × stage |
| `code/rebuild_prompts.py` | | Rebuilds the exact generator prompt of every trace |
| `code/prompt_templates.py` | | Generation-time prompt templates |

Both tables are xz-compressed CSV (UTF-8, RFC 4180 quoting; free-text fields
contain newlines). Read them with

```python
pd.read_csv(path, keep_default_na=False, na_values=[""])
```

With pandas' default NA handling, the literal lab block `nan` in `prompt_labs`
would become a missing value. List- and object-valued columns are JSON strings.

`hadm_id` links the tables to each other and to MIMIC-IV and MIMIC-IV-Note.
Discharge notes are not included.

The WikiDoc-derived schemas (CC BY-SA 3.0) are in the code repository under
`data/medical_schemes/`: `diagnoses/<chief_complaint>.csv` (differential with
symptom profiles and ICD-10 patterns), `symptoms/<chief_complaint>.yaml`
(symptom features) and `cc_synonyms_systems.csv` (chief-complaint synonyms).

## admissions.csv.xz

| Column | Description |
| :--- | :--- |
| `subject_id`, `hadm_id` | MIMIC-IV identifiers |
| `split` | `train` (7,299) / `dev` (917) / `test` (2,184) |
| `chief_complaint` | abdominal pain, back pain, chest pain, cough, diarrhea, dyspnea or headache |
| `admission_note` | Simulated admission note (van Aken et al., 2021) |
| `labs_first_12h` | First value per lab test stored within 12 h of admission, `value unit label flag`, ` \| `-separated. Empty if none (4,012 admissions) |
| `icd10_codes` | JSON list of discharge ICD-10 codes (full codes, no dot). The paper's label space is the 3-character category |
| `discharge_diagnosis` | Primary discharge diagnosis text from the discharge summary |
| `wikidoc_disease` | Confirmed disease: the WikiDoc diagnosis the admission maps to (V1–V3 reference) |
| `wikidoc_match_category` | Mapping quality: 0 exact, 1 near, 2 fuzzy (agreement of ICD-pattern and embedding ranks) |
| `wikidoc_candidate_diseases` | JSON list: the chief complaint's WikiDoc differential, ranked by cosine similarity to `discharge_diagnosis` |
| `wikidoc_candidate_cossim` | JSON list: the corresponding cosine similarities |
| `wikidoc_symptom_vector` | JSON list in {−1, 0, 1}: symptom profile of `wikidoc_disease` (V1 reference), ordered as `data/medical_schemes/symptoms/<cc>.yaml` |

## traces.csv.xz

One row per stage slot: 10,400 admissions × 3 generators × 4 stages = 124,800
slots (31,200 four-stage chains). All selected traces are released, including
those below threshold.

| Column | Description |
| :--- | :--- |
| `hadm_id` | Admission |
| `generator` | Generator model |
| `stage`, `stage_name` | 1 `symptom_extraction`, 2 `diagnosis_ranking`, 3 `lab_based_reranking`, 4 `icd_code_prediction` |
| `verifier_metric` | `normdot`, `reciprocal_rank` or `micro_f1` |
| `threshold` | Stage acceptance threshold |
| `verifier_score` | Score of the selected candidate. Empty if no candidate could be scored |
| `accepted` | `structured_output` present, `verifier_score > 0` and `verifier_score >= threshold` |
| `labs_in_prompt` | V3/V4 only: `present`, `missing` or `none` (see Known issues) |
| `prompt_labs` | V3/V4 only: the lab block exactly as it appeared in the prompt |
| `candidate_scores` | JSON list: scores of the 30 candidates in the selecting round (`null` = unscorable candidate). Empty if the slot has no stage record |
| `response` | Full generator response (reasoning and answer) |
| `structured_output` | JSON parsed from the response: V1 {symptom: {value, reasoning}}; V2/V3 [{name, reason}]; V4 [{icd_code, reason}] |
| `predictions` | JSON list the verifier scored: V1 symptom vector; V2/V3 ranked diagnoses; V4 3-character ICD codes |

### Counts

The paper's figures map onto the table as follows:

| Paper | Count | In `traces.csv.xz` |
| :--- | ---: | :--- |
| Stage slots | 124,800 | all rows |
| Stage records | 124,510 | rows with `candidate_scores` present; the 290 without are V1 slots of Llama-3.3-70B where every request failed |
| Scored | 117,580 | `verifier_score` present |
| Train-split SFT records | 82,789 | train split, except V1 rows without `structured_output` |
| — accepted traces | 55,974 | of these, `accepted` |
| — label-only fallbacks | 26,815 | of these, not `accepted` |

Train split by stage (7,299 admissions, 21,897 chains):

| | Symptom | Diagnosis | Lab | ICD |
| :--- | ---: | ---: | ---: | ---: |
| SFT records | 17,098 | 21,897 | 21,897 | 21,897 |
| Accepted | 12,918 | 18,813 | 15,566 | 8,677 |
| Fallback | 4,180 | 3,084 | 6,331 | 13,220 |

## Known issues

**Labs missing from many V3/V4 prompts.** For many admissions that have labs
within 12 h, the lab block of the V3/V4 prompt is the literal string `nan`.
`labs_in_prompt` records what the generator saw:

- `present`: the prompt contains the admission's labs (same items as `labs_first_12h`; order may differ)
- `missing`: the admission has labs, but the prompt shows `nan`
- `none`: the admission has no labs in the window

| Generator | present | missing | none |
| :--- | ---: | ---: | ---: |
| Qwen3-32B | 1,491 | 4,897 | 4,012 |
| medgemma-27b-it | 1,710 | 4,678 | 4,012 |
| Llama-3.3-70B-Instruct | 4,225 | 2,163 | 4,012 |

For lab-grounded V3/V4 reasoning, filter on `labs_in_prompt == "present"`.
`labs_first_12h` holds the correct labs for every admission.

**Selection used the gold labels on every split.** Each trace is the best of 30
candidates by a score computed against the confirmed disease or the discharge
codes, on dev and test as well. Dev/test traces are therefore not unbiased
predictions: do not train on them or use them as baselines. The paper evaluates
fine-tuned models on dev/test admissions, not on these traces.

**V2 prompts are first-round prompts.** When V2 regenerated (rounds 2–4), the
pipeline replaced the WikiDoc differential in the prompt with the previous
round's best ranking, but only the first-round prompt was stored. For V2 traces
selected in a later round, the rebuilt prompt differs from the one that
produced the response. V1, V3 and V4 prompts do not change across rounds.

**Empty and degenerate responses.** 3,082 rows have an empty or
whitespace-only `response` (V1 2,277, V3 668, V4 134, V2 3); none is accepted.
A small number of responses are degenerate (repeated or unrelated tokens); they
are kept as generated, with their scores.

## Rebuilding the prompts

Prompts are not stored as a column (they would double the release size). From
the release directory, with the code repository checked out:

```bash
python code/rebuild_prompts.py . <merlin>/data/medical_schemes prompts.csv
```

writes `hadm_id, generator, stage, prompt` for all 124,800 slots (requires
pandas and pyyaml). The output is byte-identical to the prompts stored at
generation time; this was checked for every slot when the release was built.

## Rebuilding the SFT dataset

The paper fine-tunes on the train-split SFT records defined above. Accepted
records keep their reasoning as the thinking target; answers scoring below 1
are reconciled with the reference, and each reasoning block closes with a
templated summary of the model's own answer. All other records become
label-only fallbacks (the gold answer, no reasoning). V1 rows without a parsed
output are dropped, because no symptom target can be rebuilt from the
reference. Reference implementation: `src/postprocessing/build_instructions.py`
in the code repository.
