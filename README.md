# MERLIN-DDx

Code for *MERLIN-DDx: Learning Clinical Diagnostic Reasoning from
Reference-Filtered Traces* (Findings of EACL 2027).

| | |
| :--- | :--- |
| Pipeline, training, evaluation, paper figures | this repository |
| Clinician studies (annotation interface, protocol, rubric, analysis, aggregate results) | [DATEXIS/merlin-ddx-annotator](https://github.com/DATEXIS/merlin-ddx-annotator) |
| Dataset (MIMIC-IV-Ext-MERLIN-DDx) | PhysioNet, credentialed access (on publication) |

Clinical notes record conclusions, not the reasoning behind them. MERLIN-DDx
builds that missing supervision: a four-stage generator–verifier pipeline
samples diagnostic reasoning traces over real hospital admissions and scores
every intermediate step against an external clinical reference (WikiDoc) or
the recorded outcome (MIMIC-IV). Traces that clear their stage threshold
become supervised fine-tuning data for Qwen3 students.

The verifiers check agreement with a reference target, not reasoning
correctness. A blinded clinician audit (Appendix B) finds that the verifier
loop does not improve clinician-rated rationale validity, and that verifier
score is uncorrelated with clinician-rated support. Read "accepted trace" as
"reference-filtered", not "verified".

Three terms are used consistently here and in the paper: **the pipeline** is the
method; **MERLIN-DDx** is the dataset it produces; **+ MERLIN** marks a Qwen3
base model fine-tuned on that dataset.

---

## 1. The dataset in numbers

| | |
| :--- | :--- |
| Admissions | 10,400 (train 7,299 / dev 917 / test 2,184) |
| Four-stage chains | 31,200 (each admission run by all three generators) |
| Stage-level reasoning records | 124,510, of which 117,580 carry a verifier score |
| Chief complaints | 7 (dyspnea, abdominal pain, chest pain, cough, back pain, diarrhea, headache) |
| WikiDoc coverage | 155 distinct symptom features, 361 candidate diagnoses |
| Label space | 1,157 distinct three-character ICD codes, median 12 per admission |
| Train-split SFT records | 82,789 = 55,974 accepted traces + 26,815 label-only fallbacks |
| Generators | Qwen3-32B, MedGemma-27B, Llama-3.3-70B-Instruct |
| Students | Qwen3 0.6B / 8B / 14B / 32B |

Evaluation covers two admission-time tasks, differential diagnosis and ICD
coding, predicting discharge codes from what was known on arrival. The primary
metric is **macro-F1 over three-character ICD codes**: the label space is large
and heavily imbalanced, so macro weights each category equally instead of
letting frequent codes dominate.

---

## 2. The generator–verifier pipeline

Each stage pairs a generation prompt with a verifier that scores the output
against a reference target. The generator samples **30 candidate traces per
round** and keeps the best-scoring one; if it falls below the stage threshold
the round repeats (temperature +0.2, token budget +200), up to **4 rounds**,
after which the stage falls back to a label-only target. Every accepted trace
retains its verifier score, so the dataset can be re-filtered at other
thresholds.

| Stage | Task | Reference target | Verifier metric | Accept at |
| :--- | :--- | :--- | :--- | :--- |
| **V1** | Symptom extraction | WikiDoc symptom list for the confirmed disease | NormDot | ≥ 0.60 |
| **V2** | Diagnosis ranking | WikiDoc differential for the chief complaint | Reciprocal rank | ≥ 0.50 |
| **V3** | Lab-informed reranking (labs ≤ 12 h) | as V2 | Reciprocal rank | ≥ 0.80 |
| **V4** | Discharge ICD-code prediction | MIMIC-IV discharge codes | micro-F1 | ≥ 0.55 |

Thresholds are construction heuristics chosen against a compute budget: each
sits at or just above its stage's mean verifier score. They are not clinically
validated cut-offs and were not tuned on downstream performance.

**Two construction steps after acceptance** (`src/postprocessing/build_instructions.py`):

- Accepted V4 answers are reconciled to the discharge codes before training:
  generator codes not in the record are removed, and missing ones are added with
  a placeholder reason (`_placeholder_reason`). Accepted V2/V3 answers get the
  confirmed diagnosis injected at the front if the generator omitted it. Both
  arms of every label-only control therefore train toward the same targets and
  differ only in the traces.
- A templated summary line closes each reasoning block
  (`"I think in order of likelihood this is the order of diseases: ..."` and its
  V4 counterpart).

**At evaluation time only V2 and V4 are scored.** V3 is skipped: lab values are
not admission-time evidence. V1 still runs because V2 conditions on it, but
NormDot is a construction-time acceptance gate measuring agreement with a
disease-level prototype, not a per-note extraction metric.

Prompts for all four stages: `src/pipeline/prompts.py` (Appendix I), verbatim
as used, including trailing whitespace.

---

## 3. Requirements

**Data**

- **MIMIC-IV v2.2** and **MIMIC-IV-Note v2.2** (credentialed PhysioNet access),
  ICD-10-coded `hosp` subset. Admission notes are reconstructed following
  van Aken et al. (2021); labs are those drawn within 12 h of admission; labels
  are the discharge ICD codes.
- **WikiDoc**, the external clinical reference. Each chief complaint maps to one
  WikiDoc differential-diagnosis table; the distilled schemas are checked in
  under `data/medical_schemes/` (CC BY-SA 3.0).

**Infrastructure**

- A **Kubernetes** cluster with GPU nodes. Generation, fine-tuning and evaluation
  run as k8s Jobs against vLLM servers. Namespace (`clinibench`), PVC names and
  image references (`registry.datexis.com/jfrick/...`) are the ones we used;
  change them in `scripts/configs/*.yaml` and `k8s/` for your cluster.
- **Weights & Biases** (entity `datexis-phd`) for experiment tracking and as the
  transport for generation artifacts and eval results.

Copy `.env.example` to `.env` and fill in `WANDB_API_KEY` and
`HUGGING_FACE_HUB_TOKEN`.

---

## 4. Layout

| Path | Contents |
| :--- | :--- |
| `src/` | Library code: pipeline, pre/postprocessing, fine-tuning, evaluation, error analysis, k8s templating, PhysioNet export. |
| `scripts/` | Thin CLIs grouped by stage (`data/`, `infra/`, `eval/`, `qa/`, `analysis/`); see `scripts/README.md`. |
| `scripts/configs/` | All YAML. The command line selects stages; settings live here. |
| `data/medical_schemes/` | WikiDoc-derived symptom and diagnosis schemas per chief complaint. |
| `data/results/eval/summary/` | Aggregate metric tables over the dev/test splits. The plotting and table code reads these. |
| `data/qa/` | Aggregate error-decomposition rates (Table 2). |
| `paper/figures/`, `paper/tables/` | Figures and LaTeX table bodies as used in the camera-ready. |
| `paper/physionet/` | README and prompt-rebuild code shipped with the PhysioNet release. |
| `k8s/`, `deployment/` | Manifests, Dockerfiles and pinned requirements. |

**Not in this repository:** MIMIC-IV and anything derived from it (admission
notes, labs, preprocessed splits, reasoning traces, instruction datasets,
per-admission predictions, clinician-rated rationales). These fall under the
PhysioNet Credentialed Health Data License. Credentialed users can regenerate
all of them with the scripts here, or obtain the traces from PhysioNet. Every
table under `data/` is an aggregate; none has a row per patient or admission.

### Configuration

| Config | Drives |
| :--- | :--- |
| `pipeline_config.yaml` | `infra/pipeline_start.py`, `pipeline_stop.py`: generator selection, verifier thresholds, round budget, deployment |
| `run_plan.yaml` | `infra/launch_all.py`: every SFT run (LoRA and full FT, incl. FSDP) as one plan. Backs Table 6 |
| `eval_config.yaml` | `eval/eval_checkpoints.py`, `eval_base_models.py`, `eval_analysis.py`, `watch_epochs_in_cluster.py`: sweep manifests, base-model list, serving/client params, the `Analysis:` block, and the per-epoch `Watch:` block |

---

## 5. Workflow

| Step | Command | Description |
| :--- | :--- | :--- |
| 1. Preprocess | `python scripts/data/run_preprocessing.py` | Builds admission notes and splits from raw MIMIC-IV for the 7 chief complaints and maps each admission to WikiDoc. |
| 2. Generate | `python scripts/infra/pipeline_start.py` | Runs the four-stage generator–verifier loop on the cluster. |
| 3. Download + postprocess | `python scripts/data/download_gen_data.py` then `python scripts/data/run_postprocessing.py` | Fetches generation artifacts, merges the three generators, builds every instruction-dataset variant (headline, threshold and duplication ablations, label-only control, final-ICD-only control). |
| 4. Upload datasets | `python scripts/infra/upload_datasets_to_pvc.py` | Pushes the instruction datasets to the cluster PVC. |
| 5. Fine-tune | `python scripts/infra/launch_all.py [--only <substr>]` | Launches all (or a subset of) SFT runs from `run_plan.yaml` as parallel k8s Jobs. |
| 6. Evaluate | `python scripts/eval/eval_checkpoints.py` · `eval_base_models.py` | Serves each checkpoint / base model with vLLM and runs the admission-time eval (resumable). |
| 6b. Per-epoch watcher | `k8s/watch_ft_*.yaml` → `scripts/eval/watch_epochs_in_cluster.py` | In-cluster alternative to step 6, used for the review-period runs: dev-evals each epoch as it lands, picks the best by dev ICD macro-F1, then test-evals that epoch. |
| 7. Analyze + plot | `python scripts/eval/eval_analysis.py wandb_check new_evals create_plots` | Pulls new results, re-evaluates locally, writes the summary tables, renders the paper figures. |
| 8. Error analysis | `python scripts/qa/qa_deterministic.py` · `qa_full_code.py` | Error decomposition behind Table 2. Every class is an exact set operation on gold vs. predicted three-character categories; no model scores them. |
| 9. Dataset and review analyses | `python scripts/analysis/<script>.py` | Mapping quality and attrition, regeneration burden, reasoning-free rates, bootstraps, chief-complaint breakdown, label long tail. See §6–7. |
| 10. PhysioNet release | `python scripts/data/export_physionet.py export` then `phi` | Writes `data/physionet/MIMIC-IV-Ext-MERLIN-DDx/` (gitignored) and runs a regex PHI screen. Prompts are not shipped; the export asserts that `paper/physionet/code/rebuild_prompts.py` reproduces every stored prompt. |

Epoch selection is on **dev** by ICD macro-F1; the selected checkpoint is
reported on the held-out **test** split. Test-split runs and the evaluation
repeats behind the ± in Table 1 use the same `eval_config.yaml` with
`Client_Job.split: test` and `Client_Job.seed: 43` / `44` (client sampling
seed, same weights).

`eval_analysis.py` also exposes `encoder_results` (encoder classifiers retrained
on our subset) and `clinibench` (rescores the published encoder baselines on our
test admissions under one stated protocol; see
`src/eval/clinibench_headtohead.py`).

---

## 6. Where each paper figure and table comes from

Numbering follows the camera-ready.

| Paper | Generated by |
| :--- | :--- |
| Figure 1: ICD macro-F1 by scale, base vs. label-only vs. + MERLIN | `src/eval/main_figure_plots_macro.py` |
| Figures 2, 5: pipeline schematic and implementation view | Hand-drawn; PDFs in `paper/figures/` |
| Figure 3: data-construction ablation | `src/eval/ablation_plots.py` |
| Figure 4: WikiDoc mapping quality per chief complaint | `scripts/analysis/match_category_by_chief_complaint.py` |
| Figure 6: verifier scores across generation rounds | `src/eval/generation_plots.py` |
| Figure 7: epoch-selection trade-off | `src/eval/epoch_tradeoff_plots.py` |
| Figure 8: training-seed robustness (8B, both arms) | `src/eval/robustness_plots.py` |
| Figure 9: label-frequency distribution | `scripts/analysis/dataset_analyses.py` (`src/eval/dataset_analyses/icd_longtail.py`) |
| Table 1: main test-split results, incl. label-only controls at every scale | `src/eval/paper_tables.py` (`table_main`) |
| Table 2: where the ICD gain comes from | `src/eval/paper_tables.py` (`table_qa`), `scripts/qa/qa_deterministic.py` |
| Table 3: WikiDoc mapping attrition | `scripts/analysis/wikidoc_attrition.py` |
| Tables 4, 5: dataset composition and stage accounting | Counts emitted by `scripts/data/run_postprocessing.py` |
| Table 6: per-run fine-tuning configuration | `scripts/configs/run_plan.yaml` |
| Table 7: chief-complaint breakdown (32B + MERLIN) | `scripts/analysis/cc_metrics_table_32b_full.py` |
| Table 8: encoder ICD-prediction baselines | `src/eval/encoder_metrics.py`, `src/eval/clinibench_headtohead.py` |
| Table 9: head / body / tail detail | `src/eval/longtail_strata.py` |
| Table 10: reasoning-free rates | `scripts/analysis/reasoning_free_rate.py` |
| Table 11: data-construction ablation, exact values | `src/eval/paper_tables.py` (`table_ablation`) |
| Table 12: LoRA vs. full fine-tuning | `src/eval/paper_tables.py` (`table_lora`) |
| §3.3 per-stage acceptance and regeneration cost | `scripts/analysis/regeneration_burden.py` |
| §5.1 paired bootstrap, 8B + MERLIN vs. label-only | `src/eval/bootstrap_icd_deltas.py` |
| Appendix H: macro-F1 without history, medication and chronic codes | `python -m src.eval.acute_only_analysis` |
| Appendix A.2, Appendix B: clinician studies | [merlin-ddx-annotator](https://github.com/DATEXIS/merlin-ddx-annotator); audit cohort drawn by `scripts/analysis/build_trace_audit_export.py` + `draw_audit_batch1.py` |

`paper/tables/*_body.tex` are the generator output. The camera-ready tables
were hand-formatted from them (layout, underlines, and for Table 11
extra macro recall/precision columns that also appear in the summary CSVs); the
numbers are the same.

`paper_tables.py` also emits `table_symptom` (per-model NormDot). The
camera-ready states those values in prose (Appendix F.2), so it is generated but
unused.

---

## 7. Added during the ARR review (2026-09)

Each analysis below was run in response to the reviews and is in the
camera-ready unless noted. Run names follow `run_plan.yaml`; comments there and
in the code tag them `ARR R<n> W<n>`.

| Analysis | Code | Output | Paper |
| :--- | :--- | :--- | :--- |
| Case-matched label-only controls at 0.6B, 14B, 32B (8B existed). Same recipe, only `dataset_path` differs. | `run_plan.yaml`: `ft-qwen3-06b-full-mimic-2icd-v1-4`, `ft-14b-full-fsdp-mimic-2icd-v1-4`, `ft-32b-full-fsdp-mimic-2icd-v1-4`; `k8s/watch_ft_{qwen3_06b,14b,32b}_*_mimic_2icd.yaml` | `eval_metrics_merlin-eval-1.4.csv` rows `test-{06b,14b,32b}-mimic-icd2-e*` | Table 1, Figure 1 |
| Label-only control retrained under seeds 43/44 at 8B, so both 8B arms have three training seeds. | `run_plan.yaml`: `ft-8b-full-mimic-2icd-seed{43,44}-v1-4` | `robustness_mimic_icd2_*.csv` | Figure 8, Table 1 |
| Final-ICD-only filtering control: 8B trained with only the V4 gate applied at build time (V1–V3 acceptance thresholds removed; best-of-N selection still in). | `run_postprocessing.py` step 9 (`merlin_v4only_icd2x`); `run_plan.yaml` #20–22; `k8s/watch_ft_8b_full_v4only2icd.yaml`; `scripts/analysis/bootstrap_v4only_deltas.py` | rows `8b-full-v4only-icd2[-seed43\|-seed44]-e*`, `test-8b-v4only-icd2-{e4,seed43-e1,seed44-e3}` | Seeds 42 and 44; seed 43 see below |
| WikiDoc mapping attrition: rebuilds the pre-mapping candidate frame and reruns the mapping with the pipeline's own functions. | `scripts/analysis/wikidoc_attrition.py` | `wikidoc_attrition_{by_complaint,characteristics,icd_chapter}.csv` | Appendix A.1, Table 3 |
| Per-stage acceptance and regeneration burden, recovered from the W&B console logs of the generation runs. | `scripts/analysis/regeneration_burden.py` | `regeneration_burden_by_{stage,model_stage,run_stage}.csv` | §3.3 |
| Reasoning-free rate per checkpoint (fine-tuned models that emit the templated summary or the JSON answer with < 10 words of reasoning). | `scripts/analysis/reasoning_free_rate.py` | printed table | Appendix F.6, Table 10 |
| Blinded, paired clinician audit of V2/V4 rationales: loop vs. zero-shot, 42 admissions, two clinicians. | Cohort: `scripts/analysis/build_trace_audit_export.py`, `draw_audit_batch1.py`. Interface, rubric, analysis: [merlin-ddx-annotator](https://github.com/DATEXIS/merlin-ddx-annotator) | annotator repo `results/` | Appendix B, Limitations |

**Final-ICD-only control, seed 43.** Seeds 42, 43 and 44 were all trained;
seed 43's training loss tracks seed 44's at every epoch. Its dev evaluations
for epochs 2–4 failed in serving: the vLLM server returned an empty string for
every admission at every stage, so those rows score 0. The epoch watcher then
selected epoch 1 by default, and `test-8b-v4only-icd2-seed43-e1` is the test
eval of that epoch. Because the selection did not compare real scores, seed 43
is not used in the paper. The rows stay in the CSV as the pipeline produced
them. At epoch 1, where all three seeds have valid dev evals, they agree
closely (dev ICD macro-F1 11.12 / 11.76 / 11.44, Recall@1 49.6 / 52.2 / 49.8).

The bootstraps resample test admissions (2,000 resamples, seed 42), not
training seeds; training-seed variance is reported separately (Figure 8).
Not scripted here: the patient-overlap restriction in §6.2 (390 of 2,184 test
admissions share a patient with a training admission) and the 0.6B/14B/32B
label-only bootstraps from the review response. Both were one-off analyses;
the camera-ready quotes only the 8B bootstrap.

---

## 8. Known issue: labs in V3/V4 generation prompts

For many admissions that have labs within 12 h, the lab block of the V3/V4
generation prompt is the literal string `nan`. Of 6,388 admissions with labs,
the prompts show them for 1,491 (Qwen3-32B), 1,710 (MedGemma-27B) and 4,225
(Llama-3.3-70B). Where labs are shown, they match a fresh 12 h extraction.
The `labs` column of the merged generation data is therefore unreliable;
recompute with `src/preprocessing/lab_extraction.add_lab_data_to_notes`. The
PhysioNet release flags this per trace (`labs_in_prompt`). Evaluation is not
affected: V3 is not scored, and the evaluation-time V4 prompt asks the model to
reason about likely lab findings it does not have.

---

## 9. Container images

```bash
python scripts/infra/docker_build.py     # builds + pushes server / client / fine-tuning images
```

Dockerfiles are in `deployment/`.

---

## 10. Reproducing the reported numbers

With credentialed MIMIC-IV access and a GPU cluster, steps 1–9 regenerate every
table and figure. Without cluster access, the aggregate tables under
`data/results/eval/summary/` are the exact inputs to the plotting code, so
`python scripts/eval/eval_analysis.py create_plots` reproduces the figures in
`paper/figures/`.

---

## 11. Licensing and use

The code in this repository is released under the **MIT License** (see
`LICENSE`). This covers the pipeline, training and evaluation code only, not
any data.

MIMIC-IV is used under the **PhysioNet Credentialed Health Data License 1.5.0**.
MERLIN-DDx is derived from it and is released under the same terms, requiring
the same CITI training and credentialing. The WikiDoc content used as the
external reference is licensed **CC BY-SA 3.0** and is used and attributed
under those terms.

MERLIN-DDx is a research resource, not a deployed diagnostic tool, and must not
inform clinical decisions without prospective validation and regulatory review.
