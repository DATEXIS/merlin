# MERLIN-DDx

Code for *MERLIN-DDx: Learning Clinical Diagnostic Reasoning from
Reference-Filtered Traces* (Findings of EACL 2027).

| | |
| :--- | :--- |
| Pipeline, training, evaluation, paper figures | this repository |
| Clinician studies (annotation interface, protocol, rubric, analysis) | [DATEXIS/merlin-ddx-annotator](https://github.com/DATEXIS/merlin-ddx-annotator) |
| Dataset (MIMIC-IV-Ext-MERLIN-DDx) | PhysioNet, credentialed access (on publication) |

Clinical notes record conclusions, not the reasoning behind them. MERLIN-DDx
builds that missing supervision: a four-stage generator–verifier pipeline
samples diagnostic reasoning traces over 10,400 real MIMIC-IV admissions and
scores every step against an external clinical reference (WikiDoc) or the
recorded discharge codes. Traces that clear their stage threshold become
supervised fine-tuning data for Qwen3 students (0.6B–32B).

The verifiers check agreement with a reference target, not reasoning
correctness: a blinded clinician audit (Appendix B) finds that the loop does not
improve clinician-rated rationale validity. Read "accepted trace" as
"reference-filtered", not "verified".

## The pipeline

Per stage, the generator samples 30 candidates per round and keeps the
best-scoring one. Below the stage threshold the round repeats, up to 4 rounds,
then the stage falls back to a label-only target. Generators: Qwen3-32B,
MedGemma-27B, Llama-3.3-70B-Instruct.

| Stage | Task | Reference target | Verifier metric | Accept at |
| :--- | :--- | :--- | :--- | :--- |
| **V1** | Symptom extraction | WikiDoc symptom list for the confirmed disease | NormDot | ≥ 0.60 |
| **V2** | Diagnosis ranking | WikiDoc differential for the chief complaint | Reciprocal rank | ≥ 0.50 |
| **V3** | Lab-informed reranking (labs ≤ 12 h) | as V2 | Reciprocal rank | ≥ 0.80 |
| **V4** | Discharge ICD-code prediction | MIMIC-IV discharge codes | micro-F1 | ≥ 0.55 |

Evaluation scores V2 (diagnosis ranking) and V4 (ICD coding) from admission-time
information only. The primary metric is macro-F1 over three-character ICD
codes. Prompts: `src/pipeline/prompts.py`.

## Requirements

- **MIMIC-IV v2.2** and **MIMIC-IV-Note v2.2**, which need credentialed
  PhysioNet access. Nothing derived from them is in this repository; all tracked
  tables are aggregates.
- A **Kubernetes** cluster with GPU nodes. Generation, fine-tuning and evaluation
  run as k8s Jobs against vLLM servers.
- **Weights & Biases** for tracking and as the transport for generation and eval
  artifacts.
- Python ≥ 3.10.

## Setup

Generation, fine-tuning and evaluation run inside the container images, whose
pinned requirements are in `deployment/`. Locally you only need the analysis
stack:

```bash
pip install pandas numpy matplotlib seaborn pyyaml pyarrow scikit-learn wandb torch torchmetrics
cp .env.example .env                  # fill in WANDB_API_KEY, HUGGING_FACE_HUB_TOKEN
python scripts/infra/docker_build.py  # build + push the vLLM server/client and fine-tuning images
```

Before building the client image, place the ICD-9 and ICD-10 code-description
tables at `data/mimic-iv/icd_codes_9.csv` and `data/mimic-iv/icd_codes_10.csv`
(not shipped here; `src/exp_args.py` reads them).

The configs
carry the values we used: W&B entity `datexis-phd`, namespace `clinibench`,
images under `registry.datexis.com/jfrick/`, plus PVC names. Change them for
your cluster in `scripts/configs/*.yaml`, `scripts/infra/docker_build.py` and
`k8s/`.

All settings live in `scripts/configs/`; the command line only selects stages.

| Config | Drives |
| :--- | :--- |
| `pipeline_config.yaml` | Generation: generators, verifier thresholds, round budget, deployment |
| `run_plan.yaml` | Fine-tuning: every SFT run (LoRA and full FT, incl. FSDP) as one plan |
| `eval_config.yaml` | Evaluation: checkpoint manifests, base models, serving/client params, analysis |

## Running it

Run everything from the repository root.

| Step | Command | What it does |
| :--- | :--- | :--- |
| 1. Preprocess | `python scripts/data/run_preprocessing.py` | Builds admission notes and splits from MIMIC-IV for the 7 chief complaints and maps each admission to WikiDoc. |
| 2. Generate | `python scripts/infra/pipeline_start.py` | Runs the generator–verifier loop on the cluster (`pipeline_stop.py` tears it down). |
| 3. Postprocess | `python scripts/data/download_gen_data.py` then `run_postprocessing.py` | Fetches the generation output, merges the three generators, builds every instruction-dataset variant. |
| 4. Upload | `python scripts/infra/upload_datasets_to_pvc.py` | Copies the datasets to the cluster PVC. |
| 5. Fine-tune | `python scripts/infra/launch_all.py [--only <substr>]` | Launches the SFT runs in `run_plan.yaml` as k8s Jobs. |
| 6. Evaluate | `python scripts/eval/eval_checkpoints.py` · `eval_base_models.py` | Serves each checkpoint or base model with vLLM and runs the admission-time eval (resumable). |
| 7. Analyze | `python scripts/eval/eval_analysis.py wandb_check new_evals create_plots` | Pulls finished evals from W&B, re-scores them locally, writes `data/results/eval/summary/`, renders the figures. |

Checkpoints are selected on **dev** by ICD macro-F1 and reported on **test**.
For test-split runs and evaluation repeats, set `Client_Job.split: test` and
`Client_Job.seed` in `eval_config.yaml`. As an alternative to step 6,
`k8s/watch_ft_*.yaml` runs a per-epoch watcher in the cluster that does the
dev selection and the test eval on its own.

**Without MIMIC-IV or a cluster**, the aggregate tables under
`data/results/eval/summary/` are the exact inputs to the figure and table code:

```bash
python scripts/eval/eval_analysis.py create_plots   # figures -> paper/figures/
python -m src.eval.paper_tables                     # table bodies -> paper/tables/
```

## More documentation

- [docs/paper_scripts.md](docs/paper_scripts.md): which script produces each figure, table and number in the paper, and the control runs behind them
- [docs/notes.md](docs/notes.md): known issues (labs in V3/V4 prompts, one failed seed evaluation)
- [docs/physionet_export.md](docs/physionet_export.md): rebuilding the PhysioNet release
- [scripts/README.md](scripts/README.md): script layout

## License

Code: **MIT** (see `LICENSE`); it covers the code only, not any data. MIMIC-IV
and the derived MERLIN-DDx dataset fall under the **PhysioNet Credentialed
Health Data License 1.5.0**. WikiDoc content (`data/medical_schemes/`) is
**CC BY-SA 3.0**.

MERLIN-DDx is a research resource, not a diagnostic tool, and must not inform
clinical decisions without prospective validation and regulatory review.
