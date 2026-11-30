# scripts layout

Thin CLIs grouped by pipeline stage. All logic lives in `src/`; these only
parse arguments, load a config from `configs/`, and call into it.

Run everything from the repo root (`python scripts/<group>/<script>.py`) —
the scripts put the repo root on `sys.path` themselves, but relative data
paths assume the root is the working directory.

```
scripts/
  configs/    all YAML. The command line selects stages; settings live here.
  data/       MIMIC-IV -> preprocessed -> instructions/datasets
  eval/       checkpoint + base-model evaluation, and the local analysis pipeline
  qa/         deterministic error decomposition of eval predictions (Table 2)
  analysis/   dataset, review-period and per-table analyses for the paper
  infra/      Kubernetes and WandB plumbing (deploy, launch, upload)
```

## configs/

| Config | Drives |
| :--- | :--- |
| `pipeline_config.yaml` | `infra/pipeline_start.py`, `pipeline_stop.py` |
| `run_plan.yaml` | `infra/launch_all.py` — every SFT run as one plan |
| `eval_config.yaml` | `eval/eval_checkpoints.py`, `eval_base_models.py`, `eval_analysis.py`, `watch_epochs_in_cluster.py` |

## The usual order

```bash
python scripts/data/run_preprocessing.py           # 1. clean MIMIC-IV
python scripts/infra/pipeline_start.py             # 2. generate traces on k8s
python scripts/data/download_gen_data.py           # 3. fetch + merge
python scripts/data/run_postprocessing.py          #    -> instructions/, datasets/
python scripts/infra/upload_datasets_to_pvc.py     # 4. push to the cluster
python scripts/infra/launch_all.py                 # 5. fine-tune
python scripts/eval/eval_checkpoints.py            # 6. evaluate
python scripts/eval/eval_analysis.py wandb_check new_evals create_plots   # 7. tables + figures
```

Figures land in `paper/figures/`, derived tables in `data/results/eval/summary/`
(see the top-level README, sections 6 and 7).
