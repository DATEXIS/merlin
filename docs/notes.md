# Known issues and caveats

## Labs in V3/V4 generation prompts

For many admissions that have labs within 12 h, the lab block of the V3/V4
generation prompt is the literal string `nan`. Of 6,388 admissions with labs,
the prompts show them for 1,491 (Qwen3-32B), 1,710 (MedGemma-27B) and 4,225
(Llama-3.3-70B). Where labs are shown, they match a fresh 12 h extraction.

The `labs` column of the merged generation data is therefore unreliable;
recompute with `src/preprocessing/lab_extraction.add_lab_data_to_notes`. The
PhysioNet release flags this per trace (`labs_in_prompt`).

Evaluation is not affected: V3 is not scored, and the evaluation-time V4 prompt
asks the model to reason about likely lab findings it does not have.

## Final-ICD-only control, seed 43

Seeds 42, 43 and 44 were trained; seed 43's training loss tracks seed 44's at
every epoch. Its dev evaluations for epochs 2–4 failed in serving: the vLLM
server returned an empty string for every admission at every stage, so those
rows score 0 in `eval_metrics_merlin-eval-1.4.csv`. The epoch watcher then
selected epoch 1, and `test-8b-v4only-icd2-seed43-e1` is the test eval of that
epoch. Because the selection did not compare real scores, the paper reports
seeds 42 and 44. The rows stay in the CSV as the pipeline produced them.

At epoch 1, where all three seeds have valid dev evaluations, they agree
closely: dev ICD macro-F1 11.12 / 11.76 / 11.44, Recall@1 49.6 / 52.2 / 49.8
(seeds 42 / 43 / 44).

## Prompt whitespace

`src/pipeline/prompts.py` keeps the templates byte-exact as used, including
trailing whitespace. Do not strip it: the PhysioNet prompt rebuild asserts
equality with the stored prompts.
