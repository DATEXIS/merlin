"""Reasoning-free rate per checkpoint (appendix Table tab:shortcut, Section 6.4).

A valid generation is reasoning-free when fewer than ten words of reasoning
precede the templated summary that closes every training trace's reasoning
block or, when no summary is written, the JSON answer. This counts both ways a
fine-tuned model stops reasoning:
  - summary mode: it writes only the templated summary (8B-32B coding stage);
  - answer mode: it answers straight into the JSON, as the label-only fallback
    rows were trained to (0.6B coding stage).
Counted over valid-JSON generations only, at the diagnosis-ranking (V2) and
ICD-coding (V4) stages. Think tags are stripped before counting.

Label-only controls are not reported: their text before the JSON is mostly
echoed prompt sections, which a word count cannot tell apart from reasoning.

Usage: python scripts/analysis/reasoning_free_rate.py
"""
import glob
import re

import pandas as pd

RUNS_DIR = "data/results/eval/runs/1_4"
TEMPLATE = {  # from src/postprocessing/build_instructions.py
    "v2": "I think in order of likelihood this is the order of diseases",
    "v4": "I think the patient has the following ICD codes",
}
DEV_ABLATION = {  # dev-selected epochs, data/results/eval/summary/checkpoint_best_epochs.csv
    "8B no thresholds + ICDx2": "8b-full-icd2-e3",
    "8B full thresholds": "8b-full-thrfull-e4",
    "8B half thresholds": "8b-full-thrhalf-e4",
    "8B full thresholds + ICDx2": "8b-full-thrfull-icd2-e3",
}
DEV_EPOCHS = {f"8B MERLIN recipe, epoch {e}": f"8b-full-thrfull-icd2-e{e}" for e in (1, 2, 3, 4)}
TEST_FINAL = {  # checkpoints of Table tab:main
    "Qwen3-8B untuned": "test-8b-base",
    "0.6B + MERLIN": "test-06b-full-e4",
    "8B + MERLIN": "test-8b-full-e3",
    "14B + MERLIN": "test-14b-full-e3",
    "32B + MERLIN": "test-32b-full-e3",
}


def load(run: str) -> pd.DataFrame:
    (path,) = glob.glob(f"{RUNS_DIR}/eval_results_{run}/*.pq")
    return pd.read_parquet(path)


def words_before_answer(text: str, stage: str) -> int:
    """Words before the templated summary, or before the JSON if there is none."""
    text = re.sub(r"</?think>", "", text)
    if TEMPLATE[stage] in text:
        return len(text.split(TEMPLATE[stage], 1)[0].split())
    starts = [i for i in (text.find("["), text.find("{")) if i >= 0]
    return len(text[:min(starts)].split()) if starts else len(text.split())


def reasoning_free(df: pd.DataFrame, stage: str) -> tuple[float, float, float]:
    """(total, summary mode, answer mode) as % of valid generations."""
    text = df[f"{stage}_text"].astype(str)
    valid = df[f"{stage}_json"].notna() & (df[f"{stage}_json"].astype(str).str.len() > 2)
    text = text[valid]
    free = text.map(lambda t: words_before_answer(t, stage) < 10)
    summary = free & text.str.contains(TEMPLATE[stage], regex=False)
    n = valid.sum()
    return 100 * free.sum() / n, 100 * summary.sum() / n, 100 * (free & ~summary).sum() / n


def main():
    for split, runs in (("dev", DEV_ABLATION), ("dev epochs", DEV_EPOCHS), ("test", TEST_FINAL)):
        print(f"--- {split}  (total = summary mode + answer mode)")
        for label, run in runs.items():
            df = load(run)
            cells = []
            for stage, name in (("v2", "ranking"), ("v4", "coding")):
                tot, summ, ans = reasoning_free(df, stage)
                cells.append(f"{name}={tot:5.1f} ({summ:5.1f}+{ans:5.1f})")
            print(f"{label:32s} n={len(df):5d}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
