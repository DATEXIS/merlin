"""
Per-stage acceptance and regeneration burden of the generator--verifier loop
(ARR 2026-09 review, R1 point 2), recovered from the W&B console logs of the
generation runs in datexis-phd/merlin-generation.

Nothing about per-round acceptance is logged as a metric. What the logs do
have is one tqdm bar per budget round whose total is len(work_df), i.e. the
number of admissions still pending (sent to the generator) in that round.
Summing those per run reproduces the logged `used_budget` summary exactly for
all 21 runs, which is the sanity check printed below. Per-admission final
state (unscored / still below threshold after the last round / accepted) is
read from the local data/results/gen_data parquets.

How the loop actually behaves (src/pipeline/pipeline.py), which the numbers
below follow rather than the paper's wording:
- An admission is regenerated while `score <= tau` (V3 also while v3 < v2).
  The released dataset accepts `score >= tau` (build_instructions.py), so at
  V2 an RR of exactly 0.5 (rank 2) is regenerated but later accepted.
- A NaN score (no candidate parsed) fails the `<=` comparison, so unscorable
  admissions leave the loop after round 1 and are never regenerated.
- Budgets are 4 or 5 rounds per stage depending on the run, 30 candidates
  per prompt throughout.

Scope: the generation runs cover 37,413 admission-runs, a superset of the
released 31,200 chains (Qwen/Llama ran more back-pain and dyspnea admissions
than MedGemma), so report the outputs as rates. Known gaps:
- MedGemma dyspnea: local parquet has 3,012 rows, the only W&B run 1,506;
  final-state fractions come from the parquet, round counts from the run.
- Llama/Qwen headache are stitched from a failed run plus its checkpoint
  resume. Llama headache V4 rounds 3-5 are truncated in the console log, so
  that stage's prompt total comes from the used_budget difference.
- Wall-clock hours span heterogeneous hardware (1-4x A100/H200/B200); they
  are shares of time, not GPU-hours.

Run from repo root: python scripts/analysis/regeneration_burden.py
(first run downloads ~56 MB of console logs into data/results/gen_logs/)
"""
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import wandb

ENTITY_PROJECT = "datexis-phd/merlin-generation"
GEN_DATA = Path("data/results/gen_data")
LOG_DIR = Path("data/results/gen_logs")
OUT_RUN_STAGE = Path("data/results/eval/summary/regeneration_burden_by_run_stage.csv")
OUT_STAGE = Path("data/results/eval/summary/regeneration_burden_by_stage.csv")
OUT_MODEL_STAGE = Path("data/results/eval/summary/regeneration_burden_by_model_stage.csv")

NUM_CANDIDATES = 30
THRESHOLDS = {1: 0.6, 2: 0.5, 3: 0.8, 4: 0.55}
QWEN, LLAMA, MEDGEMMA = "Qwen3-32B", "Llama-3.3-70B-Instruct", "medgemma-27b-it"

# (model, chief complaint) -> W&B run ids whose output is in gen_data, in order.
# Two ids = failed run followed by its checkpoint resume.
CANONICAL_RUNS = {
    (QWEN, "abdominal_pain"): ["tj1c8kgx"],
    (LLAMA, "abdominal_pain"): ["jjkyolq3"],
    (MEDGEMMA, "abdominal_pain"): ["hm7vfwww"],
    (QWEN, "back_pain"): ["l7rftn53"],
    (LLAMA, "back_pain"): ["2y9rfrda"],
    (MEDGEMMA, "back_pain"): ["m0v4a7ut"],
    (QWEN, "chest_pain"): ["qe2ji2fg"],
    (LLAMA, "chest_pain"): ["i5nj345z"],
    (MEDGEMMA, "chest_pain"): ["ljtiy74a"],
    (QWEN, "cough"): ["mu2y8k85"],
    (LLAMA, "cough"): ["ivq0nymv"],
    (MEDGEMMA, "cough"): ["7ibfai1h"],
    (QWEN, "diarrhea"): ["gfw47cmo"],
    (LLAMA, "diarrhea"): ["suw1c1hh"],
    (MEDGEMMA, "diarrhea"): ["kegd22ir"],
    (QWEN, "dyspnea"): ["n2x70zuc"],
    (LLAMA, "dyspnea"): ["v46x44sa"],
    (MEDGEMMA, "dyspnea"): ["b68ge8al"],
    (QWEN, "headache"): ["c3st19tb", "xbns70wi"],
    (LLAMA, "headache"): ["uevmxqam", "gm1gd5y4"],
    (MEDGEMMA, "headache"): ["xabj669i"],
}
# Stages whose console log lost rounds: prompt total = used_budget(resume) - used_budget(failed)
TRUNCATED_STAGES = {(LLAMA, "headache", 4): ("uevmxqam", "gm1gd5y4")}

ROUND_START = re.compile(r"^(\S+ \S+),\d+ - INFO - V(\d) start (\d+)/(\d+)")
ROUND_END = re.compile(r"^(\S+ \S+),\d+ - INFO - V(\d) end (\d+)/(\d+)")
PROGRESS_BAR = re.compile(r"\|\s*\d+/(\d+) \[")


def download_logs(api: wandb.Api, run_ids: list[str]) -> None:
    def fetch(run_id: str) -> None:
        if (LOG_DIR / run_id / "output.log").exists():
            return
        log_file = next(f for f in api.run(f"{ENTITY_PROJECT}/{run_id}").files()
                        if f.name == "output.log")
        log_file.download(root=str(LOG_DIR / run_id), replace=True)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(fetch, run_ids))


def parse_rounds(run_id: str) -> list[dict]:
    """One dict per budget round: stage, round, pending admissions, start/end time."""
    text = (LOG_DIR / run_id / "output.log").read_text(errors="ignore")
    rounds, current = [], None
    for line in text.replace("\r", "\n").split("\n"):
        if m := ROUND_START.search(line):
            current = dict(stage=int(m.group(2)), round=int(m.group(3)), budget=int(m.group(4)),
                           t0=m.group(1), t1=None, pending=None)
            rounds.append(current)
        elif (m := ROUND_END.search(line)) and current:
            current["t1"] = m.group(1)
        elif current and (m := PROGRESS_BAR.search(line)):
            current["pending"] = max(current["pending"] or 0, int(m.group(1)))

    parse_time = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    for i, r in enumerate(rounds):
        end = r["t1"] or (rounds[i + 1]["t0"] if i + 1 < len(rounds) else None)
        r["hours"] = (parse_time(end) - parse_time(r["t0"])).total_seconds() / 3600 if end else np.nan
    return [r for r in rounds if r["pending"] is not None]


def run_stage_table(used_budget: dict[str, int]) -> pd.DataFrame:
    rows = []
    for (model, cc), run_ids in CANONICAL_RUNS.items():
        # later (resumed) runs overwrite the crashed round of the failed run
        rounds = {(r["stage"], r["round"]): r for run_id in run_ids for r in parse_rounds(run_id)}
        gen = pd.read_parquet(GEN_DATA / model / f"cc_{cc}.pq",
                              columns=[f"v{v}_score" for v in range(1, 5)])
        for stage in range(1, 5):
            stage_rounds = [rounds[k] for k in sorted(rounds) if k[0] == stage]
            score = gen[f"v{stage}_score"]
            pending = score <= THRESHOLDS[stage]
            if stage == 3:
                pending |= gen["v3_score"] < gen["v2_score"]
            row = dict(
                model=model, chief_complaint=cc, stage=stage, run_ids="+".join(run_ids),
                budget=stage_rounds[0]["budget"], n_admissions=stage_rounds[0]["pending"],
                n_admissions_gen_data=len(gen),
                **{f"pending_round{r['round']}": r["pending"] for r in stage_rounds},
                prompts=sum(r["pending"] for r in stage_rounds),
                hours_round1=stage_rounds[0]["hours"],
                hours_regeneration=np.nansum([r["hours"] for r in stage_rounds[1:]]),
                frac_unscored=score.isna().mean(),
                frac_below_threshold_final=(pending & score.notna()).mean(),
                frac_accepted_dataset_rule=((score > 0) & (score >= THRESHOLDS[stage])).mean(),
            )
            if (model, cc, stage) in TRUNCATED_STAGES:
                failed, resumed = TRUNCATED_STAGES[(model, cc, stage)]
                row["prompts"] = used_budget[resumed] - used_budget[failed]
            rows.append(row)

    df = pd.DataFrame(rows)
    for (model, cc), run_ids in CANONICAL_RUNS.items():
        parsed = df[(df.model == model) & (df.chief_complaint == cc)].prompts.sum()
        logged = used_budget[run_ids[-1]]
        status = "ok" if parsed == logged else "MISMATCH"
        print(f"{model:24s} {cc:15s} prompts parsed={parsed:6d} used_budget={logged:6d} {status}")
    return df


def summarize(g: pd.DataFrame) -> pd.Series:
    n = g.n_admissions.sum()
    weighted = lambda col: (g[col] * g.n_admissions).sum() / n
    regenerated = g.pending_round2.sum() / n
    unscored = weighted("frac_unscored")
    below_final = weighted("frac_below_threshold_final")

    later_round_pass = {}
    for r in range(2, 5):
        both = g[g[f"pending_round{r}"].notna() & g.get(f"pending_round{r + 1}", pd.Series(dtype=float)).notna()]
        later_round_pass[f"pct_pass_round{r + 1}_of_pending"] = (
            100 * (1 - both[f"pending_round{r + 1}"].sum() / both[f"pending_round{r}"].sum())
            if len(both) else np.nan)

    return pd.Series({
        "n_admission_runs": int(n),
        "pct_accepted_round1": 100 * (1 - regenerated - unscored),
        "pct_regenerated": 100 * regenerated,
        "pct_unscored_not_regenerated": 100 * unscored,
        "pct_rescued_of_regenerated": 100 * (regenerated - below_final) / regenerated,
        "pct_below_threshold_after_last_round": 100 * below_final,
        "pct_accepted_loop_rule_of_scored": 100 * (1 - below_final / (1 - unscored)),
        "pct_accepted_dataset_rule": 100 * weighted("frac_accepted_dataset_rule"),
        **later_round_pass,
        "prompts_per_admission": g.prompts.sum() / n,
        "candidates_per_admission": NUM_CANDIDATES * g.prompts.sum() / n,
        "pct_wallclock_regeneration": 100 * g.hours_regeneration.sum()
                                      / (g.hours_round1.sum() + g.hours_regeneration.sum()),
    })


def main():
    api = wandb.Api(timeout=120)
    run_ids = [i for ids in CANONICAL_RUNS.values() for i in ids]
    download_logs(api, run_ids)
    used_budget = {i: api.run(f"{ENTITY_PROJECT}/{i}").summary.get("used_budget") for i in run_ids}

    df = run_stage_table(used_budget)
    by_stage = df.groupby("stage").apply(summarize, include_groups=False).round(1)
    by_model_stage = df.groupby(["model", "stage"]).apply(summarize, include_groups=False).round(1)

    OUT_RUN_STAGE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_RUN_STAGE, index=False)
    by_stage.to_csv(OUT_STAGE)
    by_model_stage.to_csv(OUT_MODEL_STAGE)

    n = df[df.stage == 1].n_admissions.sum()
    hours = df.hours_round1.sum() + df.hours_regeneration.sum()
    print(f"\n{by_stage.T.to_string()}\n")
    print(f"Total prompts {df.prompts.sum():,} x {NUM_CANDIDATES} = "
          f"{NUM_CANDIDATES * df.prompts.sum():,} sampled candidates over {n:,} admission-runs")
    print(f"Prompts per admission-run (4 stages): {df.prompts.sum() / n:.2f} (4.0 without regeneration)")
    print(f"Wall-clock: {hours:.0f} h, {df.hours_regeneration.sum():.0f} h in regeneration rounds")
    print(f"Prompts per admission-run by model:\n"
          f"{(df.groupby('model').prompts.sum() / df[df.stage == 1].groupby('model').n_admissions.sum()).round(2)}")
    print(f"\nWrote {OUT_RUN_STAGE}, {OUT_STAGE}, {OUT_MODEL_STAGE}")


if __name__ == "__main__":
    main()
