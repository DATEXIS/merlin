"""In-cluster per-epoch eval of one run_plan.yaml training job (eval_config.yaml `Watch:`).

Runs as its own k8s Job next to training, so nothing depends on a laptop:
  1. Every checkpoint whose trainer_state.json exists (HF Trainer writes it
     after weights + optimizer) gets a DEV eval via eval_checkpoints.eval_one,
     started as soon as it appears -- while training continues.
  2. Once the training Job succeeded and every epoch is dev-evaluated, the best
     epoch is picked by Analysis.primary_metric, computed with
     eval_results.evaluate_one exactly like `eval_analysis.py new_evals`, and
     chosen by argmax like checkpoint_plots.run() (ties -> earliest epoch).
  3. That epoch alone gets a TEST eval.

Idempotent: an eval counts as done iff W&B has a finished run of that name that
logged its eval_results_<name> artifact, so a restarted pod resumes instead of
redoing work. Progress goes to the W&B run watch-<job_name>. Never deletes
checkpoints.
"""

import concurrent.futures as cf
import json
import subprocess
import time
from pathlib import Path

import wandb

from scripts.eval.eval_checkpoints import eval_one, eval_job_name
from src.eval.eval_results import evaluate_one, get_api
from src.kubernetes.yaml_spawner import get_kubectl_path

DOWNLOAD_DIR = Path("/tmp/eval_downloads")


def only(items: list, what: str):
    assert len(items) == 1, f"expected exactly one {what}, found {len(items)}"
    return items[0]


def run_spec(plan: dict, job_name: str) -> dict:
    """The run's training settings as launch_all.py applies them (defaults + overrides)."""
    run = only([r for r in plan["runs"] if r["job_name"] == job_name], f"run_plan entry {job_name}")
    return {**plan["defaults"], "models_root": plan["models_root"], **run}


def manifest_for(spec: dict) -> dict:
    """The fields eval_one reads from a checkpoints.json manifest, from run_plan instead."""
    return {
        "job_name": spec["job_name"],
        "base_model": spec["model_name"],
        "finetuning_mode": "lora" if spec["use_lora"] else "full",
        "lora_r": spec["lora_r"] if spec["use_lora"] else -1,
    }


def eval_bases(eval_cfg: dict, spec: dict, watch_run: dict, test_client_job: dict) -> tuple:
    """Dev and test eval configs: shared eval_config settings, the run's PVC and
    server/client GPUs, plus the test Client_Job overrides for the test eval."""
    dev = {
        **eval_cfg,
        "models_root": spec["models_root"],
        "output_volume": spec.get("output_volume"),
        "Hardware": {**eval_cfg["Hardware"], "server_gpu": watch_run["server_gpu"],
                     "client_gpu": watch_run["client_gpu"]},
    }
    test = {**dev, "Client_Job": {**eval_cfg["Client_Job"], **test_client_job}}
    return dev, test


def completed_checkpoints(run_dir: Path) -> dict:
    """epoch -> checkpoint (manifest shape) for every checkpoint with trainer_state.json."""
    ckpts = {}
    for state_file in run_dir.glob("checkpoint-*/trainer_state.json"):
        state = json.loads(state_file.read_text())
        ckpts[round(state["epoch"])] = {
            "epoch": state["epoch"],
            "global_step": state["global_step"],
            "path": str(state_file.parent),
        }
    return dict(sorted(ckpts.items()))


def training_status(job_name: str, namespace: str) -> str:
    out = subprocess.run(
        [get_kubectl_path(), "get", "job", job_name, "-n", namespace,
         "-o", "jsonpath={.status.succeeded},{.status.failed}"],
        capture_output=True, text=True, check=True,
    ).stdout
    succeeded, failed = out.split(",")
    if succeeded == "1":
        return "succeeded"
    if failed not in ("", "0"):
        return "failed"
    return "running"


def eval_done(entity: str, project: str, name: str) -> bool:
    collection = f"eval_results_{name}"
    runs = get_api().runs(f"{entity}/{project}", filters={"display_name": name, "state": "finished"})
    return any(a.name.split(":")[0] == collection for run in runs for a in run.logged_artifacts())


def ensure_eval(analysis: dict, base: dict, manifest: dict, ckpt: dict, short_name: str) -> float:
    """Run this eval unless W&B already has it; return its primary metric."""
    name = eval_job_name(manifest, ckpt, short_name)
    if eval_done(analysis["entity"], analysis["project"], name):
        print(f"[watch] {name}: already on W&B, skipping eval", flush=True)
    else:
        _, label, ok = eval_one(base, manifest, ckpt, short_name=short_name)
        if not ok:
            raise RuntimeError(f"eval failed: {label}")
    metrics = evaluate_one(get_api(), analysis["entity"], analysis["project"], DOWNLOAD_DIR,
                           f"eval_results_{name}", analysis["as_percent"])
    print(f"[watch] {name}: {analysis['primary_metric']} = {metrics[analysis['primary_metric']]}", flush=True)
    return metrics[analysis["primary_metric"]]


def select_epoch(dev_scores: dict) -> int:
    """checkpoint_plots.run(): idxmax over the family's epoch-ordered dev rows."""
    return max(sorted(dev_scores), key=dev_scores.get)


def run_dev_evals(wb, eval_cfg: dict, spec: dict, watch_run: dict, dev_base: dict) -> tuple:
    """Dev-eval each epoch as it lands; return (dev_scores, checkpoints) once
    training succeeded and every epoch is scored."""
    analysis, metric = eval_cfg["Analysis"], eval_cfg["Analysis"]["primary_metric"]
    manifest = manifest_for(spec)
    run_dir = Path(spec["models_root"]) / spec["job_name"]
    futures = {}
    with cf.ThreadPoolExecutor(max_workers=spec["epochs"]) as pool:
        while True:
            status = training_status(spec["job_name"], eval_cfg["namespace"])
            ckpts = completed_checkpoints(run_dir)
            for epoch, ckpt in ckpts.items():
                if epoch not in futures:
                    print(f"[watch] epoch {epoch} complete ({ckpt['path']}) -> dev eval", flush=True)
                    futures[epoch] = pool.submit(ensure_eval, analysis, dev_base, manifest, ckpt,
                                                 watch_run["short_name"])
            dev_scores = {e: f.result() for e, f in futures.items() if f.done()}  # re-raises failed evals
            wb.log({"training_running": int(status == "running"),
                    "checkpoints_complete": len(ckpts),
                    "dev_evals_done": len(dev_scores),
                    **{f"dev {metric}/e{e}": s for e, s in dev_scores.items()}})
            print(f"[watch] training={status} checkpoints={sorted(ckpts)} dev_done={dev_scores}", flush=True)
            if status == "failed":
                wb.alert(title=f"{spec['job_name']} training FAILED", text=f"dev scores so far: {dev_scores}")
                raise RuntimeError(f"training job {spec['job_name']} failed")
            if status == "succeeded" and len(dev_scores) == len(ckpts):
                assert sorted(ckpts) == list(range(1, spec["epochs"] + 1)), \
                    f"expected epochs 1..{spec['epochs']}, found {sorted(ckpts)}"
                return dev_scores, ckpts
            time.sleep(eval_cfg["Watch"]["poll_seconds"])


def watch(eval_cfg: dict, plan: dict, job_name: str):
    w, analysis = eval_cfg["Watch"], eval_cfg["Analysis"]
    metric = analysis["primary_metric"]
    watch_run = only([r for r in w["runs"] if r["job_name"] == job_name], f"Watch run {job_name}")
    spec = run_spec(plan, job_name)
    dev_base, test_base = eval_bases(eval_cfg, spec, watch_run, w["test_client_job"])

    wb = wandb.init(project=w["wandb_project"], entity=analysis["entity"],
                    id=f"watch-{job_name}", name=f"watch-{job_name}", resume="allow",
                    config={"watch": watch_run, "primary_metric": metric})

    dev_scores, ckpts = run_dev_evals(wb, eval_cfg, spec, watch_run, dev_base)
    best = select_epoch(dev_scores)
    test_name = eval_job_name(manifest_for(spec), ckpts[best], watch_run["test_short_name"])
    wb.summary.update({"selected_epoch": best, f"dev {metric} (selected)": dev_scores[best],
                       "test_eval": test_name})
    wb.log({"dev_scores": wandb.Table(columns=["epoch", metric],
                                      data=[[e, s] for e, s in dev_scores.items()])})
    print(f"[watch] SELECTED EPOCH {best}: dev {metric} = {dev_scores[best]} "
          f"(all: {dev_scores}) -> test eval {test_name}", flush=True)
    wb.alert(title=f"{job_name}: selected epoch {best}",
             text=f"dev {metric} per epoch: {dev_scores}. Test eval {test_name} started.")

    test_score = ensure_eval(analysis, test_base, manifest_for(spec), ckpts[best],
                             watch_run["test_short_name"])
    wb.summary.update({f"test {metric}": test_score})
    print(f"[watch] DONE: {test_name} test {metric} = {test_score} (selected epoch {best})", flush=True)
    wb.alert(title=f"{job_name}: test eval done",
             text=f"selected epoch {best}; {test_name} test {metric} = {test_score}")
    wb.finish()
