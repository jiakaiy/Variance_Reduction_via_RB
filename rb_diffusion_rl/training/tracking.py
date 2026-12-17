from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import warnings

from rb_diffusion_rl.runtime import save_json, restore_rng, save_rng


@contextmanager
def preserve_rng(operation=None):
    """Only W&B operations are best effort. Evaluation errors must propagate."""
    state = save_rng()
    try:
        yield
    except Exception as exc:
        if operation is None:
            raise
        warnings.warn(f"W&B {operation}: {exc}; training continues", RuntimeWarning)
    finally:
        restore_rng(state)


def _step_metrics(row):
    """Rows have already passed strict JSON serialization. Keep the public chart keys."""
    metrics = {f"train/{key}": value for key, value in row.items()
               if key not in ("global_step", "metrics", "cost")}
    metrics["trainer/global_step"] = row["global_step"]
    values = row.get("metrics", row.get("cost", {}))
    for name, value in values.items():
        key = "train/policy_gradient_surrogate" if name == "surrogate" else f"cost/{name}"
        metrics[key] = value
    if "gradient_norm" in values:
        metrics["train/gradient_norm"] = values["gradient_norm"]
    elapsed = row.get("training_seconds", row.get("seconds"))
    if elapsed is not None:
        metrics["trainer/training_seconds"] = metrics["train/cumulative_training_seconds"] = elapsed
    return metrics


def _eval_metrics(global_step, report, seconds):
    metrics = {"trainer/global_step": global_step, "trainer/training_seconds": seconds}
    for sampler in ("candidate", "state_only", "greedy_confidence_eval_only"):
        summary = report.get(sampler, {})
        for name, value in summary.items():
            if isinstance(value, (int, float)):
                metrics[f"validation/{sampler}/{name}"] = value
        ci = summary.get("problem_bootstrap_ci95_descriptive")
        if ci is not None:
            for suffix, value in zip(("lower", "upper"), ci):
                metrics[f"validation/{sampler}/descriptive_ci95_{suffix}"] = value
    if "seconds" in report:
        metrics["validation/seconds"] = report["seconds"]
    if "validation/candidate/sampled_pass_at_1" in metrics:
        metrics["validation/accuracy"] = metrics["validation/candidate/sampled_pass_at_1"]
    return metrics


class Tracker:
    """Separate SDK steps for training and validation at the same global update."""

    def __init__(self, run=None):
        self.run = run

    def log_step(self, row):
        if self.run is not None:
            with preserve_rng("log"):
                self.run.log(_step_metrics(row), step=2 * row["global_step"])

    def log_eval(self, global_step, report, seconds):
        if self.run is not None:
            with preserve_rng("log"):
                self.run.log(_eval_metrics(global_step, report, seconds), step=2 * global_step + 1)

    def finish(self, status="completed"):
        if self.run is not None:
            with preserve_rng("finish"):
                self.run.finish(exit_code=int(status == "failed"))
            self.run = None


def open_tracker(args, output_dir):
    if args.wandb_mode == "disabled":
        return Tracker()
    with preserve_rng("initialization"):
        import wandb as sdk

        root = Path(output_dir) / "tracking"
        identity_path = root / "run.json"
        expected = {"project": args.wandb_project, "entity": args.wandb_entity}
        if not identity_path.exists():
            save_json(identity_path, {**expected, "run_id": os.urandom(12).hex()})
        identity = json.loads(identity_path.read_text())
        if any(identity[key] != value for key, value in expected.items()):
            raise ValueError("W&B project/entity changed for this output directory")

        session = tempfile.mkdtemp(prefix="sdk-", dir=root)
        config = {k: v for k, v in args.dict().items() if not k.startswith("wandb_")}
        run = sdk.init(
            **expected, id=identity["run_id"], resume="allow" if args.wandb_mode == "online" else None,
            name=args.wandb_name or Path(output_dir).name, tags=list(args.wandb_tags),
            config=config, job_type="train", mode=args.wandb_mode, reinit=True, dir=session,
            allow_val_change=True,
            settings=sdk.Settings(console="off", disable_code=True, disable_git=True, init_timeout=15),
        )
        run.define_metric("trainer/global_step")
        for group in ("train/*", "cost/*", "validation/*"):
            run.define_metric(group, step_metric="trainer/global_step")
        return Tracker(run)
    return Tracker()


def check_connection(args):
    try:
        with preserve_rng():
            import wandb as sdk

            expected = {"project": args.wandb_project, "entity": args.wandb_entity}
            if sdk.Api(timeout=10).project(args.wandb_project, entity=args.wandb_entity) is None:
                raise RuntimeError("W&B project was not found")
            return {"ok": True, "sdk_version": sdk.__version__, "created_run": False, **expected}
    except Exception as exc:
        return {"ok": False, "type": type(exc).__name__, "message": str(exc), "created_run": False}
