import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch

from rb_diffusion_rl.config import Config
from rb_diffusion_rl.data.datasets import load_split, load_training_data
from rb_diffusion_rl.evaluation.evaluator import evaluate
from rb_diffusion_rl.models import llada
from rb_diffusion_rl.rollout import generate_completions, group_to_dict
from rb_diffusion_rl.runtime import file_hash
from rb_diffusion_rl.training.checkpoint import load_trained_lora, load_checkpoint
from rb_diffusion_rl.training.policy_gradient import accumulate_grads
from tests.helpers import tiny_model, task
from tools import import_checkpoint as importer


@pytest.fixture
def historical(tmp_path, monkeypatch):
    fixture = Path(__file__).parent / "fixtures/r5_import"
    provenance = json.loads((fixture / "PROVENANCE.json").read_text())
    for relative, expected in provenance["files"].items():
        assert file_hash(fixture / relative) == expected
    source = tmp_path / "source"
    shutil.copytree(fixture, source)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "pytorch_model.bin").write_bytes(b"SYNTHETIC_MODEL_PRESENCE_ONLY")
    calls = []

    # The historical synthetic fixture used a sentinel in place of a real model SHA.
    fingerprint_model = importer.fingerprint_model
    expected = fingerprint_model(model)["sha256"]

    def verify_tiny(path):
        calls.append(("verify", Path(path)))
        fp = fingerprint_model(path)
        return {"sha256": "SYNTHETIC_ONLY"} if fp["sha256"] == expected else fp

    def load_tiny(path, cfg):
        calls.append(("load", Path(path)))
        return tiny_model(cfg)

    monkeypatch.setattr(importer, "fingerprint_model", verify_tiny)
    monkeypatch.setattr(llada, "load_model_and_tokenizer", load_tiny)
    return SimpleNamespace(
        source=source, checkpoint=source / "run/checkpoints/latest.pt",
        config=source / "run/resolved_config.json", model=model,
        data=source / "data", out=tmp_path / "imported", calls=calls,
    )


def run_import(case, **overrides):
    values = dict(checkpoint=case.checkpoint, config=case.config, model_dir=case.model,
                  data_dir=case.data, output_dir=case.out)
    return importer.import_checkpoint(**(values | overrides))


def snapshot(root):
    return {str(path.relative_to(root)): file_hash(path) for path in root.rglob("*") if path.is_file()}


def scientific(value):
    if isinstance(value, dict):
        names = {
            "proposals": "sampled_idx", "order": "selected",
            "support_mass": "topk_mass", "cutoff_gap": "topk_gap",
            "policy_version": "model_version", "support_mass_mean": "topk_mass_mean",
            "prompt_profile": "prompt_template", "reward_profile": "reward_function",
        }
        return {names.get(key, key): scientific(item)
                for key, item in value.items() if "seconds" not in key}
    if isinstance(value, list):
        return [scientific(item) for item in value]
    return value


def test_actual_r5_import_preserves_every_tensor_and_source_byte(historical):
    case = historical
    before = snapshot(case.source)
    old = load_checkpoint(case.checkpoint)
    assert old["updates"] == 2 and old["optimizer"]["state"]
    summary = importer.main([
        "--checkpoint", str(case.source / "run"), "--config", str(case.config),
        "--model-dir", str(case.model), "--data-dir", str(case.data), "--out", str(case.out),
    ])
    new = load_checkpoint(case.out / "inference.pt")
    assert new["global_step"] == old["updates"]
    assert new["model_version"] == old["policy_version"]
    assert new["adapter"].keys() == old["adapter"].keys()
    for name, value in old["adapter"].items():
        assert new["adapter"][name].dtype == value.dtype
        assert torch.equal(new["adapter"][name], value)
    assert not {"format_version", "optimizer", "rng", "lifecycle"} & new.keys()
    assert new["training_resume_supported"] is False
    assert new["source_r5"]["identity"] == old["identity"]
    assert new["source_r5"]["config"] == json.loads(case.config.read_text())
    assert summary["source_checkpoint_sha256"] == file_hash(case.checkpoint)
    assert snapshot(case.source) == before
    assert case.calls == [("verify", case.model), ("load", case.model)]
    assert not (case.model / "model.sha256").exists() and not (case.model / ".cache").exists()
    cfg = Config.load(case.out / "resolved_config.json")
    assert cfg.reward_function == "outcome" and cfg.wandb_mode == "disabled"
    assert cfg.num_generations == 4 and cfg.max_completion_length == 4 and cfg.top_k == 8


def test_import_matches_original_r5_rollout_gradients_and_fixed_validation(historical):
    case = historical
    run_import(case)
    reference = load_checkpoint(case.source / "reference.pt")
    cfg = Config.load(case.out / "resolved_config.json")
    model = tiny_model(cfg)
    load_trained_lora(case.out / "inference.pt", model, cfg, case.data)
    for index, seed in enumerate((119, 120, 121)):
        group = generate_completions(model, task(), cfg, seed, reward_function=cfg.reward_function)
        assert scientific(group_to_dict(group, actions=True)) == scientific(reference["groups"][index])
        for method in ("order_only", "retained"):
            gradient, cost = accumulate_grads(model, [group], cfg, method=method, return_vector=True)
            assert torch.equal(gradient, reference["gradients"][method][index])
            assert scientific(cost) == scientific(reference["costs"][index][method])
    report = evaluate(model, load_split(case.data, "validation"), cfg, case.out / "validation",
                      cfg.reward_function, samplers=("candidate", "state_only"), seed=cfg.seed)
    assert scientific(report) == scientific(reference["evaluation"])


def test_imported_checkpoint_runs_evaluation_variance_and_efficiency_clis(historical):
    import evaluate as evaluation_cli
    from rb_diffusion_rl.diagnostics import diagnose, probe_variance

    case = historical
    run_import(case)
    before = snapshot(case.source)
    common = ["--config", str(case.out / "resolved_config.json"),
              "--model-dir", str(case.model), "--data-dir", str(case.data),
              "--checkpoint", str(case.out / "inference.pt"), "--tasks", "1"]
    report = evaluation_cli.main([*common, "--out", str(case.out / "eval"),
                                  "--sampler", "candidate", "--draws", "2"])
    assert report["candidate"]["problem_count"] == 1
    result = probe_variance.main([*common, "--out", str(case.out / "probe"),
                                  "--groups", "2", "--directions", "2", "--bootstrap", "20"])
    assert result == {"completed": True, "context_count": 1}
    probe = json.loads((case.out / "probe/summary.json").read_text())
    assert probe["adapter_unchanged"] and probe["contexts"][0]["parameter_count"] == 64
    reference = load_checkpoint(case.source / "reference.pt")
    for report in (probe, reference["probe"]):
        for context in report["contexts"]:
            context.pop("scope")
            context.pop("interpretation")
    assert scientific(probe) == scientific(reference["probe"])
    diagnose.main(["efficiency", *common, "--out", str(case.out / "efficiency"),
                   "--groups", "2", "--pilot-groups", "2", "--reference-groups", "4",
                   "--replicates", "2", "--bootstrap", "20"])
    assert (case.out / "efficiency/summary.json").is_file()
    records = case.out / "efficiency/records"
    observed = {str(path.relative_to(records)) for path in records.rglob("*.pt")}
    assert observed == reference["efficiency_gradients"].keys()
    for path in records.rglob("*.pt"):
        vector = torch.load(path, weights_only=True)
        assert vector.shape == (64,) and torch.isfinite(vector).all()
        assert torch.equal(vector, reference["efficiency_gradients"][str(path.relative_to(records))])
    assert snapshot(case.source) == before


@pytest.mark.parametrize("field", ["token_temperature", "validation_samplers"])
def test_missing_original_config_is_not_filled_from_new_defaults(historical, field):
    case = historical
    raw = json.loads(case.config.read_text())
    raw.pop(field)
    case.config.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="complete original R5"):
        run_import(case)
    assert not case.calls and not case.out.exists()


def test_original_40_field_r5_config_keeps_its_validation_protocol(historical):
    case = historical
    old = load_checkpoint(case.checkpoint)
    old["identity"].pop("experiment_config")
    torch.save(old, case.checkpoint)
    raw = json.loads(case.config.read_text())
    case.config.write_text(json.dumps({key: raw[key] for key in importer.R5_FIELDS}))
    run_import(case)
    cfg = Config.load(case.out / "resolved_config.json")
    assert cfg.eval_samplers == ("candidate", "state_only")
    assert cfg.eval_seed is None and cfg.eval_bootstrap == 20


@pytest.mark.parametrize("mutation", [
    "config", "experiment_config", "dataset_bytes", "manifest", "model", "model_bytes"
])
def test_changed_original_model_data_or_config_is_rejected(historical, monkeypatch, mutation):
    case = historical
    if mutation in ("config", "experiment_config"):
        raw = json.loads(case.config.read_text())
        raw["token_temperature" if mutation == "config" else "validation_seed"] = 17
        case.config.write_text(json.dumps(raw))
    elif mutation in ("dataset_bytes", "manifest"):
        path = case.data / ("train.jsonl" if mutation == "dataset_bytes" else "manifest.json")
        path.write_bytes(path.read_bytes() + b"\n")
    elif mutation == "model_bytes":
        (case.model / "pytorch_model.bin").write_bytes(b"WRONG_BYTES")
    else:
        def different_model(path, cfg, **kwargs):
            model = tiny_model(cfg)
            model.model_id = "DIFFERENT_MODEL"
            return model
        monkeypatch.setattr(llada, "load_model_and_tokenizer", different_model)
    with pytest.raises((RuntimeError, ValueError)):
        run_import(case)
    assert not case.out.exists()


@pytest.mark.parametrize("mutation", ["missing", "extra", "shape", "dtype", "nan", "not_tensor"])
def test_incompatible_parameter_is_never_silently_ignored(historical, mutation):
    case = historical
    old = load_checkpoint(case.checkpoint)
    tensors = old["adapter"]
    key = next(iter(tensors))
    if mutation == "missing":
        tensors.pop(key)
    elif mutation == "extra":
        tensors["unexpected.lora_A"] = torch.ones(1)
    elif mutation == "shape":
        tensors[key] = tensors[key][:-1]
    elif mutation == "dtype":
        tensors[key] = tensors[key].double()
    elif mutation == "nan":
        tensors[key].flatten()[0] = float("nan")
    else:
        tensors[key] = tensors[key].tolist()
    torch.save(old, case.checkpoint)
    with pytest.raises(ValueError, match="LoRA"):
        run_import(case)
    assert not case.out.exists()


@pytest.mark.parametrize("field,value", [("prompt_profile", "agrpo_style"),
                                         ("reward_profile", "r4_shaped"),
                                         ("quadrature_backend", "legacy"),
                                         ("skip_all_zero_backward", True)])
def test_conflicting_original_metadata_is_rejected(historical, field, value):
    case = historical
    old = load_checkpoint(case.checkpoint)
    old["identity"].pop("experiment_config")
    torch.save(old, case.checkpoint)
    raw = json.loads(case.config.read_text())
    raw[field] = value
    case.config.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="conflicts with checkpoint"):
        run_import(case)
    assert not case.out.exists()


def test_imported_artifact_cannot_resume_training(historical):
    from rb_diffusion_rl.training.trainer import train

    case = historical
    run_import(case)
    cfg = Config.load(case.out / "resolved_config.json")
    tasks, valid = load_training_data(case.data, cfg)
    attempted = case.out / "resume_attempt"
    (attempted / "checkpoints").mkdir(parents=True)
    shutil.copy2(case.out / "inference.pt", attempted / "checkpoints/latest.pt")
    shutil.copy2(case.out / "resolved_config.json", attempted / "resolved_config.json")
    before = file_hash(attempted / "checkpoints/latest.pt")
    with pytest.raises(RuntimeError, match="Resume requires"):
        train(tiny_model(cfg), cfg, tasks, valid, case.data, attempted, resume=True)
    assert file_hash(attempted / "checkpoints/latest.pt") == before


def test_import_never_overwrites_inputs_or_existing_outputs(historical):
    case = historical
    before = snapshot(case.source)
    with pytest.raises(ValueError, match="outside every source"):
        run_import(case, output_dir=case.source / "run/converted")
    run_import(case)
    exported = snapshot(case.out)
    with pytest.raises(FileExistsError):
        run_import(case)
    assert snapshot(case.source) == before and snapshot(case.out) == exported
