"""Public module layout and model-code ignore rules."""

import importlib
from pathlib import Path
import pkgutil
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_package_root_is_small_and_all_modules_import():
    import rb_diffusion_rl

    assert {p.name for p in ROOT.glob("*.py")} == {"train.py", "evaluate.py"}
    package = Path(rb_diffusion_rl.__file__).parent
    assert {p.name for p in package.glob("*.py")} == {
        "__init__.py",
        "config.py",
        "rollout.py",
        "runtime.py",
        "experiment_setup.py",
    }
    for expected in (
        "models",
        "policy",
        "training",
        "data",
        "rewards",
        "evaluation",
        "diagnostics",
    ):
        assert (package / expected / "__init__.py").is_file()
    for info in pkgutil.walk_packages(rb_diffusion_rl.__path__, rb_diffusion_rl.__name__ + "."):
        importlib.import_module(info.name)

    assert (package / "diagnostics/diagnose.py").is_file()
    assert (package / "diagnostics/probe_variance.py").is_file()
    assert (ROOT / "tools/check_hardware.py").is_file()
    assert (ROOT / "tools/screen_configs.py").is_file()




def test_model_source_is_not_ignored_as_model_weights(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("Git is needed to check the repository ignore rules")
    (tmp_path / ".gitignore").write_text((ROOT / ".gitignore").read_text())
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    paths = [
        "rb_diffusion_rl/models/llada.py",
        "rb_diffusion_rl/models/lora.py",
        "models/weights.safetensors",
    ]
    for rel in paths:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n")
    result = subprocess.run(
        [
            "git",
            "-c",
            "core.excludesfile=/dev/null",
            "-C",
            str(tmp_path),
            "check-ignore",
            "--no-index",
            "--stdin",
        ],
        input="\n".join(paths) + "\n",
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0
    assert result.stdout.splitlines() == ["models/weights.safetensors"]
