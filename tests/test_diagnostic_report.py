"""Read-only report integration; all fixtures are synthetic CPU diagnostics."""
import builtins
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from rb_diffusion_rl.diagnostics.reporting import make_report
from rb_diffusion_rl.diagnostics.local_variance import run_local
from rb_diffusion_rl.diagnostics.gradient_efficiency import efficiency_statistics, plan_budgets
from tests.test_local_diagnostics import fixture_cache


def inputs(tmp_path):
    cache, cfg, _ = fixture_cache()
    local_dir = tmp_path / "local"
    run_local(cache, cfg, local_dir, action_draws=8, score_draws=3, bootstrap=5)
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(16, 4))
    production = np.arange(12).reshape(2, 3, 2)
    costs = np.ones((2, 3, 2))
    plan = plan_budgets([[1., 1.5], [1., 1.5]], [.5, 2., 9.], 3)
    summary = efficiency_statistics(vectors @ vectors.T, production, np.arange(12, 16),
                                    costs, plan, bootstrap=5)
    summary.update(completed=True, run_id="synthetic", metadata={"source": "CPU fixture"})
    # This negative estimate must survive CSV/figure handling; it is not clipped.
    available = next(x for x in summary["budget_comparisons"] if x["status"] == "available")
    available["mse"]["retained"]["signed_reference_corrected_mse"] = -.125
    efficiency_dir = tmp_path / "efficiency"
    efficiency_dir.mkdir()
    (efficiency_dir / "summary.json").write_text(json.dumps(summary))
    return local_dir, efficiency_dir


def test_csv_reports_preserve_signed_mse_censoring_and_source_files(tmp_path):
    local_dir, efficiency_dir = inputs(tmp_path)
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for root in (local_dir, efficiency_dir) for p in root.iterdir() if p.is_file()}
    result = make_report(tmp_path / "report", local_dir, efficiency_dir)
    assert result["completed"] and len(result["tables"]) == 5
    assert result["plots"] == []
    with (tmp_path / "report" / "efficiency_budgets.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12  # 2 methods x 2 modes x 3 budgets, including failures.
    assert any(row["signed_reference_corrected_mse"] == "-0.125" for row in rows)
    assert {r["status"] for r in rows} == {"available", "censored_by_group_cap", "infeasible_zero_groups"}
    assert all(not r["signed_reference_corrected_mse"] for r in rows if r["status"] != "available")
    with (tmp_path / "report" / "local_states.csv").open() as handle:
        states = list(csv.DictReader(handle))
    assert len(states) == 1 and "approximate_probability_identity_estimate" in states[0]
    assert result["source_files"]
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in before.items())
    with pytest.raises(FileExistsError, match="new report"):
        make_report(tmp_path / "report", local_dir, efficiency_dir)


def test_invalid_or_incomplete_sources_do_not_create_output(tmp_path):
    local_dir, efficiency_dir = inputs(tmp_path)
    path = local_dir / "state_00000.json"
    value = json.loads(path.read_text()); value["run_identity"] = "wrong"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="identity differs"):
        make_report(tmp_path / "bad", local_dir=local_dir)
    assert not (tmp_path / "bad").exists()
    value = json.loads((efficiency_dir / "summary.json").read_text())
    value["completed"] = False
    (efficiency_dir / "summary.json").write_text(json.dumps(value))
    with pytest.raises(ValueError, match="not complete"):
        make_report(tmp_path / "bad", efficiency_dir=efficiency_dir)
    assert not (tmp_path / "bad").exists()


def test_only_cli_run_lock_allowed_in_preexisting_output(tmp_path):
    local_dir, _ = inputs(tmp_path)
    out = tmp_path / "report"
    out.mkdir(); (out / "run.lock").write_text("CLI owns this lock")
    make_report(out, local_dir=local_dir)
    assert (out / "run.lock").read_text() == "CLI owns this lock"
    other = tmp_path / "other"; other.mkdir(); (other / "unrelated.txt").write_text("preserve")
    with pytest.raises(FileExistsError):
        make_report(other, local_dir=local_dir)
    assert (other / "unrelated.txt").read_text() == "preserve"


def test_missing_matplotlib_fails_before_writes(tmp_path, monkeypatch):
    real_import = builtins.__import__
    def absent(name, *args, **kwargs):
        if name.startswith("matplotlib"):
            raise ImportError("simulated absent optional dependency")
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", absent)
    with pytest.raises(RuntimeError, match="Optional plots require matplotlib"):
        make_report(tmp_path / "report", local_dir=tmp_path / "unused", plots=True)
    assert not (tmp_path / "report").exists()


def test_optional_scientific_png_svg_outputs(tmp_path):
    pytest.importorskip("matplotlib")
    local_dir, efficiency_dir = inputs(tmp_path)
    result = make_report(tmp_path / "report", local_dir, efficiency_dir, plots=True)
    assert len(result["plots"]) == 8
    for name in result["plots"]:
        path = tmp_path / "report" / name
        assert path.stat().st_size > 500
        if path.suffix == ".png":
            assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        else:
            assert "<svg" in path.read_text()


def test_public_report_cli_requires_no_model_or_checkpoint(tmp_path, capsys):
    from rb_diffusion_rl.diagnostics.diagnose import main
    local_dir, _ = inputs(tmp_path)
    result = main(["report", "--local-dir", str(local_dir), "--out", str(tmp_path / "public_report")])
    assert result["completed"]
    assert json.loads(capsys.readouterr().out)["completed"]
    with (tmp_path / "public_report/local_states.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert "different_action_pairs_mean_half_squared_residual_distance" in rows[0]
