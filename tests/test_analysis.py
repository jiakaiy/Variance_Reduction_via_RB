"""Completed-run analysis preserves pairing and uncertainty definitions."""

import json
import pytest

from tools.analyze import collect, main
from rb_diffusion_rl import ALGORITHM_VERSION
from rb_diffusion_rl.config import Config


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def run(root, arm, seed=7, reward="outcome", correct=(0, 1), length=256, global_step=100):
    config = Config(
        dataset="countdown",
        arm=arm,
        seed=seed,
        mode="steps",
        max_steps=global_step,
        reward_function=reward,
        prompt_template="agrpo_adapted",
        max_completion_length=length,
    ).dict()
    write(root / "resolved_config.json", config)
    write(
        root / "identity.json",
        dict(
            base_model="same",
            dataset="data_hash",
            algorithm_version=ALGORITHM_VERSION,
        ),
    )
    summary = dict(
        sampled_pass_at_1=sum(correct) / len(correct),
        problem_count=len(correct),
        answer_count=len(correct),
        mean_reward=0.2,
    )
    write(
        root / "completed.json",
        dict(
            completed=True,
            global_step=global_step,
            training_seconds=1000.0,
            final_validation={"candidate": summary},
        ),
    )
    write(
        root / "evaluation" / f"update_{global_step:04d}" / "candidate_answers.json",
        [dict(task_id=str(i), answers=[dict(correct=c)]) for i, c in enumerate(correct)],
    )
    (root / "logs").mkdir()
    (root / "logs/learning_curves.jsonl").write_text(
        json.dumps(dict(global_step=global_step, seconds=1000.0, report={"candidate": summary})) + "\n"
    )
    (root / "logs/updates.jsonl").write_text(
        json.dumps(
            dict(
                global_step=global_step,
                training_seconds=900.0,
                reward=0.2,
                accuracy=0.1,
                cost=dict(gradient_norm=2.0),
            )
        )
        + "\n"
    )


def test_final_update_path_and_one_seed_interval_withheld(tmp_path):
    run(tmp_path / "a", "A", correct=(0, 0))
    run(tmp_path / "b", "B", correct=(0, 1))
    report = collect(tmp_path, bootstrap=30)
    pair = next(p for p in report["paired_comparisons"] if p["contrast"] == "B-A")
    assert pair["status"] == "matched" and pair["mean_difference"] == 0.5
    assert pair["paired_seed_question_bootstrap_95_descriptive"] is None
    assert pair["uncertainty_status"] == "one_seed_no_across_seed_interval"
    assert len(report["training_curves"]) == len(report["validation_curves"]) == 2


def test_active_reward_and_protocol_differences_never_pooled(tmp_path):
    run(tmp_path / "a1", "A", reward="outcome")
    run(tmp_path / "a3", "A", reward="agrpo_style_safe")
    run(tmp_path / "a_other_length", "A", reward="outcome", length=128)
    report = collect(tmp_path, bootstrap=20)
    assert len(report["runs"]) == 3 and len(report["by_arm"]) == 3
    assert {row["reward_function"] for row in report["runs"]} == {"outcome", "agrpo_style_safe"}
    assert len({row["protocol_fingerprint"] for row in report["runs"]}) == 2


def test_duplicate_condition_is_error(tmp_path):
    run(tmp_path / "a", "A")
    run(tmp_path / "copy", "A")
    with pytest.raises(ValueError, match="Duplicate"):
        collect(tmp_path)


def test_multiseed_paired_prompt_bootstrap_and_csv(tmp_path):
    runs = tmp_path / "runs"
    run(runs / "a7", "A", 7, correct=(0, 0))
    run(runs / "b7", "B", 7, correct=(0, 1))
    run(runs / "a8", "A", 8, correct=(1, 0))
    run(runs / "b8", "B", 8, correct=(1, 0))
    out = tmp_path / "analysis"
    main(["--runs-root", str(runs), "--out", str(out), "--bootstrap", "30"])
    report = json.loads((out / "summary.json").read_text())
    pair = next(p for p in report["paired_comparisons"] if p["contrast"] == "B-A")
    assert pair["mean_difference"] == 0.25
    assert len(pair["paired_seed_question_bootstrap_95_descriptive"]) == 2
    for name in ("runs.csv", "training_curves.csv", "validation_curves.csv"):
        assert (out / name).is_file() and (out / name).read_text().strip()


def test_missing_raw_answers_does_not_fabricate_pair_statistics(tmp_path):
    run(tmp_path / "a", "A")
    run(tmp_path / "b", "B")
    (tmp_path / "b/evaluation/update_0100/candidate_answers.json").unlink()
    report = collect(tmp_path, bootstrap=20)
    pair = next(p for p in report["paired_comparisons"] if p["contrast"] == "B-A")
    assert pair["status"] == "missing_final_answer_files"
    assert "mean_difference" not in pair


def test_mismatched_questions_rejected(tmp_path):
    run(tmp_path / "a", "A")
    run(tmp_path / "b", "B")
    path = tmp_path / "b/evaluation/update_0100/candidate_answers.json"
    rows = json.loads(path.read_text())
    rows[0]["task_id"] = "other"
    write(path, rows)
    with pytest.raises(ValueError, match="Unmatched"):
        collect(tmp_path, bootstrap=20)


def test_final_update_between_validation_intervals_needs_no_reused_pointer(tmp_path):
    run(tmp_path / "a", "A", correct=(0, 0), global_step=103)
    run(tmp_path / "b", "B", correct=(0, 1), global_step=103)
    report = collect(tmp_path, bootstrap=20)
    pair = next(p for p in report["paired_comparisons"] if p["contrast"] == "B-A")
    assert pair["status"] == "matched" and pair["mean_difference"] == 0.5


def test_different_algorithm_versions_are_not_pooled(tmp_path):
    run(tmp_path / "a", "A")
    run(tmp_path / "b", "B")
    path = tmp_path / "b/identity.json"
    saved = json.loads(path.read_text())
    saved["algorithm_version"] = "different-algorithm"
    write(path, saved)
    report = collect(tmp_path, bootstrap=20)
    assert len({row["protocol_fingerprint"] for row in report["runs"]}) == 2
    assert all(pair["status"] == "incomplete_seed_grid" for pair in report["paired_comparisons"])


def test_completed_update_cannot_encode_an_external_path(tmp_path):
    run(tmp_path / "a", "A")
    run(tmp_path / "b", "B")
    path = tmp_path / "b/completed.json"
    saved = json.loads(path.read_text())
    saved["global_step"] = "../../elsewhere"
    write(path, saved)
    with pytest.raises(ValueError, match="nonnegative integer"):
        collect(tmp_path, bootstrap=20)
