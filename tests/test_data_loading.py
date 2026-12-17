import json
from pathlib import Path

import pytest

from rb_diffusion_rl.data import datasets
from rb_diffusion_rl.runtime import file_hash, save_rng, set_random_seed
from tests.helpers import config, data
from tests.test_crash_recovery import _same


@pytest.mark.parametrize("dataset", ["countdown", "gsm8k"])
def test_training_loader_preserves_prepared_order_prefix_and_rng(tmp_path, dataset):
    if dataset == "countdown":
        rows = [{"nums": [i + 10, 2, 3], "target": i + 15} for i in range(40)]
        held_out = []
    else:
        rows = [{"question": f"Question {i}", "answer": "#### 1"} for i in range(40)]
        held_out = [{"question": "Final test only", "answer": "#### 2"}]
    splits, preparation = datasets.split_dataset(rows, held_out, dataset)
    datasets.write_data(tmp_path, splits, preparation)
    cfg = config(dataset=dataset, num_eval_tasks=2)
    set_random_seed(1234)
    before = save_rng()
    train_tasks, eval_tasks = datasets.load_training_data(tmp_path, cfg)
    assert train_tasks == splits["train"]
    assert eval_tasks == splits["validation"][:2]
    assert len(eval_tasks) == cfg.num_eval_tasks
    _same(before, save_rng())


@pytest.mark.parametrize("split", ["train", "validation"])
def test_training_loader_rejects_modified_split_before_parsing(tmp_path, split):
    data(tmp_path)
    with (tmp_path / f"{split}.jsonl").open("ab") as stream:
        stream.write(b"not valid JSON\n")
    with pytest.raises(RuntimeError, match=f"Dataset checksum mismatch: {split}"):
        datasets.load_training_data(tmp_path, config())


@pytest.mark.parametrize("test_file", ["present", "missing", "invalid"])
def test_training_loader_never_opens_test_or_rehashes_questions(tmp_path, monkeypatch, test_file):
    data(tmp_path)
    path = tmp_path / "test.jsonl"
    if test_file == "missing":
        path.unlink()
    elif test_file == "invalid":
        path.write_bytes(b"not JSON and not the manifest checksum")
    original_open = Path.open

    def open_without_test(path, *args, **kwargs):
        assert path != tmp_path / "test.jsonl", "Training opened the test split"
        return original_open(path, *args, **kwargs)

    def no_question_audit(*args, **kwargs):
        raise AssertionError("Training recalculated a canonical question hash")

    monkeypatch.setattr(Path, "open", open_without_test)
    monkeypatch.setattr(datasets, "json_hash", no_question_audit)
    train_tasks, eval_tasks = datasets.load_training_data(tmp_path, config())
    assert [row["id"] for row in train_tasks] == [str(i) for i in range(5)]
    assert [row["id"] for row in eval_tasks] == ["6", "7"]


def test_training_loader_uses_file_hashes_without_manifest_count_audit(tmp_path):
    data(tmp_path)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    for entry in manifest["splits"].values():
        entry["count"] = 999
    path.write_text(json.dumps(manifest))
    train_tasks, eval_tasks = datasets.load_training_data(tmp_path, config())
    assert len(train_tasks) == 5
    assert len(eval_tasks) == 2
    assert datasets.load_split(tmp_path, "validation", 999) == eval_tasks


@pytest.mark.parametrize("change", ["empty", "duplicate", "type", "overlap"])
def test_training_loader_does_not_repeat_preparation_audits(tmp_path, change):
    data(tmp_path)
    path = tmp_path / "train.jsonl"
    rows = datasets.load_split(tmp_path, "train")
    if change == "empty":
        rows = []
    elif change == "duplicate":
        rows.append(rows[0].copy())
    elif change == "type":
        rows[0]["dataset"] = "countdown"
    else:
        rows[0] = datasets.load_split(tmp_path, "validation")[0]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["splits"]["train"]["sha256"] = file_hash(path)
    manifest_path.write_text(json.dumps(manifest))
    train_tasks, eval_tasks = datasets.load_training_data(tmp_path, config())
    assert train_tasks == rows
    assert [row["id"] for row in eval_tasks] == ["6", "7"]


def test_fixed_validation_count_still_rejects_short_split(tmp_path):
    data(tmp_path)
    with pytest.raises(ValueError, match="Need exactly 3 validation questions"):
        datasets.load_training_data(tmp_path, config(num_eval_tasks=3))
