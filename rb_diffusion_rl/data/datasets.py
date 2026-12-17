from __future__ import annotations
import hashlib
import json, unicodedata
from pathlib import Path
from rb_diffusion_rl.runtime import json_hash, file_hash, save_json
from rb_diffusion_rl.rewards.numeric import parse_number


def dedup_key(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def to_tasks(rows, dataset):
    by = {}
    train_dups = 0
    for row in rows:
        if dataset == "countdown":
            nums = row.get("nums", row.get("numbers"))
            if not isinstance(nums, (list, tuple)) or len(nums) != 3:
                continue
            if any(type(x) is not int or x <= 0 for x in nums):
                raise ValueError("Unexpected Countdown numbers")
            target = int(row["target"])
            key = json_hash([sorted(nums), target])
            task = {
                "dataset": dataset,
                "id": key,
                "numbers": sorted(nums),
                "target": target,
                "difficulty_proxy": "target_" + ("small" if target < 100 else "large"),
            }
        else:
            q = row["question"].strip()
            answer = str(row["answer"]).rsplit("####", 1)[-1].strip()
            parse_number(answer)
            key = json_hash(dedup_key(q))
            task = {
                "dataset": dataset,
                "id": key,
                "question": q,
                "answer": answer,
                "difficulty_proxy": "question_" + ("short" if len(q.split()) < 50 else "long"),
            }
        if key in by:
            if dataset == "gsm8k" and parse_number(by[key]["answer"]) != parse_number(task["answer"]):
                raise ValueError("Duplicate question with conflicting answer")
            train_dups += 1
        else:
            by[key] = task
    return list(by.values()), train_dups


def split_dataset(train, test, dataset, seed=20261102):
    train, train_dups = to_tasks(train, dataset)
    test, test_dups = to_tasks(test, dataset)
    test_ids = {r["id"] for r in test}
    removed = sum(r["id"] in test_ids for r in train)
    train = [r for r in train if r["id"] not in test_ids]
    train.sort(key=lambda r: json_hash([seed, r["id"]]))
    if dataset == "countdown":
        # All equivalent numbers/target problems were deduplicated BEFORE partitioning.
        n = len(train)
        num_test = max(1, int(0.1 * n))
        num_val = max(1, int(0.1 * n))
        test = train[:num_test]
        val = train[num_test : num_test + num_val]
        train = train[num_test + num_val :]
    else:
        num_val = max(1, int(0.1 * len(train)))
        val = train[:num_val]
        train = train[num_val:]
    if not train or not val or not test:
        raise ValueError("Not enough real rows to create three nonempty splits")
    return {"train": train, "validation": val, "test": test}, {
        "duplicate_train_rows": train_dups,
        "duplicate_test_rows": test_dups,
        "train_test_overlap_removed": removed,
        "seed": seed,
    }


def write_data(output_dir, splits, meta):
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        raise FileExistsError("Do not overwrite a prepared dataset; use a new directory")
    allsets = [set(r["id"] for r in splits[k]) for k in ("train", "validation", "test")]
    if any(allsets[i] & allsets[j] for i in range(3) for j in range(i)):
        raise ValueError("Cross-split leakage")
    records = {}
    for name, rows in splits.items():
        path = root / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        records[name] = {"count": len(rows), "sha256": file_hash(path)}
    save_json(
        root / "manifest.json",
        {
            "source": meta,
            "splits": records,
            "test_policy": "sealed for fitting and selection; only explicit final selection lock permits evaluation",
        },
    )


def load_split(root, name, limit=None, *, manifest=None):
    root = Path(root)
    manifest = manifest or json.loads((root / "manifest.json").read_text())
    content = (root / f"{name}.jsonl").read_bytes()
    entry = manifest["splits"][name]
    if hashlib.sha256(content).hexdigest() != entry["sha256"]:
        raise RuntimeError(f"Dataset checksum mismatch: {name}")
    rows = [json.loads(s) for s in content.splitlines() if s.strip()]
    return rows if limit is None else rows[:limit]


def load_training_data(root, args):
    """Verify train/validation bytes and retain the fixed validation prefix."""
    manifest = json.loads((Path(root) / "manifest.json").read_bytes())
    train_tasks = load_split(root, "train", manifest=manifest)
    eval_tasks = load_split(root, "validation", args.num_eval_tasks, manifest=manifest)
    if len(eval_tasks) != args.num_eval_tasks:
        raise ValueError(
            f"Need exactly {args.num_eval_tasks} validation questions; refusing silent shrink"
        )
    return train_tasks, eval_tasks


def get_questions(dataset, output_dir):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    repo = "Jiayi-Pan/Countdown-Tasks-3to4" if dataset == "countdown" else "openai/gsm8k"
    rev = HfApi().dataset_info(repo).sha
    ds = load_dataset(repo, *(["main"] if dataset == "gsm8k" else []), revision=rev)
    if dataset == "gsm8k":
        train = list(ds["train"])
        test = list(ds["test"])
    else:
        train = [r for split in ds.values() for r in split]
        test = []
    splits, meta = split_dataset(train, test, dataset)
    meta.update(
        {
            "repo": repo,
            "revision": rev,
            "dataset": dataset,
            "raw_train_sha256": json_hash(train),
            "raw_test_sha256": json_hash(test),
        }
    )
    write_data(output_dir, splits, meta)
