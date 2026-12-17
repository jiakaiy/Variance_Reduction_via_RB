"""Only explicit model preparation reads the frozen weights for verification."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from rb_diffusion_rl.models import llada
from rb_diffusion_rl.runtime import json_hash, file_hash
from tools import manage


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    (root / "config.json").write_text('{"d_model":4096,"n_layers":32}')
    (root / "model.safetensors").write_bytes(b"synthetic weights: 1")
    (root / "tokenizer.json").write_text('{"tokens":["example"]}')
    (root / "modeling_llada.py").write_text("# synthetic source for fingerprint tests\n")
    (root / "README.md").write_text("Not part of the original content identity.")
    return root


def test_preflight_preserves_original_content_identity(snapshot):
    expected = {
        str(path.relative_to(snapshot)): file_hash(path)
        for path in sorted(snapshot.rglob("*"))
        if path.suffix in (".json", ".py", ".safetensors", ".bin", ".model", ".txt")
    }
    first = manage.fingerprint_model(snapshot)
    assert first["files"] == expected
    assert first["sha256"] == json_hash(expected)
    assert first["verification"] == "content_sha256"
    assert not (snapshot / ".cache").exists()
    assert not (snapshot / "model.sha256").exists()


def test_force_verification_rereads_every_file(snapshot, monkeypatch):
    first = manage.fingerprint_model(snapshot)
    reads = []

    def tracked_sha(path):
        reads.append(str(path.relative_to(snapshot)))
        return file_hash(path)

    monkeypatch.setattr(manage, "file_hash", tracked_sha)
    forced = manage.fingerprint_model(snapshot)
    assert reads == list(first["files"])
    assert forced["verification"] == "content_sha256"
    assert forced["sha256"] == first["sha256"]


@pytest.mark.parametrize("existing_cache", [False, True])
def test_readonly_verification_neither_reads_nor_writes_manifest(
    snapshot, monkeypatch, existing_cache
):
    cache = snapshot / ".cache" / "rb_model_manifest.json"
    if existing_cache:
        cache.parent.mkdir()
        cache.write_text("{}")
    before = (
        (cache.read_bytes(), cache.stat().st_mtime_ns, cache.stat().st_ctime_ns)
        if existing_cache
        else None
    )
    reads = []
    read_text = Path.read_text

    def tracked_sha(path):
        reads.append(path.name)
        return file_hash(path)

    def no_write(*args, **kwargs):
        pytest.fail("Read-only verification tried to write a cache")

    def no_cache_read(path, *args, **kwargs):
        if path == cache:
            pytest.fail("Read-only verification tried to read a cache")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(manage, "file_hash", tracked_sha)
    monkeypatch.setattr(manage, "save_json", no_write)
    monkeypatch.setattr(Path, "read_text", no_cache_read)
    result = manage.fingerprint_model(snapshot)
    assert result["verification"] == "content_sha256"
    assert set(reads) == set(result["files"])
    if existing_cache:
        assert (cache.read_bytes(), cache.stat().st_mtime_ns, cache.stat().st_ctime_ns) == before
    else:
        assert not cache.parent.exists()


@pytest.mark.parametrize(
    "change", ["contents_same_size_and_mtime", "replace_inode", "add", "remove"]
)
def test_snapshot_changes_rehash(snapshot, change):
    first = manage.fingerprint_model(snapshot)
    weight = snapshot / "model.safetensors"
    if change == "contents_same_size_and_mtime":
        original = weight.stat()
        weight.write_bytes(b"synthetic weights: 2")
        os.utime(weight, ns=(original.st_atime_ns, original.st_mtime_ns))
        assert weight.stat().st_size == original.st_size
        assert weight.stat().st_mtime_ns == original.st_mtime_ns
    elif change == "replace_inode":
        replacement = snapshot / "replacement.tmp"
        replacement.write_bytes(b"synthetic weights: 2")
        replacement.replace(weight)
    elif change == "add":
        (snapshot / "special_tokens_map.json").write_text('{"mask_token":"<mask>"}')
    else:
        (snapshot / "modeling_llada.py").unlink()
    second = manage.fingerprint_model(snapshot)
    assert second["verification"] == "content_sha256"
    assert second["sha256"] != first["sha256"]
    assert second["sha256"] == manage.fingerprint_model(snapshot)["sha256"]


@pytest.mark.parametrize(
    "corruption", ["truncated", "list", "schema", "digest", "file_hash", "missing_file"]
)
def test_invalid_manifest_cannot_bypass_content_hashing(snapshot, corruption):
    first = manage.fingerprint_model(snapshot)
    path = snapshot / ".cache" / "rb_model_manifest.json"
    path.parent.mkdir()
    manifest = {"schema": 1, **first, "files": first["files"].copy()}
    if corruption == "truncated":
        path.write_text('{"schema":')
    elif corruption == "list":
        path.write_text("[]")
    else:
        if corruption == "schema":
            manifest["schema"] = -1
        elif corruption == "digest":
            manifest["sha256"] = "0" * 64
        elif corruption == "file_hash":
            manifest["files"]["config.json"] = "not a hash"
            manifest["sha256"] = json_hash(manifest["files"])
        else:
            del manifest["files"]["config.json"]
            manifest["sha256"] = json_hash(manifest["files"])
        path.write_text(json.dumps(manifest))
    repaired = manage.fingerprint_model(snapshot)
    assert repaired["verification"] == "content_sha256"
    assert repaired["files"] == first["files"]
    assert repaired["sha256"] == first["sha256"]


def test_changing_file_while_hashing_is_rejected(snapshot, monkeypatch):
    def changing_sha(path):
        result = file_hash(path)
        if path.name == "model.safetensors":
            path.write_bytes(b"weights changed during verification")
        return result

    monkeypatch.setattr(manage, "file_hash", changing_sha)
    with pytest.raises(RuntimeError, match="changed during hash"):
        manage.fingerprint_model(snapshot)
    assert not (snapshot / ".cache" / "rb_model_manifest.json").exists()


@pytest.mark.parametrize("write_id", [False, True])
def test_explicit_verification_and_loader_identity(snapshot, monkeypatch, write_id):
    fp = manage.fingerprint_model(snapshot)
    args = ["fingerprint-model", "--model-dir", str(snapshot)]
    manage.main(args + ["--expected-sha256", fp["sha256"]] + ["--write-id"] * write_id)
    expected = fp["sha256"] if write_id else llada.MODEL_ID
    assert (snapshot / "model.sha256").exists() == write_id

    # Mock only external model construction. Any hidden rehash or manifest access must fail.
    def unexpected_read(*args, **kwargs):
        pytest.fail("Normal loading must not inspect or hash the model snapshot")

    model = SimpleNamespace(to=lambda device: None)
    factory = SimpleNamespace(from_pretrained=lambda *a, **kw: model)
    hf = SimpleNamespace(AutoModel=factory, AutoTokenizer=factory, AutoConfig=factory)
    model.d_model, model.n_layers = 4096, 32
    cfg = SimpleNamespace(gradient_checkpointing=False)
    monkeypatch.setitem(sys.modules, "transformers", hf)
    monkeypatch.setattr(llada.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(llada, "LLaDA", lambda model, tokenizer, args, model_id: model_id)
    (snapshot / "model.safetensors").write_bytes(b"intentional change")
    with monkeypatch.context() as guard:
        guard.setattr(manage, "file_hash", unexpected_read)
        guard.setattr(Path, "rglob", unexpected_read)
        assert llada.load_model_and_tokenizer(snapshot, cfg) == expected

    with pytest.raises(ValueError, match="Model SHA256 mismatch"):
        manage.main(args + ["--expected-sha256", fp["sha256"], "--write-id"])
    label = snapshot / "model.sha256"
    assert label.exists() == write_id
    if write_id:
        assert label.read_text().strip() == expected
    label.write_text("not a model digest")
    with pytest.raises(ValueError, match="Invalid model ID"):
        llada.load_model_and_tokenizer(snapshot, cfg)


def test_cache_write_failure_does_not_block_verified_readonly_model(snapshot, monkeypatch):
    def read_only(*args, **kwargs):
        raise PermissionError("read-only model snapshot")

    monkeypatch.setattr(manage, "save_json", read_only)
    monkeypatch.setattr(manage, "atomic_write", read_only)
    manage.main(["fingerprint-model", "--model-dir", str(snapshot)])
    assert not (snapshot / ".cache").exists()
    assert not (snapshot / "model.sha256").exists()


def test_concurrent_verification_has_no_shared_writes(snapshot):
    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(manage.fingerprint_model, [snapshot] * 8))
    assert len({result["sha256"] for result in results}) == 1
    assert not (snapshot / ".cache").exists()


def test_model_may_live_under_a_parent_named_cache(tmp_path):
    root = tmp_path / ".cache" / "huggingface" / "snapshot"
    root.mkdir(parents=True)
    (root / "config.json").write_text("{}")
    (root / "model.bin").write_bytes(b"synthetic")
    assert manage.fingerprint_model(root)["verification"] == "content_sha256"


@pytest.mark.parametrize("missing", ["config.json", "model.safetensors"])
def test_incomplete_snapshot_still_rejected(snapshot, missing):
    manage.fingerprint_model(snapshot)
    (snapshot / missing).unlink()
    with pytest.raises(FileNotFoundError, match="Incomplete local model snapshot"):
        manage.fingerprint_model(snapshot)
