import json
import math
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from rb_diffusion_rl.models.llada import LLaDA
from rb_diffusion_rl.config import Config
from rb_diffusion_rl.data.datasets import write_data


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(83)
        self.emb = nn.Embedding(17, 8)
        self.q_proj = nn.Linear(8, 8, bias=False)
        self.v_proj = nn.Linear(8, 8, bias=False)
        self.head = nn.Linear(8, 17)

    def forward(self, input_ids, use_cache=False, return_dict=True):
        h = self.emb(input_ids)
        h = h + torch.tanh(self.q_proj(h + h.mean(1, keepdim=True)))
        h = h + torch.tanh(self.v_proj(h + h.mean(1, keepdim=True)))
        return SimpleNamespace(logits=self.head(h))


class Tok:
    eos_token_id = None

    def apply_chat_template(self, *args, **kwargs):
        return [1, 2, 3]

    def decode(self, ids, **kwargs):
        return "<answer>" + str(sum(ids) % 2 + 1) + "</answer>"


def config(**kw):
    vals = dict(
        # The original exact snapshots use serial execution with no zero skipping.
        generation_batch_size=1,
        gradient_batch_size=1,
        skip_all_zero_backward=False,
        gradient_checkpointing=True,
        dataset="gsm8k",
        top_k=8,
        num_generations=4,
        max_completion_length=4,
        block_length=4,
        num_transfer_tokens=2,
        max_prompt_length=6,
        lora_r=2,
        lora_alpha=4.0,
        lora_target_modules=("q_proj", "v_proj"),
        learning_rate=0.01,
        quadrature_nodes=32,
        max_quadrature_nodes=512,
        max_steps=2,
        num_eval_tasks=2,
        num_eval_generations=2,
        eval_steps=1,
        eval_bootstrap=20,
    )
    vals.update(kw)
    return Config(**vals).validate()


def rank128_config(*, arm, num_generations=16, **kw):
    """Shared rank-128 boundary and distributed tests use four trajectories per batch."""
    return config(
        arm=arm,
        num_generations=num_generations,
        lora_r=128,
        lora_alpha=256.0,
        learning_rate=3e-6,
        generation_batch_size=4,
        gradient_batch_size=4,
        skip_all_zero_backward=True,
        **kw,
    )


def tiny_model(cfg=None):
    return LLaDA(Tiny().eval(), Tok(), cfg or config(), "SYNTHETIC_ONLY", 16)


def task(i=0):
    return {
        "dataset": "gsm8k",
        "id": str(i),
        "question": f"Synthetic fixture {i}, not real benchmark",
        "answer": "1",
        "difficulty_proxy": "synthetic",
    }


def data(root):
    write_data(
        root,
        {
            "train": [task(i) for i in range(5)],
            "validation": [task(i) for i in range(6, 8)],
            "test": [task(i) for i in range(9, 11)],
        },
        {"type": "SYNTHETIC_TEST_ONLY"},
    )


def cli_inputs(tmp, weights):
    cfg = config(max_steps=2, num_generations=2, top_k=4, arm="B")
    conf = tmp / "config.json"
    conf.write_text(json.dumps(cfg.dict()))
    d = tmp / "data"
    data(d)
    model = tmp / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(weights)
    return cfg, conf, d, model


def cli_arguments(conf, model, d, out):
    return [
        "--config", str(conf),
        "--model-dir", str(model),
        "--data-dir", str(d),
        "--out", str(out),
    ]


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def scientific(value):
    if isinstance(value, dict):
        return {
            k: scientific(v) for k, v in value.items()
            if not isinstance(k, str) or not k.endswith("seconds")
        }
    if isinstance(value, list):
        return [scientific(v) for v in value]
    if isinstance(value, tuple):
        return tuple(scientific(v) for v in value)
    return value


def compare_exact(left, right, path="root"):
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and torch.equal(left, right), path
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right, strict=True, err_msg=path)
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), (path, left.keys() ^ right.keys())
        for key in left:
            compare_exact(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right)):
            compare_exact(a, b, f"{path}[{index}]")
    elif isinstance(left, float) and math.isnan(left):
        assert math.isnan(right), path
    else:
        assert left == right, (path, left, right)
