from __future__ import annotations
from dataclasses import dataclass, asdict, fields
import json
import math


@dataclass
class Config:
    dataset: str = "countdown"
    arm: str = "A"
    reward_function: str = "outcome"
    seed: int = 20261102
    # Global RLOO group size before and after the completed-update boundary.
    num_generations: int = 16
    num_generations_after: int = 8
    num_generations_switch_step: int = 5000
    # Independent per-device limits for generation and replay.
    generation_batch_size: int = 4
    gradient_batch_size: int = 4
    prompts_per_update: int = 1
    max_completion_length: int = 128
    block_length: int = 16
    num_transfer_tokens: int = 2
    max_prompt_length: int = 512
    top_k: int = 64
    temperature: float = 0.9
    selection_temperature: float = 0.7
    lora_r: int = 128
    lora_alpha: float = 256.0
    lora_target_modules: tuple = ("q_proj", "k_proj", "v_proj", "attn_out")
    gradient_checkpointing: bool = False
    learning_rate: float = 3e-6
    adam_betas: tuple = (0.9, 0.99)
    mode: str = "steps"
    max_steps: int = 2
    time_budget_seconds: float = 600.0
    eval_steps: int = 10
    num_eval_tasks: int = 32
    num_eval_generations: int = 2
    eval_bootstrap: int = 1000
    shaping_weight: float = 0.05
    quadrature_nodes: int = 64
    max_quadrature_nodes: int = 512
    quadrature_logp_tolerance: float = 2e-5
    quadrature_score_abs_tolerance: float = 2e-5
    quadrature_score_rel_tolerance: float = 2e-4
    replay_logq_tolerance: float = 1e-5
    prompt_template: str = "original_r4"
    skip_all_zero_backward: bool = True
    wandb_mode: str = "disabled"
    wandb_project: str = "Variance_Reduction_via_RB"
    wandb_entity: str | None = None
    wandb_name: str | None = None
    wandb_tags: tuple = ()
    session_walltime_seconds: float = 0.0
    shutdown_margin_seconds: float = 600.0
    eval_seed: int | None = None
    eval_samplers: tuple = ("candidate",)
    save_steps: int = 1

    def validate(self):
        from rb_diffusion_rl.data.prompts import PROMPT_TEMPLATES
        from rb_diffusion_rl.rewards.scoring import REWARD_FUNCTIONS

        # Use the declared defaults to avoid a second list of every scalar field.
        # All integer sizes must be positive. Seeds and step budgets have separate rules.
        for field in fields(self):
            key = field.name
            value = getattr(self, key)
            if type(field.default) is int:
                if key in ("seed", "max_steps", "num_generations_switch_step"):
                    continue
                if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                    raise ValueError(key + " must be a positive integer")
            elif type(field.default) is float:
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError(key + " must be finite and nonnegative")
                if key in ("session_walltime_seconds", "shutdown_margin_seconds") and isinstance(value, bool):
                    raise ValueError(key + " must be finite and nonnegative")
            elif type(field.default) is bool and type(value) is not bool:
                raise ValueError(f"{key} must be true or false")
        for key, choices in {
            "dataset": ("countdown", "gsm8k"),
            "arm": ("A", "B", "C"),
            "mode": ("steps", "time"),
            "prompt_template": PROMPT_TEMPLATES,
            "reward_function": REWARD_FUNCTIONS,
            "wandb_mode": ("disabled", "offline", "online"),
        }.items():
            if getattr(self, key) not in choices:
                raise ValueError(f"{key} must be one of {choices}")
        if len(self.adam_betas) != 2 or any(not 0 <= beta < 1 for beta in self.adam_betas):
            raise ValueError("Adam betas must be two values in [0, 1)")
        if not 0 <= self.shaping_weight <= 0.05:
            raise ValueError("Shaping capped at .05")
        if type(self.num_generations_switch_step) is not int or self.num_generations_switch_step < 0:
            raise ValueError("num_generations_switch_step must be a nonnegative integer")
        if min(self.num_generations, self.num_generations_after) < 2:
            raise ValueError("RLOO needs independent group size >=2")
        if not 1 <= self.num_transfer_tokens <= 4:
            raise ValueError("Exact unordered subset sum is limited to num_transfer_tokens<=4")
        if self.max_completion_length % self.block_length or self.block_length % self.num_transfer_tokens:
            raise ValueError("length/block/num_transfer_tokens divisibility required")
        if self.temperature <= 0 or self.selection_temperature <= 0 or self.top_k < 2:
            raise ValueError("Bad sampler config")
        if self.max_quadrature_nodes < 2 * self.quadrature_nodes:
            raise ValueError("Need node-doubling audit")
        if self.mode == "steps" and self.max_steps < 1:
            raise ValueError("Need >=1 update")
        if self.mode == "time" and self.time_budget_seconds <= 0:
            raise ValueError("Bad time budget")
        if self.dataset != "countdown" and self.reward_function == "agrpo_style_safe":
            raise ValueError("AGRPO-style Countdown reward cannot be applied to GSM8K")
        if (
            self.session_walltime_seconds
            and self.shutdown_margin_seconds >= self.session_walltime_seconds
        ):
            raise ValueError("Shutdown margin must be smaller than session walltime")
        if self.eval_seed is not None and (
            not isinstance(self.eval_seed, int) or isinstance(self.eval_seed, bool)
        ):
            raise ValueError("eval_seed must be an integer or null")
        if (
            not self.eval_samplers
            or len(set(self.eval_samplers)) != len(self.eval_samplers)
            or any(s not in ("candidate", "state_only") for s in self.eval_samplers)
        ):
            raise ValueError("Invalid eval_samplers")
        return self

    def num_generations_at(self, global_step):
        """global_step counts completed optimizer updates."""
        return self.num_generations if global_step < self.num_generations_switch_step else self.num_generations_after

    @property
    def sampler(self):
        return "state_only" if self.arm == "C" else "candidate"

    @property
    def estimator(self):
        return "order_only" if self.arm == "A" else "retained"

    def dict(self):
        values = asdict(self)
        # Historical Diagnostics use the complete dict as a cache key.
        if self.save_steps == 1:
            del values["save_steps"]
        return values

    def scientific_dict(self):
        """Resume identity: science and validation protocol, excluding execution budgets."""
        operational = {
            "generation_batch_size",
            "gradient_batch_size",
            "gradient_checkpointing",
            "max_steps",
            "save_steps",
            "time_budget_seconds",
            "session_walltime_seconds",
            "shutdown_margin_seconds",
        }
        return {
            k: v
            for k, v in self.dict().items()
            if not k.startswith("wandb_") and k not in operational
        }

    @classmethod
    def load(cls, path, overrides=()):
        with open(path) as path:
            values = json.load(path)
        allowed = {f.name for f in fields(cls)}
        for item in overrides:
            key, sep, raw = item.partition("=")
            if not sep or key not in allowed:
                raise ValueError("Override must be known_key=value: " + item)
            try:
                value = json.loads(raw)
            except json.JSONDecodeError:
                value = raw
            values[key] = value
        unknown = set(values) - allowed
        if unknown:
            raise ValueError("Unknown configuration fields: " + ", ".join(sorted(unknown)))
        # Lists and tuples have the same canonical JSON; normalize optimizer/modules.
        for key in ("lora_target_modules", "adam_betas", "wandb_tags", "eval_samplers"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values).validate()
