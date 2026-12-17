# Reducing Policy Gradient Variance in Masked Diffusion Language Models via Rao–Blackwellization

Implementation of Rao–Blackwellized policy gradient estimation for masked diffusion language models, based on LLaDA-8B-Instruct.

## Overview

At each denoising step, token proposals are sampled for masked positions, and a subset of positions is selected according to a Plackett–Luce distribution. Our estimator marginalizes over discarded token proposals while preserving the rollout policy. Under exact marginalization and locally fixed token supports, it preserves the expected policy gradient and weakly reduces its variance. We use full-trajectory REINFORCE with a leave-one-out baseline (RLOO).

| Method | Description |
|---|---|
| A | Marginalizes the selection order while retaining all token proposals in the scored event. |
| B (ours) | Further marginalizes discarded token proposals under the same sampling policy as A. |
| C (control) | Uses state-only position selection rates. |

Methods A and B share the same rollout policy. Method B evaluates the marginal probability using numerical quadrature. See [Algorithm](docs/ALGORITHM.md) for the derivation.

## Code Structure

- `train.py`, `evaluate.py` — training and checkpoint evaluation
- `rb_diffusion_rl/config.py` — hyperparameters
- `rb_diffusion_rl/rollout.py` — batched denoising trajectories
- `rb_diffusion_rl/policy/` — sampling, gradient estimators, and numerical quadrature
- `rb_diffusion_rl/training/` — training loop, batched gradient replay, and optimization
- `rb_diffusion_rl/models/` — LLaDA and LoRA
- `rb_diffusion_rl/data/` — data preparation and prompt formatting
- `rb_diffusion_rl/rewards/` — reward functions and RLOO advantages
- `rb_diffusion_rl/diagnostics/` — gradient variance and efficiency analysis
- `configs/` — Countdown and GSM8K configurations

## Installation

Use Python 3.10+ and install a CUDA-enabled PyTorch build appropriate for your GPU. Then install the project:

```bash
pip install -r requirements.txt
pip install -e .
```

For W&B logging and diagnostic plots:

```bash
pip install -r requirements-tracking.txt -r requirements-diagnostics.txt
```

## Data and Model

```bash
export MODEL_DIR=/path/to/LLaDA-8B-Instruct
export DATA_DIR=/path/to/countdown
```

To download the model and prepare Countdown data in new directories:

```bash
python tools/manage.py download-model --model-dir "$MODEL_DIR"
python tools/manage.py prepare-data --dataset countdown --out "$DATA_DIR"
```

For GSM8K, use `--dataset gsm8k` and `configs/gsm8k.json`. Use trusted model code and checkpoints.

## Training


```bash
python train.py --config configs/countdown.json \
    --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" \
    --out runs/countdown_A --set arm=A --set wandb_mode=disabled \
    --set lora_r=8 --set lora_alpha=16 \
    --set num_generations=8 --set num_generations_after=8 \
    --set max_steps=4500

python train.py --config configs/countdown.json \
    --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" \
    --out runs/countdown_B --set arm=B --set wandb_mode=disabled \
    --set lora_r=8 --set lora_alpha=16 \
    --set num_generations=8 --set num_generations_after=8 \
    --set max_steps=4500
```

The main hyperparameters are defined in `rb_diffusion_rl/config.py` and `configs/`. This repository contains a refactored implementation; exact historical reproduction requires the original experiment code and input snapshots. For online W&B logging, set `wandb_mode=online` and specify your own `wandb_entity` and `wandb_name`.

To resume training, use the same GPU count and run directory:

```bash
python train.py --config runs/countdown_B/resolved_config.json \
    --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" \
    --out runs/countdown_B --resume
```

To extend a run, increase `max_steps` when resuming.

## Evaluation

```bash
python evaluate.py --config runs/countdown_B/resolved_config.json \
    --checkpoint runs/countdown_B/checkpoints/latest.pt \
    --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" \
    --split validation --sampler candidate --tasks 128 --draws 1 \
    --diagnostic-seed 20261102 --out results/countdown_B
```

## Variance Analysis

Compare the full-trajectory gradient estimators at a fixed checkpoint:

```bash
python -m rb_diffusion_rl.diagnostics.probe_variance \
    --config runs/countdown_B/resolved_config.json \
    --checkpoint runs/countdown_B/checkpoints/latest.pt \
    --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" \
    --sampler candidate --tasks 2 --groups 8 --directions 8 \
    --out results/variance
```

See [Diagnostics](docs/DIAGNOSTICS.md) for local variance and gradient efficiency experiments. The refactored version has CPU validation; full LLaDA-8B GPU and NCCL validation remains pending.

## Acknowledgements

Our implementation builds on [LLaDA](https://github.com/ML-GSAI/LLaDA) and uses an adapted Countdown reward and prompt template from [AGRPO](https://github.com/probablyabot/agrpo).
