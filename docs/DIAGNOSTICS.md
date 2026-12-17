# Evaluation and diagnostics

Use a **single process** with frozen weights, including after four-GPU training. For v3 checkpoints, follow the [one-time model check](../README.md#one-time-model-check) with the original base digest on a separate snapshot before loading. Use the original run’s saved configuration, matching base model, data and a fixed checkpoint. Keep the original configuration for diagnostic resume because several diagnostic caches include the full configuration. No training optimizer runs here. Use a separate directory for each checkpoint and protocol. For commands that accept `--resume`, use it only to continue the same diagnostic. While training continues, choose an independent milestone or first copy `latest.pt` to a fixed path.

Run from the repository root after setting `MODEL_DIR`, `DATA_DIR`, `OUT_DIR` and `RUN_ROOT` as in [the run guide](GREAT_LAKES.md). These examples use the milestone at update 100.

```bash
export RUN_DIR="$OUT_DIR"
export CHECKPOINT="$RUN_DIR/checkpoints/update_0100.pt"
export DIAG_ROOT="$RUN_ROOT/diagnostics_$(basename "$RUN_DIR")/update_0100"
```

| Program | Number of answers per question | Sampler |
|---|---|---|
| Training | `num_generations_at(global_step)`, 16 then 8 | A/B candidate, C state-only |
| Training validation | `num_eval_generations`, 1 for Countdown | `eval_samplers`, candidate for Countdown |
| `evaluate.py` | Explicit `--draws`, at least 1 | `--sampler own` uses `eval_samplers` |
| `screen_configs.py` | Explicit `--draws`, at least 2 for stochastic sampling | `--sampler own` uses `eval_samplers` |
| Probe, full capture and efficiency | Fixed training config field `num_generations` per group | Probe `own` and capture use the training sampler. Efficiency requires candidate. |

The training switch applies only to optimizer updates. For the supplied configuration, a frozen probe still uses 16 answers per group after update 5,000. `--groups` controls the number of independent groups. Keep the checkpoint's resolved scientific config intact. Replacing `num_generations` via `--set` changes the checkpoint identity. Use `--draws 8` for an eight-answer standalone evaluation or screen.

**Plan storage before launching.** At rank 128, one full FP32 LoRA gradient vector occupies 512 MiB. The probe below saves two per group, about 16 GiB over two tasks and eight groups each, plus metadata. It also loads and stacks the vectors for one task in host RAM. The local LoRA example needs 64 GiB of temporary disk per state processed at 32 score draws. Start with logit space if space is tight. The efficiency pilot estimates additional vector storage.

## 1. Prompt-level accuracy

```bash
python evaluate.py --config "$RUN_DIR/resolved_config.json" \
  --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" \
  --split validation --tasks 128 --draws 1 --sampler candidate \
  --diagnostic-seed 20261102 --out "$DIAG_ROOT/evaluation"
```

The statistical unit is a question. With multiple draws, accuracy averages the fraction correct for each question over questions. Descriptive intervals resample question clusters. A degenerate empirical bootstrap is flagged. A single answer per question gives no leave-one-out advantage.

An imported R5 config retains its original sampler list. The explicit candidate
choice above matches the formal Countdown validation protocol.
Test-set evaluation requires a frozen selection lock. See [GREAT_LAKES.md](GREAT_LAKES.md).

## 2. Full-trajectory gradient variance

```bash
python -m rb_diffusion_rl.diagnostics.probe_variance --config "$RUN_DIR/resolved_config.json" \
  --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" \
  --split train --tasks 2 --groups 8 --directions 8 --bootstrap 2000 \
  --sampler own --out "$DIAG_ROOT/probe"
```

Each complete group supplies paired A/B gradients using the same checkpoint,
states, sampled actions, terminal rewards and RLOO advantages. The probe saves
full CPU gradient vectors only because these statistics require them. Variance
and directional uncertainty use independent groups as replicates. For Method C, `own` uses its state-only policy. Choose candidate explicitly for the A/B policy.

Use the identical command with `--resume` to reuse completed group records. To audit the first task without loading the model or optimizer, pass a single Gram file. The audit uses whole groups, including zero-gradient groups. It cannot verify how the trajectories were generated.

```bash
python tools/audit_probe.py "$DIAG_ROOT"/probe/task_000_*/grams.npz \
  --expected-groups 8 --out "$DIAG_ROOT/audit_first_task.json"
```

## 3. Capture denoising states

```bash
python -m rb_diffusion_rl.diagnostics.diagnose capture --config "$RUN_DIR/resolved_config.json" \
  --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" \
  --tasks 2 --groups-per-task 1 --seed 20261128 --out "$DIAG_ROOT/capture"
```

The default capture covers predeclared early/middle/final stages and blocks.
For a cheaper initial-state study, use a separate directory and `--initial-only`.
That option performs an initial full-length forward per chosen prompt and does
not generate a complete terminal trajectory. Do not interpret its results as
coverage of later denoising states.

Capture generates new trajectories at the chosen frozen weights. Reconstruction
from historical training logs is not included in this version.

## 4. Repetition and variance attribution at a fixed state

```bash
python -m rb_diffusion_rl.diagnostics.diagnose local --cache "$DIAG_ROOT/capture/states.pt" \
  --space logit --action-draws 4096 --score-draws 32 --bootstrap 1000 \
  --seed 20261128 --out "$DIAG_ROOT/local_logit"

python -m rb_diffusion_rl.diagnostics.diagnose local --config "$RUN_DIR/resolved_config.json" \
  --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" \
  --cache "$DIAG_ROOT/capture/states.pt" --space lora --state-indices 0 \
  --action-draws 4096 --score-draws 32 --bootstrap 1000 \
  --seed 20261128 --out "$DIAG_ROOT/local_lora"
```

Repetition counts identical sets of selected position/token pairs, ignoring selection order and discarded proposals. Overlapping pairs are dependent. Each cached state has its own conditional action histogram.

The score attribution retains covariance cross terms between components.
Logit-space scores and full LoRA vector–Jacobian products describe effects on different variables. Estimating terminal reward-gradient variance additionally requires the continuation and reward of each action.

## 5. Gradient MSE and measured estimator efficiency

```bash
python -m rb_diffusion_rl.diagnostics.diagnose efficiency --config "$RUN_DIR/resolved_config.json" \
  --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" \
  --tasks 2 --groups 8 --pilot-groups 2 --reference-groups 4 --replicates 4 \
  --bootstrap 1000 --seed 20261128 --pilot-only --out "$DIAG_ROOT/efficiency"

# Continue the same frozen pilot plan after checking its measured cost
python -m rb_diffusion_rl.diagnostics.diagnose efficiency --config "$RUN_DIR/resolved_config.json" \
  --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" \
  --tasks 2 --groups 8 --pilot-groups 2 --reference-groups 4 --replicates 4 \
  --bootstrap 1000 --seed 20261128 --resume --out "$DIAG_ROOT/efficiency"
```

Pilot, reference halves and production replicates use separate streams. Fixed
sample counts are planned from the disjoint pilot. The separate measured-cost
prefix replay uses cost-dependent counts and reports its possible stopping bias. Full RLOO groups are the unit of sampling. The signed cross-reference MSE estimator can produce negative finite-sample estimates. These values are kept.
Reported diagnostic times measure post-load work and exclude model loading.
CPU timings are not evidence of relative LLaDA GPU training efficiency.

## 6. Tables and plots

```bash
python -m rb_diffusion_rl.diagnostics.diagnose report --local-dir "$DIAG_ROOT/local_lora" \
  --efficiency-dir "$DIAG_ROOT/efficiency" --out "$DIAG_ROOT/report"

python tools/analyze.py --runs-root "$RUN_ROOT" \
  --out "$RUN_ROOT/training_analysis" --bootstrap 2000
```

Add `--plots` to `python -m rb_diffusion_rl.diagnostics.diagnose report` after installing `requirements-diagnostics.txt`.
The report labels whether its inputs share a frozen checkpoint. Inspect
`shared_checkpoint_status` before interpreting a combined comparison.
Training analysis pairs seed and question identities, rejects duplicate
conditions and keeps differing scientific protocols separate. It does not emit
an across-seed interval for a single seed. Point `--runs-root` at new-format completed experiments only. Exclude duplicate conditions such as two copies of the same smoke test. For GPU runs, `allocated_gpu_hours` in the analysis uses the completed run’s `world_size × training_seconds / 3600`. The legacy single-GPU column assumes one GPU. Four GPUs allocated for one hour consume four GPU-hours. These estimates exclude queue and setup time.

## 7. Configuration screening

```bash
python tools/screen_configs.py --config "$RUN_DIR/resolved_config.json" \
  --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" \
  --split train --tasks 16 --draws 8 --settings reasoning256_b32_t07 \
  --sampler candidate --greedy-control --out "$DIAG_ROOT/screen"
```

Screening is train-only. Available predeclared settings are listed by `--help`.
To screen the formal Countdown template, use a `reasoning*` setting such as `reasoning256_b32_t07`. The default screen setting uses `original_r4`, whose one-message format is distinct from the formal experiment. The optional greedy control generates a single deterministic evaluation answer. Screening reuses the same generated answers across reward functions.

`evaluate.py`, probe, capture, local, efficiency and screening accept `--check-only` for argument and input checks without loading the model. Diagnostic config/model/data/checkpoint
identities and numeric accuracy checks remain active on real execution.

For an R5 checkpoint, first run `tools/import_checkpoint.py` with its original
resolved config, base model and data, as shown in the README. Use the resulting
`inference.pt` and `resolved_config.json` with these same diagnostic commands.
Import validates the actual model and has no `--check-only` shortcut. It never
converts optimizer state or enables cross-version training resume.

## 8. Reading Top-K cutoff gaps

Each row of `logs/updates.jsonl` contains `topk_eligible_positions`, `topk_nonzero_gap_fraction` and `topk_zero_gap_fraction`. The numerator counts raw Kth-minus-(K+1)th logit differences strictly above zero or exactly zero. The denominator pools all finite nonnegative gaps over the whole update, including answers skipped during backward. No epsilon is applied. The fractions sum to one within rounding when the count is positive. With no eligible positions the log records null fractions and W&B receives `None` for both. The two columns and counts are also available in `training_curves.csv` from `tools/analyze.py`.

For the standard 32-position block, the active counts are 32, 30, …, 2. Their sum is 272. With eight blocks, one answer contributes up to 2,176 gaps. The largest possible denominators are 34,816 for G=16 and 17,408 for G=8. Use the logged count if any cutoffs are unavailable. A tie indicates an observed boundary. These measurements alone cannot establish that the support is locally fixed everywhere. The existing `topk_cutoff_gap_min` in sampler diagnostics is a separate minimum.
