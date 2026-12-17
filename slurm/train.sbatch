#!/usr/bin/env bash
#SBATCH --job-name=rb_B_AGRPO
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@600
set -euo pipefail
cd "${RB_ROOT:?}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export RB_JOB_START_TIME=${RB_JOB_START_TIME:-$(date +%s)}
if [[ -n ${RB_PLAN:-} ]]; then
  args=(tools/manage.py run-plan --plan "$RB_PLAN" --index "${SLURM_ARRAY_TASK_ID:-0}")
else
  args=(train.py --config "${RB_CONFIG:?}" --model-dir "${MODEL_DIR:?}" --data-dir "${DATA_DIR:?}"
        --out "${RB_OUT:?}")
  if [[ ${RB_SMOKE:-0} == 1 ]]; then
    args+=(--set max_steps=2 --set eval_steps=1 --set num_eval_tasks=2
           --set wandb_name=B_AGRPO_6000_smoke --set wandb_mode=disabled --set session_walltime_seconds=3600 --set shutdown_margin_seconds=600)
  fi
fi
[[ ${RB_RESUME:-0} != 1 ]] || args+=(--resume)
"${RB_PYTHON:-python}" "${args[@]}" &
child=$!
trap 'kill -USR1 "$child" 2>/dev/null || true' USR1
trap 'kill -TERM "$child" 2>/dev/null || true' TERM
set +e
while true; do
  wait "$child"; rc=$?
  kill -0 "$child" 2>/dev/null || break
done
exit "$rc"
