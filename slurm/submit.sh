#!/usr/bin/env bash
# Existing plan arrays and a direct single-experiment workflow share one batch script.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TARGET=${1:?Usage: bash slurm/submit.sh fresh|resume|smoke|PLAN [--test-only|--submit]}
MODE=${2:---test-only}
[[ $MODE == --submit || $MODE == --test-only ]] || exit 2
PYTHON_BIN=${RB_PYTHON:-$(command -v python)}
export RB_ROOT="$ROOT" RB_PYTHON="$PYTHON_BIN"
ARRAY_ARGS=()
case "$TARGET" in
  fresh|resume|smoke)
    unset RB_PLAN
    export RB_CONFIG=${CONFIG:-"$ROOT/configs/countdown.json"}
    export RB_OUT=${OUT_DIR:-"$ROOT/runs/countdown_B_AGRPO"}
    export RB_RESUME=0 RB_SMOKE=0
    [[ $TARGET != resume ]] || export RB_RESUME=1
    if [[ $TARGET == smoke ]]; then
      export RB_SMOKE=1
      export RB_OUT=${OUT_DIR:-"$ROOT/runs/countdown_B_AGRPO_smoke"}
    fi
    : "${MODEL_DIR:?Set MODEL_DIR}" "${DATA_DIR:?Set DATA_DIR}"
    export MODEL_DIR DATA_DIR
    CHECK=("$ROOT/train.py" --config "$RB_CONFIG" --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR"
           --out "$RB_OUT" --check-only)
    [[ $TARGET != resume ]] || CHECK+=(--resume)
    if [[ $TARGET == smoke ]]; then
      CHECK+=(--set max_steps=2 --set eval_steps=1 --set num_eval_tasks=2
              --set wandb_name=B_AGRPO_6000_smoke --set wandb_mode=disabled --set session_walltime_seconds=3600 --set shutdown_margin_seconds=600)
    fi
    if [[ $TARGET == resume && -n ${DEPENDENCY:-} ]]; then
      # A queued predecessor may not have created latest.pt yet. Check immutable
      # inputs now; train.py verifies the actual checkpoint after the dependency.
      "$PYTHON_BIN" "$ROOT/tools/check_hardware.py" --config "$RB_CONFIG" \
        --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --out "$RB_OUT" --check-only
    else
      "$PYTHON_BIN" "${CHECK[@]}"
    fi
    LOG_DIR="$RB_OUT/logs"
    WALLTIME=${TIME_LIMIT:-08:00:00}
    [[ $TARGET != smoke ]] || WALLTIME=${TIME_LIMIT:-01:00:00}
    ;;
  *)
    PLAN=$("$PYTHON_BIN" -c 'import pathlib,sys;print(pathlib.Path(sys.argv[1]).resolve())' "$TARGET")
    N=$("$PYTHON_BIN" -c 'import json,sys;r=[json.loads(x) for x in open(sys.argv[1]) if x.strip()];assert r;print(len(r))' "$PLAN")
    FIRST=0; LAST=$((N-1))
    if [[ -n ${INDEX:-} ]]; then
      [[ $INDEX =~ ^[0-9]+$ ]] && (( INDEX < N )) || { echo 'INDEX is outside the plan' >&2; exit 2; }
      FIRST=$INDEX; LAST=$INDEX
    fi
    for ((i=FIRST;i<=LAST;i++)); do
      CHECK=(run-plan --plan "$PLAN" --index "$i" --check-only)
      [[ ${RB_RESUME:-0} != 1 ]] || CHECK+=(--resume)
      "$PYTHON_BIN" "$ROOT/tools/manage.py" "${CHECK[@]}"
    done
    export RB_PLAN="$PLAN"
    ARRAY_ARGS=(--array="$FIRST-$LAST%1")
    LOG_DIR="$ROOT/logs"
    WALLTIME=${TIME_LIMIT:-08:00:00}
    ;;
esac
mkdir -p "$LOG_DIR"
CMD=(sbatch --account="${ACCOUNT:-cse595f26_class}" --partition="${PARTITION:-gpu-rtx6000}"
     "${ARRAY_ARGS[@]}" --time="$WALLTIME"
     --output="$LOG_DIR/slurm_%j.out" --error="$LOG_DIR/slurm_%j.err" --export=ALL)
[[ -z ${DEPENDENCY:-} ]] || CMD+=(--dependency="$DEPENDENCY")
[[ $MODE != --test-only ]] || CMD+=(--test-only)
CMD+=("$ROOT/slurm/train.sbatch")
printf '%q ' "${CMD[@]}"; printf '\n'
if command -v sbatch >/dev/null; then
  "${CMD[@]}"
else
  echo 'No sbatch here: NOTHING SUBMITTED'
  [[ $MODE == --test-only ]]
fi
