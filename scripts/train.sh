#!/usr/bin/env bash
# Go2 torque task launcher.
#
#   scripts/train.sh smoke
#   scripts/train.sh train torque200
#   scripts/train.sh eval torque200 <checkpoint.pt>
#   scripts/train.sh identify torque200 <checkpoint.pt>
#
# The torque200 runner uses 200 Hz actions; ITERS controls the PPO iteration budget.
#
# Settings can be overridden from the environment:
#   NUM_ENVS (4096) SEED (1) ITERS (1000) BC_ITERS (agent config) ACTION_SCALE (10.0) PYTHON (python)
#   ISAACLAB_ROOT (/path/to/IsaacLab-2.3.2) - when set, use its isaaclab.sh Python launcher
#   CUDA_VISIBLE_DEVICES (0)
#   EVAL_ENVS (4) EVAL_SECONDS (6.0) PD_ENVS (8) PD_SECONDS (6.0) PD_EXCITE (0.15)
#   PD_PROBE (auto) STOCK_KP (25) STOCK_KD (0.5)
set -euo pipefail

SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPTS/.." && pwd)
RSL_RL_SCRIPTS="$SCRIPTS/rsl_rl"
TOOLS_SCRIPTS="$SCRIPTS/tools"
PACKAGE_ROOT="$REPO_ROOT/source/go2_torque_ctrl"
OUTPUT_ROOT="$REPO_ROOT/outputs"
PYTHON=${PYTHON:-python}
if [[ -n "${ISAACLAB_ROOT:-}" ]]; then
  ISAACLAB_PYTHON="$ISAACLAB_ROOT/isaaclab.sh"
  PYTHON_LAUNCHER=("$ISAACLAB_PYTHON" -p)
else
  PYTHON_LAUNCHER=("$PYTHON")
fi

NUM_ENVS=${NUM_ENVS:-4096}
SEED=${SEED:-1}
ITERS=${ITERS:-1000}
BC_ITERS=${BC_ITERS:-}
ACTION_SCALE=${ACTION_SCALE:-10.0}
WANDB_PROJECT=${WANDB_PROJECT:-go2_torque_ctrl}
LOGGER=${LOGGER:-tensorboard}
INIT_ACTOR=${INIT_ACTOR:-}
EVAL_ENVS=${EVAL_ENVS:-4}
EVAL_SECONDS=${EVAL_SECONDS:-6.0}
PD_ENVS=${PD_ENVS:-8}
PD_SECONDS=${PD_SECONDS:-6.0}
PD_EXCITE=${PD_EXCITE:-0.15}
PD_PROBE=${PD_PROBE:-auto}
STOCK_KP=${STOCK_KP:-25}
STOCK_KD=${STOCK_KD:-0.5}

export PYTHONPATH="$PACKAGE_ROOT:$REPO_ROOT:$RSL_RL_SCRIPTS:$SCRIPTS:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export ISAACLAB_ROOT

CMD=${1:-smoke}
shift || true

task_of() {
  case "$1" in
    pos) echo "Isaac-Go2-V56-StandPos-v0" ;;
    torque) echo "Isaac-Go2-V56-StandTorque-v0" ;;
    pos200) echo "Isaac-Go2-V56-StandPos200-v0" ;;
    torque200) echo "Isaac-Go2-V56-StandTorque200-v0" ;;
    *) echo "unknown variant '$1' (pos|torque|pos200|torque200)" >&2; return 1 ;;
  esac
}

VARIANTS=(pos torque pos200 torque200)

mkdir -p "$OUTPUT_ROOT"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)

case "$CMD" in
  smoke)
    # Quick startup and action-path check.
    exec "${PYTHON_LAUNCHER[@]}" -u "$TOOLS_SCRIPTS/smoke_test.py" --headless "$@"
    ;;

  train)
    VARIANT=${1:-torque}
    shift || true
    TASK=$(task_of "$VARIANT")
    LOG="$OUTPUT_ROOT/V56_${VARIANT}_${STAMP}.log"
    LOGGER_ARGS=(--logger "$LOGGER")
    if [[ "$LOGGER" == "wandb" || "$LOGGER" == "neptune" ]]; then
      LOGGER_ARGS+=(--log_project_name "$WANDB_PROJECT")
    fi
    INIT_ARGS=()
    [[ -n "$INIT_ACTOR" ]] && INIT_ARGS+=(--init_actor "$INIT_ACTOR")

    echo "V56 train [$VARIANT] -> $TASK"
    echo "  baseline : IsaacLab UnitreeGo2FlatEnvCfg (plane, 48-D obs, stock PPO runner)"
    echo "  envs=$NUM_ENVS seed=$SEED iters=$ITERS action_scale=$ACTION_SCALE"
    echo "  log      : $LOG"

    cd "$REPO_ROOT"
    exec "${PYTHON_LAUNCHER[@]}" -u "$RSL_RL_SCRIPTS/train.py" \
      --task "$TASK" \
      --agent rsl_rl_cfg_entry_point \
      --num_envs "$NUM_ENVS" --max_iterations "$ITERS" --seed "$SEED" \
      --action_scale "$ACTION_SCALE" "${INIT_ARGS[@]}" \
      --run_name "V56_${VARIANT}_seed${SEED}_${STAMP}" \
      "${LOGGER_ARGS[@]}" \
      --headless "$@" 2>&1 | tee "$LOG"
    ;;

  eval)
    VARIANT=${1:?usage: run_trial.sh eval <pos|torque|pos200|torque200> <checkpoint.pt>}
    shift
    CHECKPOINT=${1:?usage: run_trial.sh eval <variant> <checkpoint.pt>}
    shift || true
    TASK=$(task_of "$VARIANT")
    cd "$REPO_ROOT"
    exec "${PYTHON_LAUNCHER[@]}" -u "$RSL_RL_SCRIPTS/play.py" \
      --task "$TASK" \
      --checkpoint "$CHECKPOINT" \
      --label "$VARIANT" \
      --num_envs "$EVAL_ENVS" \
      --duration "$EVAL_SECONDS" \
      --pd_probe "$PD_PROBE" \
      --stock_kp "$STOCK_KP" \
      --stock_kd "$STOCK_KD" \
      --output_dir "$OUTPUT_ROOT/force_eval/$VARIANT" \
      --headless "$@"
    ;;

  bc)
    # The training signal is the stock PD torque of reference.py, not the reward table; both arms
    # of a pair get the same network, optimiser, seed, sample budget and update count.
    VARIANT=${1:-torque200}
    shift || true
    TASK=$(task_of "$VARIANT")
    LOG="$OUTPUT_ROOT/V56_bc_${VARIANT}_${STAMP}.log"
    BC_OUT="$OUTPUT_ROOT/bc/$VARIANT"
    ARGS=()
    [[ -n "$BC_ITERS" ]] && ARGS+=(--iterations "$BC_ITERS")

    echo "V56 bc [$VARIANT] -> $TASK"
    echo "  envs=$NUM_ENVS seed=$SEED iterations=${BC_ITERS:-agent config} (identical for both arms)"
    echo "  log  : $LOG"
    echo "  model: $BC_OUT/final.pt"

    cd "$REPO_ROOT"
    # Keep behavior-cloning artifacts under this project's output tree.
    exec "${PYTHON_LAUNCHER[@]}" -u "$RSL_RL_SCRIPTS/bc_train.py" \
      --task "$TASK" \
      --num_envs "$NUM_ENVS" --seed "$SEED" "${ARGS[@]}" \
      --output_dir "$BC_OUT" \
      --headless "$@" 2>&1 | tee "$LOG"
    ;;

  identify)
    # Fit tau = Kp (q* - q) - Kd qdot to the torque policy, then close the loop with the fitted
    # PD and with the stock PD (Kp 25 / Kd 0.5) to see whether the forces survive the swap.
    # The opt-in variant only matters for the 200 Hz arm, whose commanded torque is held for 5 ms.
    VARIANT=torque
    case "${1:-}" in
      torque|torque200) VARIANT=$1; shift ;;
    esac
    CHECKPOINT=${1:?usage: run_trial.sh identify [torque|torque200] <checkpoint.pt> [extra flags]}
    shift || true
    TASK=$(task_of "$VARIANT")
    cd "$REPO_ROOT"
    exec "${PYTHON_LAUNCHER[@]}" -u "$RSL_RL_SCRIPTS/identify_pd.py" \
      --task "$TASK" \
      --checkpoint "$CHECKPOINT" \
      --num_envs "$PD_ENVS" \
      --duration "$PD_SECONDS" \
      --excite "$PD_EXCITE" \
      --output_dir "$OUTPUT_ROOT/pd_eval" \
      --headless "$@"
    ;;

  compare)
    # Pure post-processing: no sim app, runs on any machine with numpy.
    shift || true
    ARGS=()
    for variant in "${VARIANTS[@]}"; do
      dir="$OUTPUT_ROOT/force_eval/$variant"
      [[ -f "$dir/summary.json" ]] && ARGS+=("--run" "$variant=$dir")
    done
    if [[ ${#ARGS[@]} -eq 0 ]]; then
      echo "No summary.json found under $OUTPUT_ROOT/force_eval - run 'eval' first." >&2
      exit 1
    fi
    exec "${PYTHON_LAUNCHER[@]}" -u "$TOOLS_SCRIPTS/compare_force.py" "${ARGS[@]}" --out "$OUTPUT_ROOT/force_eval/compare" "$@"
    ;;

  *)
    echo "usage: $0 {smoke|train|bc|eval|compare|identify} ..." >&2
    exit 2
    ;;
esac
