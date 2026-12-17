#!/usr/bin/env bash
# 路线 3（DAPG）统一训练、冒烟与整合消融脚本（D 维护）。
#
# 用法：
#   bash scripts/train_dapg.sh mock            # 10 秒：mock 环境联调 + 接口验收校验
#   bash scripts/train_dapg.sh smoke           # 3-5 分钟：真实 Minecraft 短程冒烟（1 环境）
#   bash scripts/train_dapg.sh train           # M3/v9 主线：固定权重联合微调（staged=0）
#   bash scripts/train_dapg.sh train_safe      # 防遗忘保守微调（低 lr + 温和 bc_coef + 纯 survive_day）
#   bash scripts/train_dapg.sh staged          # 对照组：5 阶段课程解锁（staged=1）
#   bash scripts/train_dapg.sh ablation_no_bc  # 消融组：仅 BC 初始化 + 纯 PPO（关闭持续模仿损失）
#   bash scripts/train_dapg.sh eval_val <ckpt> # 独立验证种子自测（deterministic + action_repeat=1，不碰官方 10 种子）
#
# 可通过环境变量覆盖默认配置（便于 16GB 笔记本与多核服务器共用）：
#   NUM_ENVS=1 DEVICE=cpu INIT_CKPT=checkpoints/bc_v9_wood_tools_r3s1_h4e.pt \
#   RUN_DIR=runs/dapg_v9_h4e bash scripts/train_dapg.sh train_safe
set -euo pipefail

cd "$(dirname "$0")/.."
MODE="${1:-}"
if [[ -z "$MODE" ]]; then
  sed -n '2,16p' "$0"
  exit 1
fi

INIT_CKPT="${INIT_CKPT:-checkpoints/bc_v9_wood_tools_r3s1_h4e.pt}"
POV_SIZE="${POV_SIZE:-64}"
ACTION_REPEAT="${ACTION_REPEAT:-8}"
START_PROFILE="${START_PROFILE:-none}"
TEACHER_EAT_BELOW="${TEACHER_EAT_BELOW:-18}"
DEVICE="${DEVICE:-cpu}"
LR="${LR:-1e-4}"
SEED="${SEED:-0}"
TASKS="${TASKS:-wood,craft,tools,survive_day}"
TRAIN_SEEDS="${TRAIN_SEEDS:-1300-1999}"
if [[ -z "${TASK_WEIGHTS:-}" ]]; then
  TASK_WEIGHTS='{"wood":0.2,"craft":0.15,"tools":0.15,"survive_day":0.5}'
fi

setup_real_env() {
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
  export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
  export JAVA_HOME="${JAVA_HOME:-${CONDA_PREFIX:-}}"
  if [[ -n "$JAVA_HOME" ]]; then
    export PATH="$JAVA_HOME/bin:$PATH"
  fi
  mkdir -p "$HOME/mc_tmp"
  rm -rf "$HOME/mc_tmp"/tmp* 2>/dev/null || true
  export TMPDIR="$HOME/mc_tmp"

  echo "[env] 启动/复用 Xdummy (:1)"
  bash scripts/start_xserver.sh
  export DISPLAY=:1
  export MC_XVFB="$(pwd)/scripts/xvfb_wrapper.sh"
  echo "[env] JDK: $(java -version 2>&1 | head -n 1)"
}

case "$MODE" in
  mock)
    RUN_DIR="${RUN_DIR:-runs/d0p12_dapg_mock}"
    rm -rf "$RUN_DIR"
    echo "[mock] 运行 DAPG mock 联调 -> $RUN_DIR (init=$INIT_CKPT)"
    python scripts/mcrl.py ppo \
      --env mock --device "$DEVICE" \
      --run "$RUN_DIR" \
      --init "$INIT_CKPT" \
      --pov-size "$POV_SIZE" \
      --action-repeat "$ACTION_REPEAT" \
      --start-profile "$START_PROFILE" \
      --teacher-eat-below "$TEACHER_EAT_BELOW" \
      --tasks wood,craft \
      --train-seeds 1000-1003 \
      --num-envs 2 \
      --rollout-steps 16 \
      --minibatch 32 \
      --epochs 1 \
      --critic-warmup 0 \
      --total-steps 64 \
      --bc-coef 0.5 \
      --bc-decay 0.98 \
      --bc-min 0 \
      --seed "$SEED"

    echo "[mock] 自动校验接口验收条件..."
    RUN_DIR="$RUN_DIR" python - <<'PY'
import json, math, os
from mc_rl.models import load_checkpoint

run_dir = os.environ["RUN_DIR"]
with open(os.path.join(run_dir, "metrics.jsonl"), encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]
assert len(rows) >= 2, f"期望至少 2 次更新，实际 {len(rows)}"
assert abs(rows[0]["bc_coef"] - 0.49) < 1e-6, f"update 1 bc_coef 异常: {rows[0]['bc_coef']}"
assert abs(rows[1]["bc_coef"] - 0.4802) < 1e-6, f"update 2 bc_coef 异常: {rows[1]['bc_coef']}"
assert any(r.get("bc_valid_frac", 0.0) > 0 for r in rows), "没有任何更新的 bc_valid_frac > 0"
for r in rows:
    for k in ("bc_loss", "bc_acc", "bc_valid_frac"):
        assert k in r and math.isfinite(r[k]), f"缺失或非法指标 {k}: {r}"
    print(f"  update {r['update']}: bc_coef={r['bc_coef']:.4f}, bc_loss={r['bc_loss']:.4f}, "
          f"bc_acc={r['bc_acc']:.4f}, bc_valid_frac={r['bc_valid_frac']:.4f}")

model, _ = load_checkpoint(os.path.join(run_dir, "last.pt"), device="cpu")
print(f"MOCK_ACCEPTANCE_OK: {type(model).__name__}, pov_size={model.pov_size}, vec_dim={model.vec_dim}, actions={model.num_actions}")
PY
    ;;

  smoke)
    setup_real_env
    RUN_DIR="${RUN_DIR:-runs/dapg_v9_smoke}"
    NUM_ENVS="${NUM_ENVS:-1}"
    echo "[smoke] 真实 Minecraft 短程冒烟 -> $RUN_DIR (init=$INIT_CKPT, num_envs=$NUM_ENVS, device=$DEVICE)"
    python scripts/mcrl.py ppo \
      --run "$RUN_DIR" \
      --init "$INIT_CKPT" \
      --pov-size "$POV_SIZE" \
      --action-repeat "$ACTION_REPEAT" \
      --start-profile "$START_PROFILE" \
      --teacher-eat-below "$TEACHER_EAT_BELOW" \
      --tasks "$TASKS" \
      --train-seeds "$TRAIN_SEEDS" \
      --staged 0 \
      --task-weights "$TASK_WEIGHTS" \
      --num-envs "$NUM_ENVS" \
      --total-steps 1024 \
      --max-episodes 2 \
      --critic-warmup 1 \
      --bc-coef 0.5 \
      --bc-decay 0.96 \
      --bc-min 0.02 \
      --lr "$LR" \
      --seed "$SEED" \
      --device "$DEVICE"
    ;;

  train)
    setup_real_env
    RUN_DIR="${RUN_DIR:-runs/dapg_v9}"
    NUM_ENVS="${NUM_ENVS:-1}"
    TOTAL_STEPS="${TOTAL_STEPS:-100000}"
    MAX_EPISODES="${MAX_EPISODES:-100}"
    BC_COEF="${BC_COEF:-0.3}"
    BC_DECAY="${BC_DECAY:-0.98}"
    BC_MIN="${BC_MIN:-0.05}"
    CRITIC_WARMUP="${CRITIC_WARMUP:-5}"
    echo "[train] 路线 3 DAPG 正式训练 -> $RUN_DIR (init=$INIT_CKPT, train_seeds=$TRAIN_SEEDS, num_envs=$NUM_ENVS, device=$DEVICE)"
    python scripts/mcrl.py ppo \
      --run "$RUN_DIR" \
      --init "$INIT_CKPT" \
      --pov-size "$POV_SIZE" \
      --action-repeat "$ACTION_REPEAT" \
      --start-profile "$START_PROFILE" \
      --teacher-eat-below "$TEACHER_EAT_BELOW" \
      --tasks "$TASKS" \
      --train-seeds "$TRAIN_SEEDS" \
      --staged 0 \
      --task-weights "$TASK_WEIGHTS" \
      --num-envs "$NUM_ENVS" \
      --total-steps "$TOTAL_STEPS" \
      --max-episodes "$MAX_EPISODES" \
      --critic-warmup "$CRITIC_WARMUP" \
      --bc-coef "$BC_COEF" \
      --bc-decay "$BC_DECAY" \
      --bc-min "$BC_MIN" \
      --lr "$LR" \
      --seed "$SEED" \
      --device "$DEVICE"
    ;;

  train_safe)
    setup_real_env
    RUN_DIR="${RUN_DIR:-runs/dapg_v9_h4e_safe}"
    NUM_ENVS="${NUM_ENVS:-1}"
    TOTAL_STEPS="${TOTAL_STEPS:-40000}"
    MAX_EPISODES="${MAX_EPISODES:-15}"
    SAFE_LR="${SAFE_LR:-1e-5}"
    BC_COEF="${BC_COEF:-0.15}"
    BC_DECAY="${BC_DECAY:-0.98}"
    BC_MIN="${BC_MIN:-0.05}"
    CRITIC_WARMUP="${CRITIC_WARMUP:-8}"
    SAFE_TASKS="${SAFE_TASKS:-survive_day}"
    SAFE_WEIGHTS="${SAFE_WEIGHTS:-{\"survive_day\":1.0}}"
    echo "[train_safe] DAPG 防遗忘保守微调 -> $RUN_DIR (init=$INIT_CKPT, lr=$SAFE_LR, bc=$BC_COEF->$BC_MIN, warmup=$CRITIC_WARMUP, max_eps=$MAX_EPISODES)"
    python scripts/mcrl.py ppo \
      --run "$RUN_DIR" \
      --init "$INIT_CKPT" \
      --pov-size "$POV_SIZE" \
      --action-repeat "$ACTION_REPEAT" \
      --start-profile "$START_PROFILE" \
      --teacher-eat-below "$TEACHER_EAT_BELOW" \
      --tasks "$SAFE_TASKS" \
      --train-seeds "$TRAIN_SEEDS" \
      --staged 0 \
      --task-weights "$SAFE_WEIGHTS" \
      --num-envs "$NUM_ENVS" \
      --total-steps "$TOTAL_STEPS" \
      --max-episodes "$MAX_EPISODES" \
      --critic-warmup "$CRITIC_WARMUP" \
      --bc-coef "$BC_COEF" \
      --bc-decay "$BC_DECAY" \
      --bc-min "$BC_MIN" \
      --lr "$SAFE_LR" \
      --seed "$SEED" \
      --device "$DEVICE"
    ;;

  staged)
    setup_real_env
    RUN_DIR="${RUN_DIR:-runs/dapg_v9_staged}"
    NUM_ENVS="${NUM_ENVS:-1}"
    TOTAL_STEPS="${TOTAL_STEPS:-100000}"
    MAX_EPISODES="${MAX_EPISODES:-100}"
    BC_COEF="${BC_COEF:-0.5}"
    BC_DECAY="${BC_DECAY:-0.98}"
    BC_MIN="${BC_MIN:-0.02}"
    CRITIC_WARMUP="${CRITIC_WARMUP:-3}"
    echo "[staged] 5 阶段课程解锁 DAPG 对照训练 -> $RUN_DIR (train_seeds=$TRAIN_SEEDS, num_envs=$NUM_ENVS, device=$DEVICE)"
    python scripts/mcrl.py ppo \
      --run "$RUN_DIR" \
      --init "$INIT_CKPT" \
      --pov-size "$POV_SIZE" \
      --action-repeat "$ACTION_REPEAT" \
      --start-profile "$START_PROFILE" \
      --teacher-eat-below "$TEACHER_EAT_BELOW" \
      --train-seeds "$TRAIN_SEEDS" \
      --staged 1 \
      --num-envs "$NUM_ENVS" \
      --total-steps "$TOTAL_STEPS" \
      --max-episodes "$MAX_EPISODES" \
      --critic-warmup "$CRITIC_WARMUP" \
      --bc-coef "$BC_COEF" \
      --bc-decay "$BC_DECAY" \
      --bc-min "$BC_MIN" \
      --lr "$LR" \
      --seed "$SEED" \
      --device "$DEVICE"
    ;;

  ablation_no_bc)
    setup_real_env
    RUN_DIR="${RUN_DIR:-runs/ablation_v9_no_bc}"
    NUM_ENVS="${NUM_ENVS:-1}"
    TOTAL_STEPS="${TOTAL_STEPS:-40000}"
    MAX_EPISODES="${MAX_EPISODES:-15}"
    SAFE_LR="${SAFE_LR:-1e-5}"
    CRITIC_WARMUP="${CRITIC_WARMUP:-8}"
    SAFE_TASKS="${SAFE_TASKS:-survive_day}"
    SAFE_WEIGHTS="${SAFE_WEIGHTS:-{\"survive_day\":1.0}}"
    echo "[ablation] 仅 BC 初始化 + 纯 PPO（与 train_safe 同配置，仅关闭持续模仿损失） -> $RUN_DIR"
    python scripts/mcrl.py ppo \
      --run "$RUN_DIR" \
      --init "$INIT_CKPT" \
      --pov-size "$POV_SIZE" \
      --action-repeat "$ACTION_REPEAT" \
      --start-profile "$START_PROFILE" \
      --teacher-eat-below "$TEACHER_EAT_BELOW" \
      --tasks "$SAFE_TASKS" \
      --train-seeds "$TRAIN_SEEDS" \
      --staged 0 \
      --task-weights "$SAFE_WEIGHTS" \
      --num-envs "$NUM_ENVS" \
      --total-steps "$TOTAL_STEPS" \
      --max-episodes "$MAX_EPISODES" \
      --critic-warmup "$CRITIC_WARMUP" \
      --bc-coef 0 \
      --bc-decay 1.0 \
      --bc-min 0 \
      --lr "$SAFE_LR" \
      --seed "$SEED" \
      --device "$DEVICE"
    ;;

  eval_val)
    CKPT="${2:-}"
    if [[ -z "$CKPT" ]]; then
      echo "用法: bash scripts/train_dapg.sh eval_val <checkpoint_path>"
      exit 1
    fi
    setup_real_env
    WORKERS="${WORKERS:-1}"
    VAL_SEEDS="${VAL_SEEDS:-1162,1222,1242,10010,10011,10012,10013,10014,10015}"
    TAG="$(basename "$(dirname "$CKPT")")_$(basename "$CKPT" .pt)"
    VAL_RUN_DIR="${VAL_RUN_DIR:-runs/eval/val_${TAG}}"
    OUT_JSON="${OUT_JSON:-runs/eval/val_${TAG}.json}"
    mkdir -p "$VAL_RUN_DIR" "$(dirname "$OUT_JSON")"
    echo "[eval_val] 独立验证种子自测（对齐 submission.py: deterministic=True, action_repeat=1, seeds=$VAL_SEEDS）: $CKPT -> $OUT_JSON (run=$VAL_RUN_DIR, workers=$WORKERS)"
    python scripts/mcrl.py eval \
      --agent policy \
      --checkpoint "$CKPT" \
      --action-repeat 1 \
      --deterministic \
      --validation \
      --seeds "$VAL_SEEDS" \
      --workers "$WORKERS" \
      --record \
      --run "$VAL_RUN_DIR" \
      --out "$OUT_JSON"
    ;;

  *)
    echo "未知模式: $MODE"
    sed -n '2,11p' "$0"
    exit 1
    ;;
esac
