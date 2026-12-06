#!/usr/bin/env bash
# 路线 3（DAPG）统一训练、冒烟与整合消融脚本（D 维护）。
#
# 用法：
#   bash scripts/train_dapg.sh mock            # 10 秒：mock 环境联调 + 接口验收校验
#   bash scripts/train_dapg.sh smoke           # 3-5 分钟：真实 Minecraft 短程冒烟（1 环境）
#   bash scripts/train_dapg.sh train           # M3 主线：固定权重联合微调（staged=0）
#   bash scripts/train_dapg.sh staged          # 对照组：5 阶段课程解锁（staged=1）
#   bash scripts/train_dapg.sh ablation_no_bc  # 消融组：仅 BC 初始化 + 纯 PPO（关闭持续模仿损失）
#   bash scripts/train_dapg.sh skill_dapg      # 增强版：one-hot 对齐 + 技能过滤在线 BC + tools 课程
#   bash scripts/train_dapg.sh eval_val <ckpt> # 独立验证种子自测（不碰官方 10 评测种子）
#
# 可通过环境变量覆盖默认配置（便于 16GB 笔记本与多核服务器共用）：
#   NUM_ENVS=2 DEVICE=cpu LR=1e-4 TOTAL_STEPS=100000 MAX_EPISODES=100 \
#   INIT_CKPT=checkpoints/bc_v4_dagger.pt RUN_DIR=runs/dapg_v1 \
#   bash scripts/train_dapg.sh train
set -euo pipefail

cd "$(dirname "$0")/.."
MODE="${1:-}"
if [[ -z "$MODE" ]]; then
  sed -n '2,16p' "$0"
  exit 1
fi

INIT_CKPT="${INIT_CKPT:-checkpoints/bc_v4_dagger.pt}"
POV_SIZE="${POV_SIZE:-64}"
DEVICE="${DEVICE:-cpu}"
LR="${LR:-1e-4}"
SEED="${SEED:-0}"
TASKS="${TASKS:-wood,craft,survive_day}"
if [[ -z "${TASK_WEIGHTS:-}" ]]; then
  TASK_WEIGHTS='{"wood":0.25,"craft":0.15,"survive_day":0.6}'
fi

setup_real_env() {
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

    echo "[mock] 自动校验 D0+12 接口验收条件..."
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
print(f"MOCK_ACCEPTANCE_OK: {type(model).__name__}, pov_size={model.pov_size}")
PY
    ;;

  smoke)
    setup_real_env
    RUN_DIR="${RUN_DIR:-runs/dapg_smoke_real}"
    NUM_ENVS="${NUM_ENVS:-1}"
    echo "[smoke] 真实 Minecraft 短程冒烟 -> $RUN_DIR (num_envs=$NUM_ENVS, device=$DEVICE)"
    python scripts/mcrl.py ppo \
      --run "$RUN_DIR" \
      --init "$INIT_CKPT" \
      --pov-size "$POV_SIZE" \
      --tasks wood,craft,survive_day \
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
    RUN_DIR="${RUN_DIR:-runs/dapg_v1}"
    NUM_ENVS="${NUM_ENVS:-2}"
    TOTAL_STEPS="${TOTAL_STEPS:-100000}"
    MAX_EPISODES="${MAX_EPISODES:-100}"
    BC_COEF="${BC_COEF:-0.5}"
    BC_DECAY="${BC_DECAY:-0.96}"
    BC_MIN="${BC_MIN:-0.02}"
    CRITIC_WARMUP="${CRITIC_WARMUP:-3}"
    echo "[train] 路线 3 DAPG 正式训练 -> $RUN_DIR (init=$INIT_CKPT, num_envs=$NUM_ENVS, device=$DEVICE)"
    python scripts/mcrl.py ppo \
      --run "$RUN_DIR" \
      --init "$INIT_CKPT" \
      --pov-size "$POV_SIZE" \
      --tasks "$TASKS" \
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

  staged)
    setup_real_env
    RUN_DIR="${RUN_DIR:-runs/dapg_staged}"
    NUM_ENVS="${NUM_ENVS:-2}"
    TOTAL_STEPS="${TOTAL_STEPS:-100000}"
    MAX_EPISODES="${MAX_EPISODES:-100}"
    BC_COEF="${BC_COEF:-0.5}"
    BC_DECAY="${BC_DECAY:-0.98}"
    BC_MIN="${BC_MIN:-0.02}"
    CRITIC_WARMUP="${CRITIC_WARMUP:-3}"
    echo "[staged] 5 阶段课程解锁 DAPG 对照训练 -> $RUN_DIR (num_envs=$NUM_ENVS, device=$DEVICE)"
    python scripts/mcrl.py ppo \
      --run "$RUN_DIR" \
      --init "$INIT_CKPT" \
      --pov-size "$POV_SIZE" \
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
    RUN_DIR="${RUN_DIR:-runs/ablation_bc_init_only}"
    NUM_ENVS="${NUM_ENVS:-2}"
    TOTAL_STEPS="${TOTAL_STEPS:-100000}"
    MAX_EPISODES="${MAX_EPISODES:-100}"
    CRITIC_WARMUP="${CRITIC_WARMUP:-3}"
    echo "[ablation] 仅 BC 初始化 + 纯 PPO（关闭持续模仿损失） -> $RUN_DIR"
    python scripts/mcrl.py ppo \
      --run "$RUN_DIR" \
      --init "$INIT_CKPT" \
      --pov-size "$POV_SIZE" \
      --tasks "$TASKS" \
      --staged 0 \
      --task-weights "$TASK_WEIGHTS" \
      --num-envs "$NUM_ENVS" \
      --total-steps "$TOTAL_STEPS" \
      --max-episodes "$MAX_EPISODES" \
      --critic-warmup "$CRITIC_WARMUP" \
      --bc-coef 0 \
      --bc-decay 1.0 \
      --bc-min 0 \
      --lr "$LR" \
      --seed "$SEED" \
      --device "$DEVICE"
    ;;

  skill_dapg)
    setup_real_env
    RUN_DIR="${RUN_DIR:-runs/dapg_v6_chop6_skill_v2}"
    INIT_CKPT="${INIT_CKPT_SKILL:-checkpoints/bc_v6_chop6.pt}"
    NUM_ENVS="${NUM_ENVS:-4}"
    TOTAL_STEPS="${TOTAL_STEPS:-80000}"
    MAX_EPISODES="${MAX_EPISODES:-95}"
    CRITIC_WARMUP="${CRITIC_WARMUP:-10}"
    SKILL_LR="${SKILL_LR:-1e-5}"
    SKILL_TASKS="${SKILL_TASKS:-wood,craft,tools,survive_day}"
    SKILL_WEIGHTS="${SKILL_WEIGHTS:-{\"wood\":0.35,\"craft\":0.20,\"tools\":0.15,\"survive_day\":0.30}}"
    ALIGN_PROB="${ALIGN_PROB:-0.7}"
    BC_COEF="${BC_COEF:-0.015}"
    BC_DECAY="${BC_DECAY:-0.95}"
    BC_MIN="${BC_MIN:-0.002}"
    CHOP_REACH="${CHOP_REACH:-2.4}"
    echo "[skill_dapg] 技能链增强 DAPG -> $RUN_DIR (init=$INIT_CKPT, align=$ALIGN_PROB, bc_skill_only=1, bc_coef=$BC_COEF)"
    python scripts/mcrl.py ppo \
      --run "$RUN_DIR" \
      --init "$INIT_CKPT" \
      --pov-size "$POV_SIZE" \
      --tasks "$SKILL_TASKS" \
      --staged 0 \
      --task-weights "$SKILL_WEIGHTS" \
      --train-seeds 1300-1999 \
      --num-envs "$NUM_ENVS" \
      --rollout-steps 512 \
      --epochs 2 \
      --minibatch 256 \
      --total-steps "$TOTAL_STEPS" \
      --max-episodes "$MAX_EPISODES" \
      --critic-warmup "$CRITIC_WARMUP" \
      --lr "$SKILL_LR" \
      --clip 0.1 \
      --vf-coef 0.25 \
      --ent-coef 0.0005 \
      --bc-coef "$BC_COEF" \
      --bc-decay "$BC_DECAY" \
      --bc-min "$BC_MIN" \
      --bc-skill-only 1 \
      --align-survive-onehot "$ALIGN_PROB" \
      --chop-reach "$CHOP_REACH" \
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
    WORKERS="${WORKERS:-2}"
    VAL_SEEDS="${VAL_SEEDS:-4001,4002,4003,4004}"
    OUT_JSON="${OUT_JSON:-runs/eval/val_$(basename "$(dirname "$CKPT")")_$(basename "$CKPT" .pt).json}"
    mkdir -p "$(dirname "$OUT_JSON")"
    echo "[eval_val] 独立验证种子自测（非官方 10 种子，seeds=$VAL_SEEDS）: $CKPT -> $OUT_JSON (workers=$WORKERS)"
    python scripts/mcrl.py eval \
      --agent policy \
      --checkpoint "$CKPT" \
      --validation \
      --seeds "$VAL_SEEDS" \
      --workers "$WORKERS" \
      --record \
      --out "$OUT_JSON"
    ;;

  *)
    echo "未知模式: $MODE"
    sed -n '2,10p' "$0"
    exit 1
    ;;
esac
