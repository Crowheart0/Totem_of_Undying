#!/usr/bin/env bash
# 三基线 10 种子正式评测（真实 Minecraft 环境，WSL2 / Linux）。
#
# 用法：
#   bash scripts/eval_baselines.sh [workers]
#   例如 bash scripts/eval_baselines.sh 4
#
# 说明：
#   - 每个 worker ≈ 3 核 / 2.3 GB，机器弱就把 workers 调小（默认 4）；
#   - 先做真实环境自检（REAL_ENV_RESET_OK），再依次跑 noop / daytime / random_macro；
#   - 三组共 30 局，每局 7–20 分钟，按 workers=4 估算总耗时约 1–3 小时，建议后台跑：
#       nohup bash scripts/eval_baselines.sh 4 > runs/eval/baselines.log 2>&1 &
#   - 跑完自动生成对比表 runs/eval/summary_baselines.md。
set -euo pipefail

cd "$(dirname "$0")/.."
WORKERS="${1:-4}"

# LWJGL 2.9 拒绝 xvfb-run 默认的 8 位色深屏幕：统一用 24 位 + 1400x900。
XVFB_OPTS="-s \"-screen 0 1400x900x24\""

export JAVA_HOME="${JAVA_HOME:-$CONDA_PREFIX}"
export PATH="$JAVA_HOME/bin:$PATH"
mkdir -p runs/eval

echo "[0/3] 环境自检（JDK 必须 1.8.x）"
java -version 2>&1 | head -n 1

echo "[1/3] 真实环境自检"
xvfb-run -a $XVFB_OPTS python - <<'PY'
from survive_day import make_env
env = make_env(11, action_repeat=8, strip_reward=True)
print("REAL_ENV_RESET_OK", sorted(env.reset().keys()))
env.close()
PY

echo "[2/3] 三基线 10 种子评测（workers=$WORKERS）"
for agent in noop daytime random_macro; do
  echo "----- $agent -----"
  xvfb-run -a $XVFB_OPTS python scripts/mcrl.py eval \
      --agent "$agent" --workers "$WORKERS" --out "runs/eval/$agent.json"
done

echo "[3/3] 汇总对比表"
python scripts/aggregate_results.py \
    runs/eval/noop.json runs/eval/daytime.json runs/eval/random_macro.json \
    --md runs/eval/summary_baselines.md

echo "完成。结果：runs/eval/{noop,daytime,random_macro}.json + summary_baselines.md"
