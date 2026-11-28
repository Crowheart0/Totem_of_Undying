#!/usr/bin/env bash
# 三基线 10 种子正式评测（真实 Minecraft 环境，WSL2 / Linux）。
#
# 用法：
#   bash scripts/eval_baselines.sh [workers]
#   例如 bash scripts/eval_baselines.sh 4
#
# 说明：
#   - 每 worker ≈ 3 核 / 2.3 GB，机器弱就把 workers 调小（默认 4）；
#   - 自动启动/复用 Xdummy X 服务器（:1，Ubuntu 26.04 的 Xvfb 会崩 LWJGL）；
#   - 三组共 30 局，每局 7–20 分钟，按 workers=4 估算总耗时约 1–3 小时，建议后台跑：
#       nohup bash scripts/eval_baselines.sh 4 > runs/eval/baselines.log 2>&1 &
#   - 跑完自动生成对比表 runs/eval/summary_baselines.md。
set -euo pipefail

cd "$(dirname "$0")/.."
WORKERS="${1:-4}"

export JAVA_HOME="${JAVA_HOME:-$CONDA_PREFIX}"
export PATH="$JAVA_HOME/bin:$PATH"
mkdir -p runs/eval

# 临时目录指到主盘：WSL 的 /tmp 是内存盘（默认仅 RAM 的一半），
# 每个 Minecraft 实例要在里面复制一份客户端（~300MB），并行跑批很快塞满并报
# "No space left on device"。TMPDIR 由框架透传给 worker（scripts/mcrl.py）。
mkdir -p "$HOME/mc_tmp"
rm -rf "$HOME/mc_tmp"/tmp* 2>/dev/null || true
export TMPDIR="$HOME/mc_tmp"

echo "[0/4] X 服务器（Xdummy :1）"
bash scripts/start_xserver.sh
export DISPLAY=:1
# 兜底：框架 v1.2.0 会校验 DISPLAY 可用性，不可用就自动起 X 服务器——
# 把 MC_XVFB 指向 Xdummy 包装脚本，避免它起会崩 LWJGL 的真 Xvfb。
export MC_XVFB="$(pwd)/scripts/xvfb_wrapper.sh"

echo "[1/4] 环境自检（JDK 必须 1.8.x）"
java -version 2>&1 | head -n 1

echo "[2/4] 真实环境自检"
python - <<'PY'
from survive_day import make_env
env = make_env(11, action_repeat=8, strip_reward=True)
print("REAL_ENV_RESET_OK", sorted(env.reset().keys()))
env.close()
PY

echo "[3/4] 三基线 10 种子评测（workers=$WORKERS）"
for agent in noop daytime random_macro; do
  echo "----- $agent -----"
  python scripts/mcrl.py eval \
      --agent "$agent" --workers "$WORKERS" --out "runs/eval/$agent.json"
done

echo "[4/4] 汇总对比表"
python scripts/aggregate_results.py \
    runs/eval/noop.json runs/eval/daytime.json runs/eval/random_macro.json \
    --md runs/eval/summary_baselines.md

echo "完成。结果：runs/eval/{noop,daytime,random_macro}.json + summary_baselines.md"
