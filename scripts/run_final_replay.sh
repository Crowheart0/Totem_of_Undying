#!/usr/bin/env bash
# A 的最终策略回放：固定 seed 11，确定性 argmax、action_repeat=1，
# 与 submission.py 的 PolicyAgent 口径对齐；只用于产生回放，不覆盖正式 policy.json。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
set +u
conda activate mc
set -u
export JAVA_HOME="${JAVA_HOME:-$HOME/miniconda3/envs/mc}"
export PATH="$JAVA_HOME/bin:$PATH"
mkdir -p "$HOME/mc_tmp" runs/eval_replay
rm -rf "$HOME/mc_tmp"/tmp* 2>/dev/null || true
export TMPDIR="$HOME/mc_tmp"

bash scripts/start_xserver.sh
export DISPLAY=:1
export MC_XVFB="$ROOT/scripts/xvfb_wrapper.sh"
export PYTHONUNBUFFERED=1

python scripts/mcrl.py eval \
  --env minerl \
  --agent policy \
  --checkpoint weights/best.pt \
  --seeds 11 \
  --workers 1 \
  --action-repeat 1 \
  --deterministic \
  --record \
  --run runs/eval_replay \
  --out runs/eval_replay/policy_replay.json 2>&1 | tee runs/eval_replay/replay.log

mkdir -p results/replay runs/eval/replays
shopt -s nullglob
replays=(runs/eval_replay/replays/*.html)
if [ "${#replays[@]}" -eq 0 ]; then
  echo "ERROR: replay HTML not generated" >&2
  exit 1
fi
for f in "${replays[@]}"; do
  cp -f "$f" results/replay/
  cp -f "$f" runs/eval/replays/
  echo "[replay] copied $f"
done
echo "[replay] DONE"
