#!/usr/bin/env bash
# A 的正式评测入口：用 submission.agent 逐行对应作业要求的三行评测。
# 串行跑固定十种子，输出 results/policy.json（并镜像 runs/eval/policy.json）。
# 用法（WSL Ubuntu）：
#   bash scripts/run_official_eval.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
set +u
conda activate mc
set -u
export JAVA_HOME="${JAVA_HOME:-$HOME/miniconda3/envs/mc}"
export PATH="$JAVA_HOME/bin:$PATH"
mkdir -p "$HOME/mc_tmp" runs/eval
rm -rf "$HOME/mc_tmp"/tmp* 2>/dev/null || true
export TMPDIR="$HOME/mc_tmp"

bash scripts/start_xserver.sh
export DISPLAY=:1
export MC_XVFB="$ROOT/scripts/xvfb_wrapper.sh"
export PYTHONUNBUFFERED=1

mkdir -p runs/eval
exec > >(tee runs/eval/policy_official.log) 2>&1

echo "[official-eval] start $(date -Is)"
echo "[official-eval] python=$(command -v python) java=$(java -version 2>&1 | head -1) DISPLAY=$DISPLAY"

python - <<'PY'
import json
import time
from pathlib import Path

from submission import agent
from survive_day.eval import evaluate, write_report

out = Path("results/policy.json")
out.parent.mkdir(parents=True, exist_ok=True)
started = time.time()
report = evaluate(agent)
write_report(report, str(out))
# 打包脚本从 runs/eval/policy.json 收集，保留一份同内容的运行产物。
write_report(report, "runs/eval/policy.json")
summary = {
    "median_survival_steps": report["median_survival_steps"],
    "completed_day_count": report["completed_day_count"],
    "survived_day_count": report["survived_day_count"],
    "seeds": report["seeds"],
    "wall_seconds": round(time.time() - started, 1),
}
print("[official-eval] DONE " + json.dumps(summary, ensure_ascii=False), flush=True)
PY

echo "[official-eval] end $(date -Is)"
