#!/usr/bin/env bash
# 启动 Xdummy X 服务器（:1），供 minerl 无头运行。
#
# 背景：Ubuntu 24.04+/26.04 的 Xvfb 会让 LWJGL 2.9 崩溃
# （RandR 枚举输出为空 -> LinuxDisplay.getAvailableDisplayModes 数组越界），
# Xdummy 驱动的 RandR 有真实输出，GLX 走 Mesa llvmpipe 软件渲染，稳定可用。
#
# 用法：
#   bash scripts/start_xserver.sh          # 未启动则启动，已在跑则直接复用
#   export DISPLAY=:1                      # 之后跑 eval/训练前设置

set -euo pipefail
cd "$(dirname "$0")/.."

CONF="$(pwd)/scripts/dummy-xorg.conf"

if xdpyinfo -display :1 >/dev/null 2>&1; then
    echo ":1 已在运行，直接复用（export DISPLAY=:1）"
    exit 0
fi

if ! command -v Xorg >/dev/null 2>&1; then
    echo "缺少 Xorg/dummy 驱动，先执行：sudo apt install -y xserver-xorg-core xserver-xorg-video-dummy x11-utils mesa-utils"
    exit 1
fi

Xorg :1 -config "$CONF" -logfile /tmp/xorg.log -noreset &
for _ in $(seq 1 10); do
    sleep 1
    if xdpyinfo -display :1 >/dev/null 2>&1; then
        echo "Xdummy 已启动：export DISPLAY=:1"
        exit 0
    fi
done

echo "Xorg :1 启动失败，日志：/tmp/xorg.log"
tail -20 /tmp/xorg.log
exit 1
