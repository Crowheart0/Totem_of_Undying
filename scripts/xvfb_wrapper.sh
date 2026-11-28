#!/usr/bin/env bash
# MC_XVFB 指向本脚本：minerl 需要显示且 DISPLAY 缺失/陈旧时，自动起 Xdummy 代替 Xvfb。
#
# 背景：Ubuntu 24.04+/26.04 的 Xvfb 会让 LWJGL 2.9 崩溃（RandR 枚举为空 ->
# LinuxDisplay.getAvailableDisplayModes 数组越界）。框架 ensure_display 会以
#   <MC_XVFB> :N -screen 0 WxHx24 -nolisten tcp -ac [-xkbdir ...]
# 调用我们，这里只取显示号 :N，用 dummy 驱动配置启动 Xorg。
set -euo pipefail

CONF="$(cd "$(dirname "$0")" && pwd)/dummy-xorg.conf"
DISPLAY_NO="${1:-:99}"
exec Xorg "$DISPLAY_NO" -config "$CONF" -noreset
