"""无显示器机器上给 Minecraft 起一个 Xvfb。

优先用 PATH 里的 Xvfb；否则用 MC_XVFB 指向的二进制（服务器上是从 apt 包解出来的用户态 Xvfb）。
每个进程起一个独立显示号，进程退出时一起关掉。
"""

import atexit
import os
import shutil
import subprocess
import time

DEFAULT_XVFB = "/usr/bin/Xvfb"


def display_is_available(display):
    """Return whether an X client can use DISPLAY, with a path fallback for minimal hosts."""
    if not display:
        return False
    probe = shutil.which("xdpyinfo")
    if probe:
        try:
            result = subprocess.run(
                [probe, "-display", str(display)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0
    value = str(display)
    if value.startswith("unix:"):
        value = value[4:]
    elif not value.startswith(":"):
        return True
    number = value[1:].split(".", 1)[0]
    return number.isdigit() and os.path.exists(f"/tmp/.X11-unix/X{number}")


def _find_xvfb():
    for candidate in (os.environ.get("MC_XVFB"), shutil.which("Xvfb"), DEFAULT_XVFB):
        if candidate and os.path.exists(candidate):
            return candidate
    return None


def ensure_display(force_new=False):
    display = os.environ.get("DISPLAY")
    if not force_new and display_is_available(display):
        return display
    binary = _find_xvfb()
    if binary is None:
        raise RuntimeError("没有 DISPLAY，也找不到 Xvfb；设置 MC_XVFB 指向 Xvfb")
    root = os.path.dirname(os.path.dirname(os.path.dirname(binary)))
    xkb = os.path.join(root, "usr", "share", "X11", "xkb")
    first = 100 + os.getpid() % 300
    last_error = "unknown error"
    attempts = 0
    for number in range(first, 1000):
        if os.path.exists(f"/tmp/.X{number}-lock") or os.path.exists(f"/tmp/.X11-unix/X{number}"):
            continue
        attempts += 1
        cmd = [binary, f":{number}", "-screen", "0", "1024x768x24", "-nolisten", "tcp", "-ac"]
        if os.path.isdir(xkb):
            cmd += ["-xkbdir", xkb]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        time.sleep(1.5)
        if proc.poll() is None:
            os.environ["DISPLAY"] = f":{number}"
            atexit.register(proc.terminate)
            return os.environ["DISPLAY"]
        _stdout, stderr = proc.communicate()
        last_error = (stderr or "unknown error").strip().splitlines()[-1]
        if attempts >= 3:
            break
    raise RuntimeError(f"Xvfb failed after {attempts} attempts: {last_error}")
