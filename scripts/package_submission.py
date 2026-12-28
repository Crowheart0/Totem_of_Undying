"""把仓库产出打包成「组长学号.zip」（A 的 D0+22~26 交付物）。

结构（解压后顶层目录 = 学号，内部文件名统一英文）：

    学号/
    ├── submission.py
    ├── weights/best.pt
    ├── code/        策略和训练所依赖的算法源码
    ├── results/{policy,noop,daytime,random_macro}.json + dashboard.html + replay/*.html
    ├── pre.pptx
    └── report.pdf

打包前会先跑 scripts/check_submission.py 做合规检查；缺失文件会提示但不中断（开发期常见）。

用法：
    python scripts/package_submission.py --sid 520xxxxxxx
    python scripts/package_submission.py --sid 520xxxxxxx --skip-check
"""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# v9 的 73 维输入、34 个动作与可选单帧视觉分支都需要随权重交付。
CODE_FILES = [
    "agents.py", "copl_hunt.py", "skill_gate.py", "ppo.py", "imitation.py", "expert.py",
    "models.py", "features.py", "macros.py", "hunt_vision.py",
    "task_env.py", "privileged.py", "vec_env.py",
]


def copy_if(src: Path, dst: Path):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    print(f"  [缺] {src.relative_to(ROOT) if ROOT in src.parents else src}")
    return False


def build(staging: Path, sid: str) -> list:
    missing = []

    def need(src: Path, dst: Path, label: str):
        if not copy_if(src, dst):
            missing.append(label)

    # submission.py + 权重（只复制 submission.py 实际引用的 .pt）
    need(ROOT / "submission.py", staging / "submission.py", "submission.py")
    sub = ROOT / "submission.py"
    refs = []
    if sub.exists():
        import re
        refs = re.findall(r'[\'"]((?:[\w./-]+\.pt))[\'"]', sub.read_text(encoding="utf-8"))
    if refs:
        for ref in refs:
            src = (ROOT / "weights" / Path(ref).name)
            if copy_if(src, staging / "weights" / Path(ref).name):
                print(f"  [OK] weights/{Path(ref).name}")
            else:
                missing.append(f"weights/{Path(ref).name}")
    else:
        need(ROOT / "weights" / "best.pt", staging / "weights" / "best.pt", "weights/best.pt")

    # 只打包算法源码，不打包示范、额外权重或评测环境。
    for name in CODE_FILES:
        src = ROOT / "mc_rl" / name
        if copy_if(src, staging / "code" / "mc_rl" / name):
            print(f"  [OK] code/mc_rl/{name}")
        else:
            missing.append(f"code/mc_rl/{name}")

    # results/：四个评测 json + dashboard + replay
    for name in ("policy", "noop", "daytime", "random_macro"):
        need(ROOT / "runs" / "eval" / f"{name}.json",
             staging / "results" / f"{name}.json", f"results/{name}.json")
    need(ROOT / "runs" / "dashboard.html", staging / "results" / "dashboard.html",
         "results/dashboard.html")
    replays = list((ROOT / "runs" / "eval" / "replays").glob("*.html")) \
        if (ROOT / "runs" / "eval" / "replays").exists() else []
    if replays:
        for p in replays:
            copy_if(p, staging / "results" / "replay" / p.name)
        print(f"  [OK] results/replay/ ×{len(replays)}")
    else:
        missing.append("results/replay/*.html（至少 1 局）")

    # 展示与报告
    need(ROOT / "pre.pptx", staging / "pre.pptx", "pre.pptx")
    need(ROOT / "report.pdf", staging / "report.pdf", "report.pdf")

    return missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sid", required=True, help="组长学号（顶层目录名）")
    parser.add_argument("--skip-check", action="store_true", help="跳过打包前合规检查")
    args = parser.parse_args(argv)

    release = ROOT / "release"
    staging = release / args.sid
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    print(f"== 收集文件 -> {staging.relative_to(ROOT)}")
    missing = build(staging, args.sid)

    if not args.skip_check:
        print("\n== 合规检查")
        import importlib.util

        check_path = ROOT / "scripts" / "check_submission.py"
        spec = importlib.util.spec_from_file_location("check_submission", check_path)
        check_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(check_mod)

        code = check_mod.check(staging, args.sid, allow_missing=bool(missing))
        if code == 2:
            print("合规检查有硬性错误。若处于开发期，可先补齐再打包；本次不生成 zip。")
            return 2
    else:
        print("（已跳过合规检查）")

    # 防御性清理：字节码缓存绝不进入提交包（作业明令禁止 __pycache__）
    for pyc in staging.rglob("__pycache__"):
        shutil.rmtree(pyc, ignore_errors=True)

    zip_path = ROOT / f"{args.sid}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(staging.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(release))
    print(f"\n== 已生成 {zip_path}（顶层目录 {args.sid}/）")
    if missing:
        print("缺失文件提醒（补齐后重新打包即可）：")
        for m in missing:
            print(f"  - {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
