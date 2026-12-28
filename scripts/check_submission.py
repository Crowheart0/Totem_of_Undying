"""提交包合规检查（A 的 D0+18~22 交付物）。

按作业 §5.1/§5.2 逐项核对压缩包解压后的目录（或打包前的暂存目录）：

用法：
    python scripts/check_submission.py --dir 学号目录 --sid 学号 [--allow-missing]

退出码：0 = 全部通过；1 = 有警告；2 = 有硬性错误。
"""

import argparse
import json
import re
import sys
from pathlib import Path

REQUIRED_FILES = [
    "submission.py",
    "weights/best.pt",
    "code/mc_rl/agents.py",
    "code/mc_rl/copl_hunt.py",
    "code/mc_rl/skill_gate.py",
    "code/mc_rl/ppo.py",
    "code/mc_rl/imitation.py",
    "code/mc_rl/expert.py",
    "code/mc_rl/models.py",
    "code/mc_rl/features.py",
    "code/mc_rl/macros.py",
    "code/mc_rl/hunt_vision.py",
    "code/mc_rl/task_env.py",
    "code/mc_rl/privileged.py",
    "code/mc_rl/vec_env.py",
    "results/policy.json",
    "results/noop.json",
    "results/daytime.json",
    "results/random_macro.json",
    "results/dashboard.html",
    "pre.pptx",
    "report.pdf",
]

FORBIDDEN_NAMES = ("__pycache__", ".ipynb_checkpoints", ".git", ".venv", "venv", "node_modules")

# 不准出现在提交包里的东西（关键词匹配路径）
FORBIDDEN_PATTERNS = (
    r"/runs/",           # runs/ 下的临时检查点
    r"\.pt$",             # 除 weights/best.pt 外的任何权重（在文件级单独豁免）
    r"\.npz$",            # demo 数据集
    r"\.jar$",            # Minecraft 客户端
    r"\.whl$",
    r"minerl/Malmo",      # 游戏端
)

# submission.py 里不允许出现的副作用标记
FORBIDDEN_CODE = (
    r"make_env\(",        # 不得启动 Minecraft
    r"\.train\(",         # 不得训练
    r"requests\.|urllib|socket\.|http://|https://",  # 不得联网
    r"os\.environ\[.JAVA_HOME",  # 不操纵环境变量
)

# 绝对路径启发：Windows 盘符 / 类 Unix 根路径 / 用户目录
ABS_PATH_RE = re.compile(r"([A-Za-z]:[\\/])|(/home/)|(/mnt/)|(Path\(.?/)|(open\(.?/)")


def collect_files(root: Path):
    return sorted(p for p in root.rglob("*") if p.is_file())


def check(submit_dir: Path, sid: str, allow_missing: bool = False):
    errors, warnings, passed = [], [], []

    def ok(msg):
        passed.append(msg)

    def warn(msg):
        warnings.append(msg)

    def bad(msg):
        errors.append(msg)

    # 0) 顶层目录名 = 学号
    if submit_dir.name != sid:
        bad(f"顶层目录名应为学号「{sid}」，实际为「{submit_dir.name}」")
    else:
        ok(f"顶层目录名 = 学号（{sid}）")

    files = collect_files(submit_dir)
    rels = {str(p.relative_to(submit_dir)).replace("\\", "/") for p in files}

    # 1) 必交文件
    for name in REQUIRED_FILES:
        if name in rels:
            ok(f"存在 {name}")
        else:
            (warn if allow_missing else bad)(f"缺少 {name}")

    # 2) 禁用目录/文件
    for p in files:
        rel = str(p.relative_to(submit_dir)).replace("\\", "/")
        if any(fn in rel.split("/") for fn in FORBIDDEN_NAMES):
            bad(f"不应包含 {rel}（{FORBIDDEN_NAMES}）")
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, rel) and rel != "weights/best.pt":
                bad(f"不应包含 {rel}（命中 {pat}）")
    extra = [r for r in rels if not r.startswith(("weights/", "code/mc_rl/", "results/replay/"))
             and r not in REQUIRED_FILES and not r.endswith(".md")]
    for r in extra:
        warn(f"非必需文件 {r}（检查是否误带）")

    # 3) replay 至少 1 局
    replays = [r for r in rels if r.startswith("results/replay/") and r.endswith(".html")]
    if replays:
        ok(f"replay/ 有 {len(replays)} 局回放 HTML")
    else:
        (warn if allow_missing else bad)("results/replay/ 至少要有 1 局回放 HTML")

    # 4) weights 只放 submission.py 实际加载的
    sub = submit_dir / "submission.py"
    if sub.exists():
        text = sub.read_text(encoding="utf-8")
        refs = set(re.findall(r'[\'"]((?:[\w./-]+\.pt))[\'"]', text))
        weights = {r for r in rels if r.startswith("weights/")}
        for w in weights:
            name = w[len("weights/"):]
            if name not in refs and f"weights/{name}" not in refs and not any(r.endswith(name) for r in refs):
                bad(f"weights/{name} 未被 submission.py 加载（只放实际加载的权重）")
        for r in refs:
            if not (submit_dir / "weights" / Path(r).name).exists():
                bad(f"submission.py 引用了 {r}，但 weights/ 里没有")
        if refs and all(r.endswith(".pt") for r in refs):
            ok(f"submission.py 引用权重 {sorted(refs)}，与 weights/ 一致")

        # 5) 无副作用 / 无绝对路径
        for pat in FORBIDDEN_CODE:
            if re.search(pat, text):
                bad(f"submission.py 命中副作用标记 {pat}")
        if re.search(r"Path\(__file__\)", text):
            ok("submission.py 用 Path(__file__) 相对加载")
        else:
            warn("submission.py 未见 Path(__file__) 相对路径写法")
        m = ABS_PATH_RE.search(text)
        if m:
            bad(f"submission.py 疑似绝对路径：{m.group(0)!r} 附近")

        # 6) 三行评测自测（不启动 Minecraft，只验 import + callable）
        import importlib.util
        import shutil as _shutil
        import sys as _sys
        import tempfile

        _sys.dont_write_bytecode = True  # 不在包内产生 __pycache__

        spec = importlib.util.spec_from_file_location("submission", sub)
        module = importlib.util.module_from_spec(spec)
        overlay_tmp = None
        try:
            # 模拟助教侧工作目录：基线包根目录 + code/mc_rl/*.py 覆盖到 mc_rl/ 上。
            baseline_root = Path(__file__).resolve().parent.parent
            if (baseline_root / "mc_rl").exists():
                overlay_tmp = Path(tempfile.mkdtemp(prefix="submission_check_"))
                merged = overlay_tmp / "mc_rl"
                _shutil.copytree(baseline_root / "mc_rl", merged)
                code_mc = submit_dir / "code" / "mc_rl"
                if code_mc.exists():
                    for f in code_mc.glob("*.py"):
                        _shutil.copy2(f, merged / f.name)
                # 顺序：提交的 mc_rl 覆盖层优先，其后才是基线仓库的 survive_day/ 等模块。
                _sys.path.insert(0, str(baseline_root))  # survive_day/ 等基线模块
                _sys.path.insert(0, str(overlay_tmp))
            else:
                warn("找不到基线包（mc_rl/），import 自测降级：只用 code/ 目录")
                _sys.path.insert(0, str(submit_dir / "code"))
            _sys.path.insert(0, str(submit_dir))
            spec.loader.exec_module(module)
            agent = getattr(module, "agent", None)
            if callable(agent):
                ok("from submission import agent：callable，三行评测入口可用")
            else:
                bad("submission.py 缺少模块级 callable agent")
        except FileNotFoundError as exc:
            bad(f"import submission 失败（权重缺失？）：{exc}")
        except Exception as exc:  # noqa: BLE001
            bad(f"import submission 抛异常：{type(exc).__name__}: {exc}")
        finally:
            if overlay_tmp is not None:
                _shutil.rmtree(overlay_tmp, ignore_errors=True)

    # 7) code/ 只放改过的算法文件
    code_files = [r for r in rels if r.startswith("code/")]
    for r in code_files:
        if r not in REQUIRED_FILES and not r.endswith(("__init__.py",)):
            warn(f"code/ 里多了 {r}（只放实际改过的算法文件）")

    print(f"== 提交包检查：{submit_dir}")
    for m in passed:
        print(f"  [OK]  {m}")
    for m in warnings:
        print(f"  [WARN] {m}")
    for m in errors:
        print(f"  [FAIL] {m}")
    print(f"== 结果：{len(passed)} 通过 / {len(warnings)} 警告 / {len(errors)} 错误")
    return 2 if errors else (1 if warnings else 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, help="解压后的学号目录（或打包前暂存目录）")
    parser.add_argument("--sid", required=True, help="组长学号")
    parser.add_argument("--allow-missing", action="store_true", help="把缺文件降级为警告（开发期用）")
    args = parser.parse_args(argv)
    sys.exit(check(Path(args.dir), args.sid, args.allow_missing))


if __name__ == "__main__":
    main()
