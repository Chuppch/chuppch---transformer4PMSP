"""一条命令跑验收并生成报告。

用法：
    python acceptance/run_acceptance.py --stage 2
    python acceptance/run_acceptance.py --stage 6 --root D:/path/to/project

--stage N 只跑阶段 N 的测试；加 --upto 则把阶段 1 到 N 全部跑一遍。
报告写到 <项目>/results/验收报告_阶段N_时间.md。
"""
import argparse
import datetime as dt
import hashlib
import os
import random
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE_FILES = {
    1: ["test_s1_instance_env.py"],
    2: ["test_s2_state.py"],
    3: ["test_s3_network.py"],
    4: ["test_s4_ppo.py"],
    5: ["test_s5_pilot.py"],
    6: ["test_s6_eval.py"],
}


def package_hash():
    h = hashlib.sha256()
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".py", ".json"}:
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def git_info(root):
    try:
        c = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", ".", ":(exclude)results", ":(exclude,glob)**/__pycache__/**"], capture_output=True, text=True).stdout.strip()
        return c or "无 git", "有未提交的改动" if d else "干净"
    except Exception:
        return "无 git", "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--upto", action="store_true")
    ap.add_argument("--root", default=str(HERE.parent))
    a = ap.parse_args()
    root = Path(a.root).resolve()
    seed = random.SystemRandom().randint(1, 10**9)
    env = dict(os.environ, PMSP_ROOT=str(root), ACCEPT_SEED=str(seed))
    stages = range(1, a.stage + 1) if a.upto else [a.stage]
    files = [str(HERE / f) for s in stages for f in STAGE_FILES[s]]
    out_dir = root / "results"
    out_dir.mkdir(exist_ok=True)
    xml = out_dir / "_junit.xml"
    diag = out_dir / "_diagnostics.md"
    if diag.exists():
        diag.unlink()
    t0 = dt.datetime.now()
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}", *files],
                   env=env, cwd=str(HERE))
    t1 = dt.datetime.now()

    rows, n_pass, n_fail = [], 0, 0
    for tc in ET.parse(xml).getroot().iter("testcase"):
        name = f"{tc.get('classname').split('.')[-1]}::{tc.get('name')}"
        fail = tc.find("failure") if tc.find("failure") is not None else tc.find("error")
        skip = tc.find("skipped")
        if fail is not None:
            msg = (fail.get("message") or "").split("\nassert")[0].replace("\n", " ").replace("|", "/")[:300]
            rows.append(f"| {name} | 不通过 | {msg} |")
            n_fail += 1
        elif skip is not None:
            rows.append(f"| {name} | 未运行 | {(skip.get('message') or '')[:200]} |")
            n_fail += 1
        else:
            rows.append(f"| {name} | 通过 | |")
            n_pass += 1

    commit, dirty = git_info(root)
    verdict = "全部通过" if n_fail == 0 else f"未通过（{n_fail} 项）"
    rep = [
        f"# 验收报告 阶段 {'1–' if a.upto else ''}{a.stage}",
        "",
        f"- 结论：{verdict}",
        f"- 运行时间：{t0:%Y-%m-%d %H:%M} 至 {t1:%H:%M}",
        f"- 本次随机种子：{seed}",
        f"- 代码版本：{commit}（{dirty}）",
        f"- 测试包校验值：{package_hash()}",
        f"- 通过 {n_pass} 项，未通过或未运行 {n_fail} 项",
        "",
        "| 测试 | 结果 | 说明 |",
        "|---|---|---|",
        *rows,
    ]
    if diag.exists():
        rep += ["", "## 诊断数据", "", diag.read_text(encoding="utf-8")]
    tbl = out_dir / "eval_table.md"
    if 6 in stages and tbl.exists():
        rep += ["", "## 结果表", "", tbl.read_text(encoding="utf-8")]
    path = out_dir / f"验收报告_阶段{a.stage}_{t0:%Y%m%d-%H%M}.md"
    path.write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"\n{verdict}，报告：{path}")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
