import os
import random
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PMSP_ROOT = Path(os.environ.get("PMSP_ROOT", HERE.parent)).resolve()
sys.path.insert(0, str(PMSP_ROOT))

# 固定种子保证可复现；运行种子每次不同，防止针对固定用例写特判
FIXED_SEED = 20261122
RUN_SEED = int(os.environ.get("ACCEPT_SEED", random.SystemRandom().randint(1, 10**9)))
os.environ["ACCEPT_SEED"] = str(RUN_SEED)


def pytest_report_header(config):
    return [f"PMSP_ROOT = {PMSP_ROOT}", f"ACCEPT_SEED = {RUN_SEED}"]


@pytest.fixture(scope="session")
def pmsp():
    try:
        import pmsp as m
    except Exception as e:  # noqa
        pytest.fail(f"无法导入学生的 pmsp 包：{e}")
    return m


@pytest.fixture(scope="session")
def seeds():
    return [FIXED_SEED, RUN_SEED]


@pytest.fixture(scope="session")
def root():
    return PMSP_ROOT


def write_diag(root, title, lines):
    out = root / "results"
    out.mkdir(exist_ok=True)
    with open(out / "_diagnostics.md", "a", encoding="utf-8") as fh:
        fh.write(f"### {title}\n\n" + "\n".join(lines) + "\n\n")
