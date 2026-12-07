"""阶段 1：实例生成、环境、数据集。"""
import json
import random

import numpy as np
import pytest

import oracle as O

TOL = 1e-12


def same_inst(a, b):
    """返回不一致的字段名；浮点按 1e-12 相对误差比较，整数精确比较。"""
    bad = []
    for k in ("family", "batch", "slot", "machine_type"):
        if [int(x) for x in a[k]] != [int(x) for x in b[k]]:
            bad.append(k)
    for k in ("p", "d", "S", "R", "arrival"):
        x, y = np.asarray(a[k], float), np.asarray(b[k], float)
        if x.shape != y.shape or not np.allclose(x, y, rtol=TOL, atol=TOL):
            bad.append(k)
    if int(a["n_f"]) != int(b["n_f"]) or abs(float(a["beta"]) - float(b["beta"])) > TOL:
        bad.append("n_f/beta")
    return bad


# ---------- 实例生成 ----------

def test_generate_matches_spec(pmsp, seeds):
    bad = []
    for seed in seeds:
        rng = random.Random(seed)
        for n_f in (8, 12, 16, 32):
            for beta in (0.0, 0.5):
                ent = [rng.randrange(10**6), rng.randrange(10**6)]
                b = same_inst(pmsp.generate_instance(n_f, beta, ent), O.generate_instance(n_f, beta, ent))
                if b:
                    bad.append(f"n_f={n_f} beta={beta} entropy={ent} 字段 {b}")
    assert not bad, f"{len(bad)} 处与方案第二部分的生成规则不一致：{bad[:3]}"


def test_train_instance(pmsp, seeds):
    rng = random.Random(seeds[1])
    for _ in range(10):
        s, e = rng.choice([90001, 90002, 91001, 91008]), rng.randrange(24000)
        b = same_inst(pmsp.train_instance(s, e), O.generate_instance(8, 0.5, [s, e]))
        assert not b, f"train_instance({s}, {e}) 与 generate_instance(8, 0.5, [{s}, {e}]) 不一致：{b}"


def test_setup_matrix_properties(pmsp, seeds):
    rng = random.Random(seeds[1] + 1)
    bound = 2.0 * np.exp(2 * 0.5 * O.XI) + 1e-9
    for n_f in (8, 12, 16, 32):
        ratios = []
        for _ in range(100):
            S = np.asarray(pmsp.generate_instance(n_f, 0.5, [rng.randrange(10**9)])["S"], float)
            off = ~np.eye(n_f, dtype=bool)
            assert abs(S[off].mean() - 10.0) <= 1e-9, f"非对角均值应为 10，实为 {S[off].mean()}"
            assert np.all(np.diag(S) == 0), "对角元应为 0"
            assert S[off].min() > 0 and S[off].max() / S[off].min() <= bound, "极差比超过上界 2e^(0.15√3)"
            assert np.abs(S - S.T).max() > 0, "beta=0.5 时 S 应不对称"
        for _ in range(100):
            ent = [rng.randrange(10**9)]
            inst = pmsp.generate_instance(n_f, 0.5, ent)
            S = np.asarray(inst["S"], float)
            G = O.group_of(n_f)
            off = ~np.eye(n_f, dtype=bool)
            w = (G[:, None] == G[None, :]) & off
            ratios.append(S[off & ~w].mean() / S[w].mean())
        assert abs(np.mean(ratios) / 2.0 - 1) <= 0.02, f"N_F={n_f} 平均对比度 {np.mean(ratios):.4f}，应在 2 的 2% 以内"
        for _ in range(10):
            S = np.asarray(pmsp.generate_instance(n_f, 0.0, [rng.randrange(10**9)])["S"], float)
            off = ~np.eye(n_f, dtype=bool)
            assert np.allclose(S[off], 10.0, atol=1e-12), "beta=0 时非对角元应全为 10"


# ---------- 环境：手算用例 ----------

def hand_inst(case):
    if case == 1:
        jobs = [(5, 4, 1, 0), (10, 30, 2, 0), (4, 10, 2, 0), (6, 20, 1, 0), (5, 25, 1, 1)]
        mt, arr = [1, 2], [6.0]
    elif case == 2:
        jobs = [(10, 100, 1, 0), (5, 60, 2, 1)]
        mt, arr = [1], [50.0]
    else:
        jobs = [(10, 100, 1, 0), (5, 100, 1, 0), (3, 100, 2, 1), (4, 100, 1, 2)]
        mt, arr = [2], [5.0, 6.0]
    return {
        "n_f": 2, "beta": 0.5, "entropy": [0],
        "p": [float(j[0]) for j in jobs], "d": [float(j[1]) for j in jobs],
        "family": [j[2] for j in jobs], "batch": [j[3] for j in jobs],
        "arrival": arr, "machine_type": mt,
        "S": [[0.0, 4.0], [8.0, 0.0]], "slot": [3, 7], "R": [[0.0] * 16, [0.0] * 16],
    }


# 用例 1：快机 0、慢机 1，第 4 步族 1→2 换型 4（不乘 0.8），第 5 步族 2→1 换型 8
HAND = {
    1: dict(actions=[0, 0, 1, 0, 0], rewards=[0, 0, 1, -7, 0], completion=[4, 10, 8.8, 16, 23],
            machine=[0, 1, 0, 0, 1], setup=[0, 0, 0, 4, 8], TT=6),
    # 用例 2：第 1 步后候选为空、批次未到，机器时间推到 50 后放行；零延误加 100
    2: dict(actions=[0, 0], rewards=[0, 100], completion=[8, 58], machine=[0, 0], setup=[0, 4], TT=0),
    # 用例 3：第 1 步后机器时间 10 已越过两个到达时刻，每步至多放行一批
    3: dict(actions=[0, 0, 1, 0], rewards=[0, 1, 1, 100], completion=[10, 15, 19, 26], machine=[0, 0, 0, 0],
            setup=[0, 0, 0, 4], TT=0, jobs=[[1, 2], [2, 3], [2], []]),
}


@pytest.mark.parametrize("case", [1, 2, 3])
def test_hand_case(pmsp, case):
    h = HAND[case]
    env = pmsp.Env(hand_inst(case))
    env.reset()
    for t, a in enumerate(h["actions"]):
        obs, r, done, info = env.step(a)
        assert abs(r - h["rewards"][t]) < 1e-9, f"第 {t + 1} 步奖励 {r}，应为 {h['rewards'][t]}"
        assert abs(info["completion"] - h["completion"][t]) < 1e-9, f"第 {t + 1} 步完工时刻 {info['completion']}，应为 {h['completion'][t]}"
        assert int(info["machine"]) == h["machine"][t], f"第 {t + 1} 步机器应为 {h['machine'][t]}"
        assert abs(info["setup"] - h["setup"][t]) < 1e-9, f"第 {t + 1} 步换型时间 {info['setup']}，应为 {h['setup'][t]}"
        if "jobs" in h:
            assert [int(x) for x in obs["jobs"]] == h["jobs"][t], f"第 {t + 1} 步后候选工件应为 {h['jobs'][t]}（每步至多放行一批）"
    assert done, "所有工件派完后应结束"
    assert abs(env.total_tardiness - h["TT"]) < 1e-9


def test_hand_cases_agree_with_oracle():
    for case, h in HAND.items():
        s, steps = O.rollout(hand_inst(case), h["actions"])
        assert [r for r, _, _ in steps] == h["rewards"] and abs(s.total - h["TT"]) < 1e-9


# ---------- 环境：与原代码逐实例比对（beta=0） ----------

def test_original_code_regression(pmsp):
    gt = O.load_json(O.__file__.replace("oracle.py", "ground_truth/original_b0.json"))
    bad = []
    for g in gt:
        inst = O.generate_instance(g["n_f"], g["beta"], g["entropy"])
        env = pmsp.Env(inst)
        env.reset()
        for t, a in enumerate(g["actions"]):
            _, r, done, _ = env.step(a)
            if abs(r - g["rewards"][t]) > 1e-9:
                bad.append(f"实例 {g['entropy']} 第 {t + 1} 步奖励 {r}，原代码 {g['rewards'][t]}")
                break
        else:
            if not done or abs(env.total_tardiness - g["TT"]) > 1e-9:
                bad.append(f"实例 {g['entropy']} 总延误 {env.total_tardiness}，原代码 {g['TT']}")
    assert not bad, f"{len(bad)} 个实例与原代码不一致：{bad[:3]}"


# ---------- 环境：与参考判据逐步比对 ----------

def test_env_matches_oracle(pmsp, seeds):
    bad = []
    for seed in seeds:
        rng = random.Random(seed + 7)
        for k in range(24):
            n_f = (8, 12, 16, 32)[k % 4]
            inst = O.generate_instance(n_f, (0.0, 0.5)[k % 2], [seed, 7, k])
            ref = O.Sim(inst)
            env = pmsp.Env(inst)
            obs = env.reset()
            while not ref.done:
                want = ref.obs()
                got = {"jobs": [int(x) for x in obs["jobs"]], "tau": [float(x) for x in obs["tau"]],
                       "last": [int(x) for x in obs["last"]], "m": int(obs["m"])}
                if got["jobs"] != want["jobs"] or got["last"] != want["last"] or got["m"] != want["m"] \
                        or not np.allclose(got["tau"], want["tau"], atol=1e-9):
                    bad.append(f"实例 {inst['entropy']} 观测不一致：机器 {got['m']}/{want['m']}")
                    break
                a = rng.randrange(len(want["jobs"]))
                _, r0, d0, i0 = ref.step(a)
                obs, r, d, info = env.step(a)
                if abs(r - r0) > 1e-9 or bool(d) != d0 or int(info["job"]) != i0["job"] \
                        or abs(info["completion"] - i0["completion"]) > 1e-9 or abs(info["tardiness"] - i0["tardiness"]) > 1e-9:
                    bad.append(f"实例 {inst['entropy']} 派工 {i0['job']} 的结果不一致：奖励 {r}/{r0}，完工 {info['completion']}/{i0['completion']}")
                    break
            else:
                if abs(env.total_tardiness - ref.total) > 1e-9:
                    bad.append(f"实例 {inst['entropy']} 总延误 {env.total_tardiness}/{ref.total}")
    assert not bad, f"{len(bad)} 处不一致：{bad[:3]}"


def test_illegal_action(pmsp):
    inst = O.generate_instance(8, 0.5, [1])
    env = pmsp.Env(inst)
    obs = env.reset()
    with pytest.raises(ValueError):
        env.step(len(obs["jobs"]))
    with pytest.raises(ValueError):
        env.step(-1)


def test_reset_restores(pmsp):
    inst = O.generate_instance(12, 0.5, [2])
    env = pmsp.Env(inst)
    acts = O.random_actions(inst, random.Random(3))
    tts = []
    for _ in range(2):
        env.reset()
        for a in acts:
            env.step(a)
        tts.append(env.total_tardiness)
    assert abs(tts[0] - tts[1]) < 1e-9, "两次 reset 后同一动作序列的总延误不同"


# ---------- 数据集 ----------

@pytest.mark.parametrize("name", O.DATASETS)
def test_dataset_files(pmsp, root, name):
    p = root / "data" / f"{name}.json"
    assert p.exists(), f"缺少 data/{name}.json"
    data = json.load(open(p, encoding="utf-8"))
    spec = O.dataset_spec(name)
    assert len(data) == len(spec), f"{name} 应有 {len(spec)} 个实例，现在 {len(data)} 个"
    man = json.load(open(root / "data" / "manifest.json", encoding="utf-8"))[name]
    for k, ((n_f, beta, ent), inst, m) in enumerate(zip(spec, data, man)):
        b = same_inst(inst, O.generate_instance(n_f, beta, ent))
        assert not b, f"{name} 第 {k} 个实例与方案规定的种子 {ent} 生成结果不一致：{b}"
        assert list(m["entropy"]) == list(ent), f"{name} 第 {k} 个实例清单里的种子不对"
        assert m["fingerprint"] == O.fingerprint(inst), f"{name} 第 {k} 个实例清单里的指纹与实例内容不符"


def test_dataset_disjoint():
    fps = {}
    for name in O.DATASETS:
        for n_f, beta, ent in O.dataset_spec(name):
            fps.setdefault(O.fingerprint(O.generate_instance(n_f, beta, ent)), []).append(name)
    rng = random.Random(5)
    for s in (90001, 90002) + tuple(range(91001, 91009)):
        for e in rng.sample(range(24000), 200):
            fp = O.fingerprint(O.generate_instance(8, 0.5, [s, e]))
            assert fp not in fps, f"训练实例 {s},{e} 与 {fps[fp]} 重复"
    assert all(len(v) == 1 for v in fps.values()), "数据集之间有重复实例"
