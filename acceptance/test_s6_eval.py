"""阶段 6：正式训练与测试。"""
import csv
import json
import math
import random

import pytest

import oracle as O

SEEDS = [91001, 91002, 91003, 91004, 91005, 91006, 91007, 91008]


def read(p):
    assert p.exists(), f"缺少 {p.name}"
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def verdict(root):
    v = json.load(open(root / "results" / "pilot" / "verdict.json", encoding="utf-8"))
    assert v["stable"] and v["E"] in (12000, 24000), "试点未判定为稳定，不应进入正式训练"
    return v["E"]


def test_formal_dev_and_selection(root):
    E = verdict(root)
    sel = {(r["arm"], int(r["seed"])): (int(r["episode"]), float(r["D"])) for r in read(root / "results" / "formal" / "selected.csv")}
    for arm in O.ARMS:
        for s in SEEDS:
            rows = read(root / "results" / "formal" / f"dev_{arm}_{s}.csv")
            c = [(int(r["episode"]), float(r["D"])) for r in rows]
            assert [e for e, _ in c] == list(range(500, E + 1, 500)), f"{arm}_{s} 的 dev 评估点不对，应到第 {E} 个 episode"
            ep = O.select_checkpoint(c)
            assert sel.get((arm, s), (None,))[0] == ep, f"{arm}_{s} 选中的 checkpoint 应为第 {ep} 个 episode"
            assert (root / "checkpoints" / "formal" / f"{arm}_{s}_best.pt").exists(), f"缺少 {arm}_{s}_best.pt"


def holdout(root):
    rows = read(root / "results" / "holdout_tt.csv")
    want = {(a, s, "holdout_main", n, i) for a in O.ARMS for s in SEEDS for n in (8, 12, 16, 32) for i in range(30)}
    want |= {(a, s, "anchor_b0", 8, i) for a in O.ARMS for s in SEEDS for i in range(30)}
    got = {}
    for r in rows:
        k = (r["arm"], int(r["seed"]), r["set"], int(r["n_f"]), int(r["index"]))
        assert k not in got, f"holdout_tt.csv 有重复行 {k}"
        got[k] = float(r["TT"])
    assert set(got) == want, f"holdout_tt.csv 缺 {len(want - set(got))} 行，多 {len(set(got) - want)} 行"
    assert all(math.isfinite(v) and v >= 0 for v in got.values()), "总延误应为非负有限数"
    return rows, got


def test_holdout_complete_and_table(root):
    rows, _ = holdout(root)
    (root / "results" / "eval_table.md").write_text(O.eval_table(rows, SEEDS), encoding="utf-8")


def test_formal_checkpoints(pmsp, root, seeds):
    pytest.importorskip("torch", reason="需要 torch")
    from test_s5_pilot import ckpt, check_meta, same_params, dev_D
    sel = {(r["arm"], int(r["seed"])): (int(r["episode"]), float(r["D"])) for r in read(root / "results" / "formal" / "selected.csv")}
    for arm in O.ARMS:
        for s in SEEDS:
            a0 = ckpt(pmsp, root, "formal", arm, s, "ep0")
            check_meta(a0, arm, s, 0)
            assert same_params(a0, pmsp.make_agent(arm, s)), f"{arm}_{s} 的初始 checkpoint 与 make_agent 的初始参数不同"
            check_meta(ckpt(pmsp, root, "formal", arm, s, "best"), arm, s, sel[(arm, s)][0])
    rng = random.Random(seeds[1])
    for arm, s in rng.sample([(a, s) for a in O.ARMS for s in SEEDS], 2):
        ep, D = sel[(arm, s)]
        got = dev_D(pmsp, ckpt(pmsp, root, "formal", arm, s, "best"))
        assert abs(got - D) <= 1e-6 * max(1.0, D), f"{arm}_{s} 选中的 checkpoint 在 dev 上重算为 {got:.4f}，记录为 {D}"


def test_holdout_spot_check(pmsp, root, seeds):
    """每次正式训练抽 2 个测试实例重算。"""
    pytest.importorskip("torch", reason="需要 torch")
    _, got = holdout(root)
    rng = random.Random(seeds[1])
    spec = {"holdout_main": O.dataset_spec("holdout_main"), "anchor_b0": O.dataset_spec("anchor_b0")}
    for arm in O.ARMS:
        for s in SEEDS:
            agent = pmsp.load_agent(str(root / "checkpoints" / "formal" / f"{arm}_{s}_best.pt"))
            picks = [(st, rng.randrange(len(spec[st]))) for st in ("holdout_main", rng.choice(list(spec)))]
            insts = [O.generate_instance(*spec[st][k]) for st, k in picks]
            tt, acts = pmsp.evaluate(agent, insts, return_actions=True)
            for (st, k), inst, t, a in zip(picks, insts, tt, acts):
                n_f, beta, ent = spec[st][k]
                sim, _ = O.rollout(inst, [int(x) for x in a])
                rec = got[(arm, s, st, n_f, ent[-1])]
                assert abs(sim.total - t) < 1e-6 and abs(t - rec) <= 1e-6 * max(1.0, rec), \
                    f"{arm}_{s} 在 {st} N_F={n_f} 第 {ent[-1]} 个实例上重算为 {t:.4f}，记录为 {rec}"
