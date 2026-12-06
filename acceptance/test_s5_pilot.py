"""阶段 5：试点训练结果。"""
import csv
import json
import math
import random

import pytest

import oracle as O

LOG_COLS = ["update", "episode", "actor_loss", "critic_loss", "adv_mean", "adv_std", "ratio_mean", "ratio_max",
            "lr", "grad_backbone", "grad_head", "grad_encoder", "param_norm"]
EP_COLS = ["episode", "TT", "n_setup", "score", "final_bonus"]
RUNS = [(a, s) for a in ("A1", "A3") for s in (90001, 90002)]


def read(p):
    assert p.exists(), f"缺少 {p.name}"
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def dev_curve(root, folder, arm, seed):
    rows = read(root / "results" / folder / f"dev_{arm}_{seed}.csv")
    return [(int(r["episode"]), float(r["D"])) for r in rows]


@pytest.mark.parametrize("run", RUNS)
def test_pilot_logs(root, run):
    arm, seed = run
    c = dev_curve(root, "pilot", arm, seed)
    assert [e for e, _ in c] == list(range(500, 24001, 500)), "dev 评估应在第 500、1000、…、24000 个 episode"
    assert all(math.isfinite(D) and D >= 0 for _, D in c), "dev 指标应为非负有限数"
    log = read(root / "results" / "pilot" / f"log_{arm}_{seed}.csv")
    assert log and set(LOG_COLS) <= set(log[0]), f"训练日志的列应包含 {LOG_COLS}"
    n_up = O.updates_after(24000)
    assert len(log) == n_up, f"24000 个 episode 共 {24000 * O.N_JOBS} 步，每 64 步更新一次，应有 {n_up} 行更新记录，现在 {len(log)} 行"
    for u, r in enumerate(log, start=1):
        if int(r["update"]) != u or int(r["episode"]) != O.episode_of_update(u):
            raise AssertionError(f"第 {u} 行更新记录的 update/episode 为 {r['update']}/{r['episode']}，应为 {u}/{O.episode_of_update(u)}")
    for r in log:
        for k in LOG_COLS:
            assert math.isfinite(float(r[k])), f"训练日志第 {r['update']} 次更新的 {k} 不是有限数"
    eps = read(root / "results" / "pilot" / f"episodes_{arm}_{seed}.csv")
    assert len(eps) == 24000 and set(EP_COLS) <= set(eps[0]), f"episode 记录应有 24000 行，列包含 {EP_COLS}"
    assert [int(r["episode"]) for r in eps] == list(range(1, 24001)), "episode 记录应为第 1 到第 24000 个 episode"
    assert all(float(r["TT"]) >= 0 for r in eps)


def test_pilot_verdict_file(root):
    cs = {run: dev_curve(root, "pilot", *run) for run in RUNS}
    want = O.pilot_verdict(cs)
    got = json.load(open(root / "results" / "pilot" / "verdict.json", encoding="utf-8"))
    assert bool(got["stable"]) == want["stable"] and got["E"] == want["E"], \
        f"verdict.json 为 stable={got['stable']} E={got['E']}，按方案应为 stable={want['stable']} E={want['E']}"


def same_params(a, b):
    import torch
    pa = list(a.actor.parameters()) + list(a.critic.parameters())
    pb = list(b.actor.parameters()) + list(b.critic.parameters())
    return len(pa) == len(pb) and all(torch.equal(x, y) for x, y in zip(pa, pb))


def ckpt(pmsp, root, folder, arm, seed, tag):
    p = root / "checkpoints" / folder / f"{arm}_{seed}_{tag}.pt"
    assert p.exists(), f"缺少 checkpoints/{folder}/{p.name}"
    return pmsp.load_agent(str(p))


def check_meta(agent, arm, seed, ep):
    m = agent.meta
    want = {"arm": arm, "seed": seed, "episode": ep, "updates": O.updates_after(ep)}
    got = {k: m.get(k) for k in want}
    assert got == want, f"checkpoint 记录的 {got} 与 {want} 不符"


def dev_D(pmsp, agent):
    insts = [O.generate_instance(n, b, e) for n, b, e in O.dataset_spec("dev_main")]
    tt, acts = pmsp.evaluate(agent, insts, return_actions=True)
    for inst, a, t in zip(insts, acts, tt):
        s, _ = O.rollout(inst, [int(x) for x in a])
        assert abs(s.total - t) < 1e-6, "评估总延误与按动作序列重算的不一致"
    return sum(tt)


@pytest.mark.parametrize("run", RUNS)
def test_pilot_checkpoints(pmsp, root, seeds, run):
    pytest.importorskip("torch", reason="需要 torch")
    arm, seed = run
    c = dev_curve(root, "pilot", arm, seed)
    a0 = ckpt(pmsp, root, "pilot", arm, seed, "ep0")
    check_meta(a0, arm, seed, 0)
    assert same_params(a0, pmsp.make_agent(arm, seed)), "第 0 个 episode 的 checkpoint 与 make_agent(arm, seed) 的初始参数不同"
    rng = random.Random(seeds[1] + seed)
    eps = sorted(rng.sample([e for e, _ in c], 3))
    prev = a0
    for ep in eps:
        a = ckpt(pmsp, root, "pilot", arm, seed, f"ep{ep}")
        check_meta(a, arm, seed, ep)
        assert not same_params(a, prev), f"第 {ep} 个 episode 的 checkpoint 与前一个抽查点参数相同"
        prev = a


def test_pilot_dev_reproduces(pmsp, root, seeds):
    pytest.importorskip("torch", reason="需要 torch")
    rng = random.Random(seeds[1])
    for arm, seed in rng.sample(RUNS, 2):
        c = dev_curve(root, "pilot", arm, seed)
        best = O.select_checkpoint(c)
        for ep in sorted({best, *rng.sample([e for e, _ in c], 2)}):
            D = dict(c)[ep]
            got = dev_D(pmsp, ckpt(pmsp, root, "pilot", arm, seed, f"ep{ep}"))
            assert abs(got - D) <= 1e-6 * max(1.0, D), f"{arm}_{seed} 第 {ep} 个 episode 的 checkpoint 在 dev 上重算为 {got:.4f}，记录为 {D}"
