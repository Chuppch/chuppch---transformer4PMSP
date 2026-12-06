"""阶段 4：PPO 训练链路、checkpoint 选择与试点判定。"""
import random
import tempfile
from pathlib import Path

import numpy as np
import pytest

import oracle as O

TRAIN = {"lr": 1e-4, "gamma": 0.99, "gae_lambda": 0.98, "clip": 0.2, "update_every": 64, "epochs": 4,
         "eval_every": 500, "pilot_episodes": 24000, "pilot_arms": ["A1", "A3"],
         "pilot_seeds": [90001, 90002], "formal_seeds": [91001, 91002, 91003, 91004, 91005, 91006, 91007, 91008]}


def test_train_config(pmsp):
    c = dict(pmsp.TRAIN_CONFIG)
    for k, v in TRAIN.items():
        assert k in c, f"TRAIN_CONFIG 缺少 {k}"
        got = list(c[k]) if isinstance(v, list) else c[k]
        assert got == v, f"TRAIN_CONFIG[{k}] 为 {c[k]}，应为 {v}"


# ---------- 优势计算 ----------

def traj(rng, T):
    r = [rng.uniform(-20, 2) for _ in range(T)]
    v = [rng.uniform(-50, 5) for _ in range(T)]
    d = [rng.random() < 0.15 for _ in range(T)]
    return r, v, d, rng.uniform(-50, 5)


def test_gae_hand_case(pmsp):
    r = [1.0, -2.0, 0.5, 3.0, -1.0, 0.0, 2.0, -4.0]
    v = [0.5, -1.0, 2.0, 1.0, 0.0, -0.5, 1.5, -2.0]
    d = [False, False, True, False, False, False, False, False]
    adv, ret = pmsp.compute_gae(r, v, d, 3.0, 0.99, 0.98)
    a0, g0 = O.gae(r, v, d, 3.0, 0.99, 0.98)
    assert np.allclose(adv, a0, atol=1e-6) and np.allclose(ret, g0, atol=1e-6), \
        f"优势 {np.round(adv, 4).tolist()}，应为 {np.round(a0, 4).tolist()}"


def test_gae_random(pmsp, seeds):
    rng = random.Random(seeds[1] + 8)
    for _ in range(300):
        r, v, d, vl = traj(rng, rng.randrange(1, 80))
        if rng.random() < 0.3:
            d[-1] = True
        adv, ret = pmsp.compute_gae(r, v, d, vl, 0.99, 0.98)
        a0, g0 = O.gae(r, v, d, vl, 0.99, 0.98)
        assert np.allclose(adv, a0, atol=1e-6) and np.allclose(ret, g0, atol=1e-6), \
            f"长度 {len(r)} 的轨迹优势不一致；终止位置 {[i for i, x in enumerate(d) if x]}"


# ---------- checkpoint 选择与试点判定 ----------

def curve(rng, kind, n=48):
    D, x = [], rng.uniform(800, 1500)
    for k in range(n):
        x = max(5.0, x * rng.uniform(0.9, 1.02))
        D.append(round(x, 1))
    if kind == "collapse":
        k = rng.randrange(4, n)
        D[k] = D[k] * rng.uniform(5, 50)
    if kind == "drift":
        for k in range(n // 2, n):
            D[k] = D[k] * (1 + 0.1 * (k - n // 2))
    if kind == "late":
        for k in range(24, n):
            D[k] = D[k] * 0.5
    if kind in ("slight", "plateau"):
        early = min(D[:24])
        f = rng.uniform(0.955, 0.995) if kind == "slight" else rng.uniform(1.0, 1.05)
        for k in range(24, n):
            D[k] = max(D[k], early * f)
        D[rng.randrange(24, n)] = early * f
    if kind == "tie":
        D[rng.randrange(n)] = min(D)
    return [(500 * (k + 1), D[k]) for k in range(n)]


def test_select_checkpoint(pmsp, seeds):
    rng = random.Random(seeds[1] + 9)
    for _ in range(200):
        c = curve(rng, rng.choice(["ok", "tie", "collapse"]))
        assert int(pmsp.select_checkpoint(c)) == O.select_checkpoint(c), "checkpoint 应取 D 最小者，相同时取较早的"


def test_pilot_horizon(pmsp, seeds):
    """四次试点都稳定时，按 12000 前后的最优值确定回合数。"""
    rng = random.Random(seeds[1] + 12)
    n_stable = 0
    for _ in range(300):
        base = curve(rng, "ok")
        cs = {}
        for arm in ("A1", "A3"):
            for s in (90001, 90002):
                c = curve(rng, rng.choice(["slight", "plateau", "late"]))
                cs[(arm, s)] = c
        want = O.pilot_verdict(cs)
        got = pmsp.pilot_verdict(cs)
        n_stable += want["stable"]
        assert bool(got["stable"]) == want["stable"] and got["E"] == want["E"], \
            f"判定为 stable={got['stable']} E={got['E']}，应为 stable={want['stable']} E={want['E']}"
    assert n_stable >= 30


def test_pilot_zero_boundary(pmsp):
    """dev 总延误为 0 或接近 0 时，按 max(D, 1) 比较。"""
    flat0 = [(500 * (k + 1), 0.0) for k in range(48)]
    cs = {(a, s): list(flat0) for a in ("A1", "A3") for s in (90001, 90002)}
    for case, want in ((cs, (True, 12000)),):
        got = pmsp.pilot_verdict(case)
        assert (bool(got["stable"]), got["E"]) == want, f"四次试点 dev 全为 0 时应判稳定、E=12000，现在 {got}"
    cs2 = {k: list(v) for k, v in cs.items()}
    cs2[("A1", 90001)][30] = (cs2[("A1", 90001)][30][0], 2.5)
    want = O.pilot_verdict(cs2)
    got = pmsp.pilot_verdict(cs2)
    assert bool(got["stable"]) == want["stable"] and got["E"] == want["E"], f"最优为 0、某次为 2.5 时应为 {want['stable']}"
    cs3 = {k: list(v) for k, v in cs.items()}
    cs3[("A3", 90002)][40] = (cs3[("A3", 90002)][40][0], 3.5)
    assert bool(pmsp.pilot_verdict(cs3)["stable"]) == O.pilot_verdict(cs3)["stable"] is False


def test_pilot_verdict(pmsp, seeds):
    rng = random.Random(seeds[1] + 10)
    for _ in range(300):
        cs = {}
        for arm in ("A1", "A3"):
            for s in (90001, 90002):
                cs[(arm, s)] = curve(rng, rng.choice(["ok", "ok", "ok", "collapse", "drift", "late"]))
        want = O.pilot_verdict(cs)
        got = pmsp.pilot_verdict(cs)
        assert bool(got["stable"]) == want["stable"] and got["E"] == want["E"], \
            f"判定为 stable={got['stable']} E={got['E']}，应为 stable={want['stable']} E={want['E']}"


# ---------- 训练链路（需要 torch） ----------

def need_torch():
    return pytest.importorskip("torch", reason="需要 torch")


@pytest.mark.parametrize("arm", O.ARMS)
def test_collect_and_ratio(pmsp, seeds, arm):
    need_torch()
    agent = pmsp.make_agent(arm, seed=3)
    inst = O.generate_instance(8, 0.5, [seeds[1], 11])
    b = pmsp.collect(agent, inst, 64, seed=seeds[1])
    for k in ("insts", "obs", "actions", "logp", "rewards", "dones", "values", "v_last"):
        assert k in b, f"collect 返回缺少 {k}"
    assert len(b["actions"]) == 64
    s = O.Sim(inst)
    for t, a in enumerate(b["actions"]):
        assert [int(x) for x in b["obs"][t]["jobs"]] == s.obs()["jobs"], f"第 {t + 1} 步保存的观测与环境不一致"
        _, r, done, _ = s.step(int(a))
        assert abs(b["rewards"][t] - r) < 1e-9 and bool(b["dones"][t]) == done, f"第 {t + 1} 步奖励或终止标志不对"
    assert all(x is inst or x == inst for x in b["insts"]), "insts 应逐步记录每一步所属的实例"
    lp = np.asarray(pmsp.batch_logp(agent, b), dtype=float)
    ratio = np.exp(lp - np.asarray(b["logp"], dtype=float))
    assert np.abs(ratio - 1).max() <= 1e-5, f"未更新时重算的概率比最大偏离 {np.abs(ratio - 1).max():.3g}，采样与更新的输入不一致"


@pytest.mark.parametrize("arm", O.ARMS)
def test_update_moves_parameters(pmsp, seeds, arm):
    torch = need_torch()
    agent = pmsp.make_agent(arm, seed=4)
    inst = O.generate_instance(8, 0.5, [seeds[1], 12])
    b = pmsp.collect(agent, inst, 64, seed=seeds[1])
    parts = {"actor": agent.actor, "critic": agent.critic}
    if arm == "A3":
        parts.update({"actor.encoder": agent.actor.encoder, "critic.encoder": agent.critic.encoder})
    before = {k: [p.detach().clone() for p in m.parameters()] for k, m in parts.items()}
    pmsp.ppo_update(agent, b)
    for k, m in parts.items():
        after = list(m.parameters())
        assert after, f"{k} 没有参数"
        assert any(not torch.equal(x, y) for x, y in zip(before[k], after)), f"一次更新后 {k} 的参数没有变化"


def test_evaluate_deterministic(pmsp):
    need_torch()
    agent = pmsp.make_agent("A3", seed=5)
    insts = [O.generate_instance(n, b, e) for n, b, e in O.dataset_spec("dev_main")[:3]]
    tt1, acts = pmsp.evaluate(agent, insts, return_actions=True)
    tt2 = pmsp.evaluate(agent, insts)
    assert list(map(float, tt1)) == list(map(float, tt2)), "同一模型两次评估结果不同"
    for inst, a, t in zip(insts, acts, tt1):
        s, _ = O.rollout(inst, [int(x) for x in a])
        assert s.done and abs(s.total - t) < 1e-6, "评估报告的总延误与按其动作序列重算的不一致"
    with tempfile.TemporaryDirectory() as d:
        p = str(Path(d) / "a.pt")
        pmsp.save_agent(agent, p)
        tt3 = pmsp.evaluate(pmsp.load_agent(p), insts)
    assert list(map(float, tt1)) == list(map(float, tt3)), "保存再加载后评估结果改变"


# ---------- 一次更新的轮数与损失函数（需要 torch） ----------

def _t_lin(x, L):
    y = x @ L.weight.t()
    return y + L.bias if L.bias is not None else y


def _t_mlp(x, seq):
    torch = need_torch()
    return _t_lin(torch.relu(_t_lin(x, seq[0])), seq[2])


def _t_block(x, blk):
    torch = need_torch()
    q, k, v = _t_mlp(x, blk.q_linear), _t_mlp(x, blk.k_linear), _t_mlp(x, blk.v_linear)
    L, emb = q.shape
    qh, kh, vh = q.reshape(L, 2, emb // 2), k.reshape(L, 2, emb // 2), v.reshape(L, 2, emb // 2)
    a = torch.softmax(torch.einsum("qhd,khd->hqk", qh, kh) / emb ** 0.5, dim=-1)
    att = torch.einsum("hql,lhd->qhd", a, vh).reshape(L, emb)
    x1 = torch.nn.functional.layer_norm(att + q, (emb,), blk.norm1.weight, blk.norm1.bias, blk.norm1.eps)
    return torch.nn.functional.layer_norm(x1 + _t_mlp(x1, blk.feed_forward), (emb,), blk.norm2.weight, blk.norm2.bias, blk.norm2.eps)


def _t_encoder(enc, A, c, R):
    torch = need_torch()
    n = A.shape[0]
    off = ~torch.eye(n, dtype=torch.bool)
    a = A[off].reshape(n, n - 1)
    at = A.t()[off].reshape(n, n - 1)
    phi = torch.stack([a.mean(1), at.mean(1), a.std(1, unbiased=False), at.std(1, unbiased=False)], 1)
    ind = torch.zeros((n, 1), dtype=torch.float64)
    if c:
        ind[c - 1] = 1.0
    h = torch.cat([R, ind, phi], 1)
    edge = torch.stack([A, A.t()], -1)
    for L in (enc.layer1, enc.layer2):
        hg = h.unsqueeze(0).expand(n, n, h.shape[1])
        hf = h.unsqueeze(1).expand(n, n, h.shape[1])
        msg = torch.cat([hg, edge], -1) @ L.W_msg.weight.t()
        lg = (torch.cat([hf, hg, edge], -1) @ L.w_att.weight.t())[..., 0]
        lg = torch.nn.functional.leaky_relu(lg, 0.01).masked_fill(~off, float("-inf"))
        h = torch.relu((torch.softmax(lg, 1).unsqueeze(-1) * msg).sum(1) + h @ L.W_self.weight.t())
    return h


def _t_input(net, inst, obs, arm):
    torch = need_torch()
    rows = torch.tensor(O.state_rows(inst, obs, arm), dtype=torch.float32)
    if arm != "A3":
        return rows
    A = torch.tensor(np.asarray(inst["S"]) / O.SBAR, dtype=torch.float64)
    e = _t_encoder(net.encoder, A, obs["last"][obs["m"]], torch.tensor(inst["R"], dtype=torch.float64))
    fam = [inst["family"][j] for j in obs["jobs"]] + list(obs["last"])
    E = torch.stack([e[f - 1] if f else torch.zeros(e.shape[1], dtype=torch.float64) for f in fam])
    return torch.cat([rows, E.float()], 1)


def _ref_losses(agent, arm, b):
    torch = need_torch()
    adv, ret = O.gae(list(b["rewards"]), [float(v) for v in b["values"]], [bool(d) for d in b["dones"]],
                     float(b["v_last"]), 0.99, 0.98)
    adv, ret = torch.tensor(adv, dtype=torch.float32), torch.tensor(ret, dtype=torch.float32)
    lps, vs = [], []
    for inst, obs, a in zip(b["insts"], b["obs"], b["actions"]):
        x = _t_block(_t_block(_t_input(agent.actor, inst, obs, arm), agent.actor.attention), agent.actor.attention_2)
        lps.append(torch.log_softmax(_t_mlp(x, agent.actor.fc_out)[: len(obs["jobs"]), 0], 0)[int(a)])
        y = _t_block(_t_block(_t_input(agent.critic, inst, obs, arm), agent.critic.attention), agent.critic.attention_2)
        vs.append(_t_mlp(y.sum(0, keepdim=True), agent.critic.fc_out)[0, 0])
    ratio = torch.exp(torch.stack(lps) - torch.tensor(np.asarray(b["logp"], float), dtype=torch.float32))
    actor_loss = -torch.min(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
    critic_loss = ((ret - torch.stack(vs)) ** 2).mean()
    return actor_loss, critic_loss


@pytest.mark.parametrize("arm", ["A2", "A3"])
def test_ppo_update_reference(pmsp, seeds, arm):
    """一次更新：Actor、Critic 优化器各 4 步；第 1 步的梯度与方案第五部分损失的梯度一致（概率比偏离 1，裁剪生效）。"""
    torch = need_torch()
    import copy
    agent = pmsp.make_agent(arm, seed=6)
    inst = O.generate_instance(8, 0.5, [seeds[1], 14])
    b = pmsp.collect(agent, inst, 64, seed=seeds[1])
    b = dict(b)
    b["logp"] = [float(x) + (0.4 if t % 2 == 0 else -0.4) for t, x in enumerate(b["logp"])]
    ref = copy.deepcopy(agent)
    a_loss, c_loss = _ref_losses(ref, arm, b)
    ga = dict(zip([n for n, _ in ref.actor.named_parameters()], torch.autograd.grad(a_loss, list(ref.actor.parameters()), allow_unused=True)))
    gc = dict(zip([n for n, _ in ref.critic.named_parameters()], torch.autograd.grad(c_loss, list(ref.critic.parameters()), allow_unused=True)))

    seen = {"actor": [], "critic": []}
    for name, opt, net in (("actor", agent.optimizer_actor, agent.actor), ("critic", agent.optimizer_critic, agent.critic)):
        orig = opt.step

        def step(*a, _orig=orig, _name=name, _net=net, **k):
            seen[_name].append({n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in _net.named_parameters()})
            return _orig(*a, **k)
        opt.step = step
    pmsp.ppo_update(agent, b)
    assert len(seen["actor"]) == 4 and len(seen["critic"]) == 4, \
        f"一次更新中 Actor 优化器走了 {len(seen['actor'])} 步、Critic 走了 {len(seen['critic'])} 步，按方案各应为 4 步"
    for name, want in (("actor", ga), ("critic", gc)):
        pairs = []
        for n, g in want.items():
            got = seen[name][0][n]
            if g is None and got is None:
                continue
            g = torch.zeros_like(got) if g is None else g.to(got.dtype if got is not None else g.dtype)
            got = torch.zeros_like(g) if got is None else got
            pairs.append((n, got.double(), g.double()))
        G = max(float(g.abs().max()) for _, _, g in pairs)
        assert G > 0, f"{name} 方案损失的梯度全为 0，检查测试数据"
        for n, got, g in pairs:
            d = float((got - g).abs().max())
            tol = 1e-3 * float(g.abs().max()) + 1e-4 * G
            assert d <= tol, f"{name} 参数 {n} 第 1 步梯度与方案损失的梯度不一致（最大差 {d:.3g}，容差 {tol:.3g}，全网梯度量级 {G:.3g}）"


def test_sampler_continuity(pmsp):
    """训练采样：每 64 步更新一次，更新后在原 episode 的当前状态继续；episode 结束后换下一个训练实例。"""
    need_torch()
    seed = 90001
    agent = pmsp.make_agent("A2", seed=11)
    sm = pmsp.Sampler(agent, seed)
    ep = 1
    sim = O.Sim(O.generate_instance(8, 0.5, [seed, ep]))
    step = 0
    for k in range(3):
        b = sm.next_batch(64)
        for key in ("insts", "obs", "actions", "logp", "rewards", "dones", "values", "v_last"):
            assert key in b, f"next_batch 返回缺少 {key}"
        for t in range(64):
            step += 1
            o, want = b["obs"][t], sim.obs()
            assert [int(x) for x in o["jobs"]] == want["jobs"] and [int(x) for x in o["last"]] == want["last"] \
                and int(o["m"]) == want["m"] and np.allclose([float(x) for x in o["tau"]], want["tau"], atol=1e-9), \
                f"第 {step} 步的观测不是连续轨迹上的状态（第 {k + 1} 批第 {t + 1} 步，当前应为第 {ep} 个 episode）"
            assert O.fingerprint(b["insts"][t]) == O.fingerprint(sim.inst), f"第 {step} 步记录的实例不是第 {ep} 个训练实例"
            _, r, done, _ = sim.step(int(b["actions"][t]))
            assert abs(b["rewards"][t] - r) < 1e-9 and bool(b["dones"][t]) == done, f"第 {step} 步奖励或终止标志不对"
            if done:
                ep += 1
                sim = O.Sim(O.generate_instance(8, 0.5, [seed, ep]))
        if not b["dones"][-1]:
            v = float(pmsp.value(agent, sim.inst, sim.obs()))
            assert abs(float(b["v_last"]) - v) <= 1e-5 * (1 + abs(v)), f"第 {k + 1} 批的 v_last 应为段末下一状态的价值 {v:.6g}"
        pmsp.ppo_update(agent, b)
    assert ep == 2 and step == 192, "三批共 192 步应覆盖第 1 个 episode 的 130 步和第 2 个 episode 的前 62 步"


def test_evaluate_is_greedy(pmsp, seeds):
    """评估的每一步动作等于当时 policy_probs 的最大者，相同时取位置最小者。"""
    need_torch()
    agent = pmsp.make_agent("A3", seed=10)
    inst = O.generate_instance(12, 0.5, [seeds[1], 15])
    _, acts = pmsp.evaluate(agent, [inst], return_actions=True)
    s = O.Sim(inst)
    for t, a in enumerate(acts[0]):
        p = np.asarray(pmsp.policy_probs(agent, inst, s.obs()), dtype=float)
        want = int(np.flatnonzero(p >= p.max() - 1e-12)[0])
        assert int(a) == want, f"第 {t + 1} 步评估选了位置 {a}，按贪心应为 {want}"
        s.step(int(a))
    assert s.done
