"""阶段 3：族关系编码器与策略网络。需要 torch。"""
import random

import numpy as np
import pytest

import oracle as O
from conftest import write_diag

torch = pytest.importorskip("torch", reason="需要 torch")

MODEL = {"heads": 2, "blocks": 2, "dim": 128, "encoder_dim": 64, "encoder_layers": 2, "identity_dim": 16}


def enc_out(enc, inst, c, R=None):
    A = torch.tensor(np.asarray(inst["S"]) / O.SBAR, dtype=torch.float64)
    R = torch.tensor(np.asarray(inst["R"] if R is None else R), dtype=torch.float64)
    with torch.no_grad():
        e = enc(A, c, R)
    assert e.dtype == torch.float64, "编码器按方案用 float64 计算"
    return e.detach().cpu().numpy()


def probs(pmsp, agent, inst, obs):
    p = np.asarray(pmsp.policy_probs(agent, inst, obs), dtype=float)
    return p


def test_config_and_width(pmsp):
    assert dict(pmsp.MODEL_CONFIG) == MODEL, f"MODEL_CONFIG 应为 {MODEL}"
    for arm in O.ARMS:
        assert pmsp.input_width(arm) == O.NET_WIDTH[arm], f"{arm} 输入宽度应为 {O.NET_WIDTH[arm]}"


def test_forward_all_family_counts(pmsp, seeds):
    rng = random.Random(seeds[1] + 3)
    for arm in O.ARMS:
        agent = pmsp.make_agent(arm, seed=0)
        shape0 = {n: tuple(p.shape) for n, p in list(agent.actor.named_parameters()) + list(agent.critic.named_parameters())}
        for n_f in (8, 12, 16, 32):
            inst = O.generate_instance(n_f, 0.5, [seeds[1], n_f])
            obs = O.random_state(inst, rng).obs()
            p = probs(pmsp, agent, inst, obs)
            assert p.shape == (len(obs["jobs"]),), f"{arm} N_F={n_f} 概率长度应等于候选工件数"
            assert np.all(np.isfinite(p)) and np.all(p >= 0) and abs(p.sum() - 1) < 1e-5, f"{arm} N_F={n_f} 概率不合法"
            v = float(pmsp.value(agent, inst, obs))
            assert np.isfinite(v), f"{arm} N_F={n_f} 价值不是有限数"
        shape1 = {n: tuple(p.shape) for n, p in list(agent.actor.named_parameters()) + list(agent.critic.named_parameters())}
        assert shape0 == shape1, f"{arm} 前向后参数名或形状改变"


def test_encoder_structure(pmsp):
    enc = pmsp.FamilyEncoder()
    shapes = sorted(tuple(p.shape) for p in enc.parameters())
    want = sorted([(64, 23), (1, 44), (64, 21), (64, 66), (1, 130), (64, 64)])
    assert shapes == want, f"编码器参数形状为 {shapes}，按方案第四部分第 3 条应为 {want}（两层各 W_msg、w_att、W_self，无偏置）"


def test_encoder_reference_values(pmsp):
    """把学生编码器的参数装进参考公式，输出应逐元素相同。"""
    enc = pmsp.FamilyEncoder()
    layers = [enc.layer1, enc.layer2]
    inst = O.generate_instance(12, 0.5, [99])
    A = np.asarray(inst["S"]) / O.SBAR
    R = np.asarray(inst["R"])
    c = 5
    n = A.shape[0]
    off = ~np.eye(n, dtype=bool)
    a = A[off].reshape(n, n - 1)
    at = A.T[off].reshape(n, n - 1)
    phi = np.stack([a.mean(1), at.mean(1), a.std(1), at.std(1)], 1)
    ind = np.zeros((n, 1))
    ind[c - 1] = 1
    h = np.hstack([R, ind, phi])
    edge = np.stack([A, A.T], -1)
    for L in layers:
        Wm = L.W_msg.weight.detach().double().numpy()
        wa = L.w_att.weight.detach().double().numpy()
        Ws = L.W_self.weight.detach().double().numpy()
        hg = np.broadcast_to(h[None], (n, n, h.shape[1]))
        hf = np.broadcast_to(h[:, None], (n, n, h.shape[1]))
        msg = np.concatenate([hg, edge], -1) @ Wm.T
        lg = (np.concatenate([hf, hg, edge], -1) @ wa.T)[..., 0]
        lg = np.where(lg > 0, lg, 0.01 * lg)
        lg[~off] = -np.inf
        al = np.exp(lg - lg.max(1, keepdims=True))
        al /= al.sum(1, keepdims=True)
        h = np.maximum((al[..., None] * msg).sum(1) + h @ Ws.T, 0)
    got = enc_out(enc, inst, c)
    assert np.abs(got - h).max() <= 1e-9, f"编码器输出与方案公式不一致，最大差 {np.abs(got - h).max():.3g}"


def test_encoder_equivariance(pmsp, seeds):
    torch.manual_seed(0)
    enc = pmsp.FamilyEncoder()
    rng = random.Random(seeds[1] + 4)
    worst = 0.0
    for n_f in (8, 12, 16, 32):
        for k in range(5):
            inst = O.generate_instance(n_f, 0.5, [seeds[1], 4, n_f, k])
            sigma = list(range(1, n_f + 1))
            rng.shuffle(sigma)
            c = rng.randrange(0, n_f + 1)
            e = enc_out(enc, inst, c)
            e2 = enc_out(enc, O.relabel(inst, sigma), sigma[c - 1] if c else 0)
            assert e.shape == (n_f, 64), f"编码器输出形状应为 ({n_f}, 64)"
            worst = max(worst, max(np.abs(e2[sigma[f] - 1] - e[f]).max() for f in range(n_f)))
    assert worst <= 1e-9, f"重编号后编码器输出不对应，最大差 {worst:.3g}"


def test_policy_relabel(pmsp, seeds, root):
    rng = random.Random(seeds[1] + 5)
    lines = ["| 档 | 动作概率最大差 | 价值最大差 |", "|---|---|---|"]
    fail = []
    for arm in O.ARMS:
        agent = pmsp.make_agent(arm, seed=1)
        dp = dv = 0.0
        for k in range(12):
            n_f = (8, 12, 16, 32)[k % 4]
            inst = O.generate_instance(n_f, 0.5, [seeds[1], 5, k])
            obs = O.random_state(inst, rng).obs()
            sigma = list(range(1, n_f + 1))
            rng.shuffle(sigma)
            i2, o2 = O.relabel(inst, sigma), O.relabel_obs(obs, sigma)
            dp = max(dp, np.abs(probs(pmsp, agent, inst, obs) - probs(pmsp, agent, i2, o2)).max())
            dv = max(dv, abs(float(pmsp.value(agent, inst, obs)) - float(pmsp.value(agent, i2, o2))))
        lines.append(f"| {arm} | {dp:.3g} | {dv:.3g} |")
        if arm != "A0" and (dp > 1e-5 or dv > 1e-4):
            fail.append(f"{arm} 概率差 {dp:.3g}，价值差 {dv:.3g}")
    write_diag(root, "重编号敏感性（A0 只报告）", lines)
    assert not fail, "重编号后输出改变：" + "；".join(fail)


def test_relabel_negative_control(pmsp, seeds):
    agent = pmsp.make_agent("A3", seed=2)
    inst = O.generate_instance(8, 0.5, [seeds[1], 6])
    obs = O.random_state(inst, random.Random(seeds[1]), steps=40).obs()
    wrong = dict(inst)
    sigma = [2, 3, 4, 5, 6, 7, 8, 1]
    wrong["family"] = [sigma[f - 1] for f in inst["family"]]
    o2 = O.relabel_obs(obs, sigma)
    d = np.abs(probs(pmsp, agent, inst, obs) - probs(pmsp, agent, wrong, o2)).max()
    assert d > 1e-6, "只改工件族号、不改 S 时 A3 输出不变，说明 S 没有进入表示"


def test_query_changes(pmsp, seeds, root):
    torch.manual_seed(1)
    enc = pmsp.FamilyEncoder()
    rng = random.Random(seeds[1] + 7)
    lines = ["| $N_F$ | 非查询族表示的平均相对变化 |", "|---|---|"]
    for n_f in (8, 12, 16, 32):
        rel = []
        for k in range(20):
            inst = O.generate_instance(n_f, 0.5, [seeds[1], 7, n_f, k])
            c1, c2 = rng.sample(range(1, n_f + 1), 2)
            e1, e2 = enc_out(enc, inst, c1), enc_out(enc, inst, c2)
            assert np.all(np.linalg.norm(e1 - e2, axis=1) > 1e-6), f"N_F={n_f} 改变查询族后有族的表示没有变化"
            others = [f for f in range(n_f) if f + 1 not in (c1, c2)]
            rel.append(np.mean(np.linalg.norm(e1[others] - e2[others], axis=1) / np.linalg.norm(e1[others], axis=1)))
        lines.append(f"| {n_f} | {np.mean(rel):.4g} |")
    write_diag(root, "查询有效性（随机初始化的编码器）", lines)


def global_matrices():  # 主组：S(1,2)=S(1,3)，族 2 往外为 5、族 3 往外为 15；对照组：交换族 2、3 后不变
    main = np.full((8, 8), 10.0)
    main[1, :] = 5.0
    main[2, :] = 15.0
    np.fill_diagonal(main, 0.0)
    ctrl = np.full((8, 8), 10.0)
    for g in range(8):
        if g not in (1, 2):
            ctrl[1, g] = ctrl[2, g] = 7.0
            ctrl[g, 1] = ctrl[g, 2] = 9.0
    ctrl[1, 2] = ctrl[2, 1] = 12.0
    np.fill_diagonal(ctrl, 0.0)
    return main, ctrl


def test_global_information(pmsp):
    torch.manual_seed(2)
    enc = pmsp.FamilyEncoder()
    main, ctrl = global_matrices()
    assert main[0, 1] == main[0, 2] and ctrl[0, 1] == ctrl[0, 2]
    R0 = np.zeros((8, 16))
    em = enc_out(enc, {"S": main, "R": R0}, 1)
    ec = enc_out(enc, {"S": ctrl, "R": R0}, 1)
    dm, dc = np.linalg.norm(em[1] - em[2]), np.linalg.norm(ec[1] - ec[2])
    assert dm > 1e-3, f"直接换型代价相同、全局结构不同的两个族，表示差异只有 {dm:.3g}"
    assert dc <= 1e-6, f"交换后结构不变的两个族，表示应相同，差异 {dc:.3g}"


# ---------- 主干：用学生的参数按原代码结构独立重算 ----------

import ref_net as RN


def test_make_agent_deterministic(pmsp):
    a, b = pmsp.make_agent("A3", seed=7), pmsp.make_agent("A3", seed=7)
    for (n1, p1), (n2, p2) in zip(list(a.actor.named_parameters()) + list(a.critic.named_parameters()),
                                  list(b.actor.named_parameters()) + list(b.critic.named_parameters())):
        assert n1 == n2 and torch.equal(p1, p2), f"同一种子两次 make_agent 的参数 {n1} 不同"
    c = pmsp.make_agent("A3", seed=8)
    assert any(not torch.equal(p, q) for p, q in zip(a.actor.parameters(), c.actor.parameters())), "不同种子的初始参数相同"


@pytest.mark.parametrize("arm", O.ARMS)
def test_backbone_structure(pmsp, arm):
    agent = pmsp.make_agent(arm, seed=0)
    for name in ("actor", "critic"):
        net = getattr(agent, name)
        for attr in ("attention", "attention_2", "fc_out"):
            assert hasattr(net, attr), f"{name} 缺少 {attr}，主干模块名按原代码 brain_Transformer.py"
        enc = sum(p.numel() for p in net.encoder.parameters()) if arm == "A3" else 0
        n = sum(p.numel() for p in net.parameters()) - enc
        want = RN.backbone_param_count(O.NET_WIDTH[arm])
        assert n == want, f"{name} 主干与输出层参数共 {n} 个，按原代码结构应为 {want}"


@pytest.mark.parametrize("arm", O.ARMS)
def test_backbone_reference_values(pmsp, seeds, arm):
    """动作概率和价值与按原代码结构重算的结果一致（含 2 头注意力、残差、LayerNorm、机器行掩码、Critic 按行求和）。"""
    agent = pmsp.make_agent(arm, seed=9)
    rng = random.Random(seeds[1] + 13)
    worst_p = worst_v = 0.0
    for k in range(8):
        n_f = (8, 12, 16, 32)[k % 4]
        inst = O.generate_instance(n_f, 0.5, [seeds[1], 13, k])
        obs = O.random_state(inst, rng, steps=0 if k == 0 else None).obs()
        with torch.no_grad():
            p_ref = RN.actor_probs(agent.actor, inst, obs, arm)
            v_ref = RN.critic_value(agent.critic, inst, obs, arm)
        worst_p = max(worst_p, np.abs(probs(pmsp, agent, inst, obs) - p_ref).max())
        worst_v = max(worst_v, abs(float(pmsp.value(agent, inst, obs)) - v_ref) / (1 + abs(v_ref)))
    assert worst_p <= 1e-5, f"{arm} 动作概率与按原代码主干重算的结果最大差 {worst_p:.3g}"
    assert worst_v <= 1e-4, f"{arm} 价值与按原代码主干重算的结果相对差 {worst_v:.3g}"
