"""网络前向的参考计算。读取学生网络中按方案命名的参数，用 numpy（float64）独立重算。

主干结构与原仓库 brain_Transformer.py 的 SelfAttention、ActorNetwork、CriticNetwork 相同；
族关系编码器见方案第四部分。只在测试中调用，参数由测试从学生模型取出后传入。
"""
import numpy as np

import oracle as O

HEADS = 2


def _np(t):
    return t.detach().cpu().double().numpy()


def linear(x, L):
    y = x @ _np(L.weight).T
    if L.bias is not None:
        y = y + _np(L.bias)
    return y


def mlp2(x, seq):
    """原代码的 nn.Sequential(Linear, ReLU, Linear)。"""
    return linear(np.maximum(linear(x, seq[0]), 0.0), seq[2])


def layer_norm(x, ln):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + ln.eps) * _np(ln.weight) + _np(ln.bias)


def attention_block(x, blk):
    L = x.shape[0]
    q, k, v = mlp2(x, blk.q_linear), mlp2(x, blk.k_linear), mlp2(x, blk.v_linear)
    emb = q.shape[1]
    hd = emb // HEADS
    qh, kh, vh = q.reshape(L, HEADS, hd), k.reshape(L, HEADS, hd), v.reshape(L, HEADS, hd)
    energy = np.einsum("qhd,khd->hqk", qh, kh) / np.sqrt(emb)
    energy = energy - energy.max(-1, keepdims=True)
    a = np.exp(energy)
    a = a / a.sum(-1, keepdims=True)
    att = np.einsum("hql,lhd->qhd", a, vh).reshape(L, emb)
    x1 = layer_norm(att + q, blk.norm1)
    return layer_norm(x1 + mlp2(x1, blk.feed_forward), blk.norm2)


def encoder(enc, A, c, R):
    n = A.shape[0]
    off = ~np.eye(n, dtype=bool)
    a = A[off].reshape(n, n - 1)
    at = A.T[off].reshape(n, n - 1)
    phi = np.stack([a.mean(1), at.mean(1), a.std(1), at.std(1)], 1)
    ind = np.zeros((n, 1))
    if c:
        ind[c - 1] = 1.0
    h = np.hstack([np.asarray(R, float), ind, phi])
    edge = np.stack([A, A.T], -1)
    for L in (enc.layer1, enc.layer2):
        hg = np.broadcast_to(h[None], (n, n, h.shape[1]))
        hf = np.broadcast_to(h[:, None], (n, n, h.shape[1]))
        msg = np.concatenate([hg, edge], -1) @ _np(L.W_msg.weight).T
        lg = (np.concatenate([hf, hg, edge], -1) @ _np(L.w_att.weight).T)[..., 0]
        lg = np.where(lg > 0, lg, 0.01 * lg)
        lg[~off] = -np.inf
        al = np.exp(lg - lg.max(1, keepdims=True))
        al = al / al.sum(1, keepdims=True)
        h = np.maximum((al[..., None] * msg).sum(1) + h @ _np(L.W_self.weight).T, 0.0)
    return h


def net_input(net, inst, obs, arm):
    rows = O.state_rows(inst, obs, arm)
    if arm != "A3":
        return rows.astype(np.float32).astype(np.float64)
    A = np.asarray(inst["S"], float) / O.SBAR
    c = obs["last"][obs["m"]]
    e = encoder(net.encoder, A, c, np.asarray(inst["R"], float))
    fam = [inst["family"][j] for j in obs["jobs"]] + list(obs["last"])
    E = np.stack([e[f - 1] if f else np.zeros(e.shape[1]) for f in fam])
    return np.hstack([rows, E]).astype(np.float32).astype(np.float64)


def actor_probs(actor, inst, obs, arm):
    x = net_input(actor, inst, obs, arm)
    x = attention_block(attention_block(x, actor.attention), actor.attention_2)
    logit = mlp2(x, actor.fc_out)[: len(obs["jobs"]), 0]
    logit = logit - logit.max()
    p = np.exp(logit)
    return p / p.sum()


def critic_value(critic, inst, obs, arm):
    x = net_input(critic, inst, obs, arm)
    x = attention_block(attention_block(x, critic.attention), critic.attention_2)
    return float(mlp2(x.sum(0, keepdims=True), critic.fc_out)[0, 0])


def backbone_param_count(width, dim=128):
    """原代码一个 ActorNetwork（或 CriticNetwork）主干与输出层的参数个数，不含族关系编码器。"""
    def block(i):
        mlp = (i * dim + dim) + (dim * dim + dim)
        ff = (dim * 2 * dim + 2 * dim) + (2 * dim * dim + dim)
        return 3 * mlp + ff + 4 * dim
    return block(width) + block(dim) + (dim * dim + dim) + (dim + 1)
