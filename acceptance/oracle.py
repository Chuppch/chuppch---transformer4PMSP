"""验收用的参考判据。只依赖 Python 标准库和 numpy。

实例（instance）格式、环境规则、状态列定义见方案第二至第四部分。
"""
import hashlib
import json
import math

import numpy as np

EPS = 1e-6

# ---------- 固定参数（方案第二部分） ----------

N_INIT = 80
N_BATCH = 5
PER_BATCH = 10
N_JOBS = N_INIT + N_BATCH * PER_BATCH
ARRIVAL = [20.0, 30.0, 40.0, 50.0, 60.0]
MACHINE_TYPE = [1] * 6 + [2] * 6
FAST = 0.8
SBAR = 10.0
K_GROUPS = 4
C_RATIO = 4.0
XI = 0.15 * 3 ** 0.5
R_DIM = 16
SLOTS = 32
r_, R_ = 0.1, 0.5
MP = (10.0 * N_JOBS + SBAR * (N_JOBS + 8) / 2.0) / len(MACHINE_TYPE)
D_MIN = (1 - r_ - R_ / 2) * MP + SBAR
D_MAX = (1 - r_ + R_ / 2) * MP + SBAR
SETUP_REWARD = 1.0
FINAL_REWARD = 100.0
WIDTH = {"A0": 3, "A1": 2 + 32 + 1024, "A2": 4, "A3": 4}
NET_WIDTH = {"A0": 3, "A1": 1058, "A2": 4, "A3": 68}
SPEED = {1: 1.0 / FAST, 2: 1.0}
ARMS = ["A0", "A1", "A2", "A3"]


# ---------- 实例生成（方案第二部分第 3 条） ----------

def group_of(n_f):
    return (np.arange(n_f) * K_GROUPS) // n_f


def setup_matrix(rng, n_f, beta):
    xi = rng.uniform(-XI, XI, size=(n_f, n_f))
    G = group_of(n_f)
    B = np.where(G[:, None] == G[None, :], 1.0, C_RATIO ** beta)
    u = B * np.exp(beta * xi)
    off = ~np.eye(n_f, dtype=bool)
    S = SBAR * u / u[off].mean()
    S[~off] = 0.0
    return S


def generate_instance(n_f, beta, entropy):
    ss = np.random.SeedSequence(entropy)
    g = [np.random.default_rng(c) for c in ss.spawn(6)]
    p = g[0].uniform(5.0, 15.0, size=N_JOBS)
    d = [g[1].uniform(D_MIN, D_MAX, size=N_INIT)]
    for k in range(N_BATCH):
        d.append(g[1].uniform(min(D_MIN, ARRIVAL[k] + SBAR + 15.0), D_MAX, size=PER_BATCH))
    d = np.concatenate(d)
    fam = g[2].integers(1, n_f + 1, size=N_JOBS)
    S = setup_matrix(g[3], n_f, beta)
    slot = g[4].choice(SLOTS, size=n_f, replace=False) + 1
    R = g[5].standard_normal((n_f, R_DIM))
    batch = [0] * N_INIT + [k + 1 for k in range(N_BATCH) for _ in range(PER_BATCH)]
    return {
        "n_f": int(n_f), "beta": float(beta), "entropy": entropy,
        "p": p.tolist(), "d": d.tolist(), "family": [int(x) for x in fam], "batch": batch,
        "arrival": list(ARRIVAL), "machine_type": list(MACHINE_TYPE),
        "S": S.tolist(), "slot": [int(x) for x in slot], "R": R.tolist(),
    }


def _bytes(x, dt):
    return np.asarray(x, dtype=dt).tobytes()


def fingerprint(inst):
    parts = [
        _bytes(inst["p"], np.float64), _bytes(inst["d"], np.float64),
        _bytes(inst["family"], np.int64), _bytes(inst["batch"], np.int64),
        _bytes(inst["S"], np.float64),
    ]
    h = hashlib.sha256()
    for b in parts:
        h.update(hashlib.sha256(b).digest())
    return h.hexdigest()


def part_digests(inst):
    return {k: hashlib.sha256(_bytes(inst[k], np.int64 if k in ("family", "batch", "slot") else np.float64)).hexdigest()
            for k in ("p", "d", "family", "batch", "S", "slot", "R")}


# ---------- 数据集与训练流（方案第二部分第 4、5 条） ----------

def train_entropy(seed, episode):
    return [int(seed), int(episode)]


def dataset_spec(name):
    if name == "dev_main":
        return [(8, 0.5, [7001, i]) for i in range(50)]
    if name == "holdout_main":
        return [(n, 0.5, [8001, n, i]) for n in (8, 12, 16, 32) for i in range(30)]
    if name == "anchor_b0":
        return [(8, 0.0, [9001, i]) for i in range(30)]
    raise KeyError(name)


DATASETS = ["dev_main", "holdout_main", "anchor_b0"]


# ---------- 环境（方案第三部分） ----------

class Sim:
    def __init__(self, inst):
        self.inst = inst
        self.M = len(inst["machine_type"])
        self.tau = [0.0] * self.M
        self.last = [0] * self.M
        self.jobs = [j for j, b in enumerate(inst["batch"]) if b == 0]
        self.nb = 1
        self.m = 0
        self.total = 0.0
        self.done = not self.jobs and self.nb > len(inst["arrival"])

    def obs(self):
        return {"jobs": list(self.jobs), "tau": list(self.tau), "last": list(self.last), "m": self.m}

    def _release(self, k):
        self.jobs += [j for j, b in enumerate(self.inst["batch"]) if b == k]

    def step(self, n):
        I = self.inst
        if self.done or not (0 <= n < len(self.jobs)):
            raise ValueError("非法动作")
        j, m = self.jobs[n], self.m
        f, l = I["family"][j], self.last[m]
        proc = I["p"][j] * (FAST if I["machine_type"][m] == 1 else 1.0)
        if l == 0:
            setup, reward = 0.0, 0.0
        elif f == l:
            setup, reward = 0.0, SETUP_REWARD
        else:
            setup = I["S"][l - 1][f - 1]
            reward = -SETUP_REWARD if any(I["family"][i] == l for i in self.jobs) else 0.0
        self.tau[m] += proc + setup
        C = self.tau[m]
        late = C - I["d"][j]
        tard = late if late > 0 else 0.0
        reward -= tard
        self.total += tard
        self.last[m] = f
        del self.jobs[n]
        self.m = min(range(self.M), key=lambda i: (self.tau[i], i))
        nbat = len(I["arrival"])
        if self.nb <= nbat and self.tau[self.m] >= I["arrival"][self.nb - 1]:
            self._release(self.nb)
            self.nb += 1
        elif not self.jobs and self.nb <= nbat:
            a = I["arrival"][self.nb - 1]
            self.tau = [max(t, a) for t in self.tau]
            self._release(self.nb)
            self.nb += 1
            self.m = min(range(self.M), key=lambda i: (self.tau[i], i))
        self.done = not self.jobs and self.nb > nbat
        if self.done and self.total < 0.1:
            reward += FINAL_REWARD
        info = {"job": j, "machine": m, "setup": setup, "completion": C, "tardiness": tard}
        return self.obs(), reward, self.done, info


def rollout(inst, actions):
    s = Sim(inst)
    steps = []
    for a in actions:
        o, r, done, info = s.step(a)
        steps.append((r, done, info))
    return s, steps


def random_actions(inst, rng):
    s = Sim(inst)
    acts = []
    while not s.done:
        a = rng.randrange(len(s.jobs))
        acts.append(a)
        s.step(a)
    return acts


# ---------- 状态列（方案第四部分第 1、2 条） ----------

def _onehot(k, n):
    v = [0.0] * n
    if k:
        v[k - 1] = 1.0
    return v


def _flat_S(inst):
    grid = np.zeros((SLOTS, SLOTS))
    idx = np.asarray(inst["slot"]) - 1
    grid[np.ix_(idx, idx)] = np.asarray(inst["S"]) / SBAR
    return grid.reshape(-1).tolist()


def _fam_cols(inst, arm, f, c):
    """f、c 为 1 起的族号，0 表示机器尚未加工（无前序族）。"""
    if arm == "A0":
        return [f / SLOTS if f else 0.0]
    if arm == "A1":
        return _onehot(inst["slot"][f - 1] if f else 0, SLOTS) + _flat_S(inst)
    rel = inst["S"][c - 1][f - 1] / SBAR if (c and f) else 0.0
    return [rel, 1.0 if f == c else 0.0]


def state_rows(inst, obs, arm):
    """不含 A3 的族关系向量。工件行在前、机器行在后。"""
    m, tau, last = obs["m"], obs["tau"], obs["last"]
    c = last[m]
    mt = inst["machine_type"]
    rows = []
    for j in obs["jobs"]:
        rows.append([inst["p"][j] / D_MAX, inst["d"][j] / D_MAX] + _fam_cols(inst, arm, inst["family"][j], c))
    for i in range(len(mt)):
        rows.append([tau[i] / D_MAX, SPEED[mt[i]]] + _fam_cols(inst, arm, last[i], c))
    return np.asarray(rows, dtype=np.float64)


def random_state(inst, rng, steps=None):
    s = Sim(inst)
    k = rng.randrange(len(s.jobs) + 40) if steps is None else steps
    for _ in range(k):
        if s.done:
            break
        s.step(rng.randrange(len(s.jobs)))
    return s


# ---------- 族重编号（方案第六部分 S3） ----------

def relabel(inst, sigma):
    """sigma[f-1] 为族 f 的新编号（1..n_f）。返回新实例。"""
    n = inst["n_f"]
    inv = [0] * n
    for f in range(n):
        inv[sigma[f] - 1] = f
    S = np.asarray(inst["S"])
    out = dict(inst)
    out["S"] = S[np.ix_(inv, inv)].tolist()
    out["family"] = [sigma[f - 1] for f in inst["family"]]
    out["R"] = [inst["R"][inv[g]] for g in range(n)]
    out["slot"] = [inst["slot"][inv[g]] for g in range(n)]
    return out


def relabel_obs(obs, sigma):
    o = dict(obs)
    o["last"] = [sigma[l - 1] if l else 0 for l in obs["last"]]
    return o


# ---------- 优势计算（方案第五部分第 1 条） ----------

def gae(rewards, values, dones, v_last, gamma, lam):
    T = len(rewards)
    V = list(values) + [0.0 if dones[-1] else v_last]
    A = [0.0] * (T + 1)
    for t in range(T - 1, -1, -1):
        nd = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * V[t + 1] * nd - V[t]
        A[t] = delta + gamma * lam * nd * A[t + 1]
    adv = A[:T]
    return adv, [a + v for a, v in zip(adv, values)]


# ---------- checkpoint 选择与试点判定（方案第五部分第 2、4 条） ----------

def select_checkpoint(curve):
    """curve: [(episode, D), ...]。返回 D 最小、相同时最早的 episode。"""
    return min(curve, key=lambda x: (x[1], x[0]))[0]


def _f(x):
    """判据中的分母下限：按 max(D, 1) 比较，避免零延误时比值无定义。"""
    return max(float(x), 1.0)


def run_stats(curve):
    D = [x[1] for x in sorted(curve)]
    best = min(D)
    last = sum(D[-4:]) / len(D[-4:])
    collapse = [k + 1 for k in range(3, len(D)) if D[k] > 3.0 * _f(min(D[:k]))]
    return best, last, collapse


def pilot_verdict(curves):
    """curves: {(arm, seed): [(episode, D), ...]}。返回 {"stable": bool, "E": int 或 None, "runs": {...}}。"""
    runs, ok = {}, True
    for key, cur in curves.items():
        best, last, col = run_stats(cur)
        good = not col and last <= 1.5 * _f(best)
        runs[key] = {"best": best, "last": last, "collapse": col, "ok": good}
        ok &= good
    by_arm = {}
    for (arm, seed), v in runs.items():
        by_arm.setdefault(arm, []).append(v)
    for arm, vs in by_arm.items():
        for k in ("best", "last"):
            a = [_f(v[k]) for v in vs]
            if max(a) / min(a) > 1.5:
                ok = False
    E = None
    if ok:
        E = 12000
        for cur in curves.values():
            early = [D for e, D in cur if e <= 12000]
            late = [D for e, D in cur if e > 12000]
            if late and _f(min(late)) < 0.95 * _f(min(early)):
                E = 24000
    return {"stable": bool(ok), "E": E, "runs": runs}


def updates_after(episode, steps_per_episode=N_JOBS, update_every=64):
    """第 episode 个 episode 结束时累计的更新次数。"""
    return (steps_per_episode * episode) // update_every


def episode_of_update(u, steps_per_episode=N_JOBS, update_every=64):
    return -(-update_every * u // steps_per_episode)


# ---------- 测试结果汇总（方案第七部分） ----------

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def seed_stats(per_seed):
    """以训练种子为独立单位：均值、95% t 区间、精确符号翻转检验的双侧 p 值。"""
    n = len(per_seed)
    mu = sum(per_seed) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in per_seed) / (n - 1)) if n > 1 else 0.0
    half = T975.get(n - 1, 1.96) * sd / math.sqrt(n)
    obs = abs(sum(per_seed))
    cnt = 0
    for mask in range(2 ** n):
        tot = sum(x if (mask >> i) & 1 else -x for i, x in enumerate(per_seed))
        cnt += abs(tot) >= obs - 1e-12
    return mu, mu - half, mu + half, cnt / 2 ** n


def eval_table(rows, seeds):
    """rows: [{arm, seed, set, n_f, index, TT}]。返回 markdown 表。

    方法比较以训练种子为独立单位：每个种子先对 30 个实例取平均配对差，再对各种子作统计。
    实例层面的胜负平只作描述。"""
    tt = {}
    for r in rows:
        tt[(r["arm"], int(r["seed"]), r["set"], int(r["n_f"]), int(r["index"]))] = float(r["TT"])
    mean = {}
    for arm in ARMS:
        for n in (8, 12, 16, 32):
            v = [x for (a, s, st, nf, i), x in tt.items() if a == arm and st == "holdout_main" and nf == n]
            mean[(arm, n)] = sum(v) / len(v)

    def compare(arm, ref, n):
        per_seed, w, l, t = [], 0, 0, 0
        for s in seeds:
            ds = [tt[(arm, s, "holdout_main", n, i)] - tt[(ref, s, "holdout_main", n, i)] for i in range(30)]
            per_seed.append(sum(ds) / len(ds))
            w += sum(d < -EPS for d in ds)
            l += sum(d > EPS for d in ds)
            t += sum(abs(d) <= EPS for d in ds)
        mu, lo, hi, p = seed_stats(per_seed)
        better = sum(x < -EPS for x in per_seed)
        return f"{mu:.2f} | [{lo:.2f}, {hi:.2f}] | {better}/{len(seeds)} | {p:.4g} | {w}/{l}/{t}"

    head = "| 种子均值 | 95% 区间 | 更好的种子数 | 精确 $p$ | 实例胜/负/平 |"
    out = ["### holdout_main 各档平均总延误与退化程度", "", "| 档 | $N_F$ | 平均 $TT$ | $\\rho$ |", "|---|---|---|---|"]
    for arm in ARMS:
        for n in (8, 12, 16, 32):
            rho = "" if n == 8 else f"{(mean[(arm, n)] - mean[(arm, 8)]) / mean[(arm, 8)]:.4f}"
            out.append(f"| {arm} | {n} | {mean[(arm, n)]:.2f} | {rho} |")
    out += ["", "### 相对 A1 的配对差 $TT_{\\text{arm}}-TT_{\\text{A1}}$（以训练种子为单位）", "",
            "| 档 | $N_F$ " + head, "|---|---|---|---|---|---|---|"]
    for arm in ("A0", "A2", "A3"):
        for n in (8, 12, 16, 32):
            out.append(f"| {arm} | {n} | {compare(arm, 'A1', n)} |")
    out += ["", "### A3 相对 A2 的增量 $TT_{A3}-TT_{A2}$（以训练种子为单位）", "", "| $N_F$ " + head, "|---|---|---|---|---|---|"]
    for n in (8, 12, 16, 32):
        out.append(f"| {n} | {compare('A3', 'A2', n)} |")
    out += ["", "### anchor_b0 平均总延误", "", "| 档 | 平均 $TT$ |", "|---|---|"]
    for arm in ARMS:
        v = [x for (a, s, st, nf, i), x in tt.items() if a == arm and st == "anchor_b0"]
        out.append(f"| {arm} | {sum(v) / len(v):.2f} |")
    out += ["", f"注：{len(seeds)} 个种子的精确符号翻转检验，双侧 $p$ 的最小可能值为 {2 / 2 ** len(seeds):.4g}。"]
    return "\n".join(out)


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
