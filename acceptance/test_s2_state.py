"""阶段 2：状态列。"""
import random

import numpy as np
import pytest

import oracle as O


def states(seed, n):
    rng = random.Random(seed)
    out = []
    for k in range(n):
        n_f = (8, 12, 16, 32)[k % 4]
        inst = O.generate_instance(n_f, (0.0, 0.5)[k % 2], [seed, 21, k])
        s = O.random_state(inst, rng, steps=0 if k % 5 == 0 else None)
        out.append((inst, s.obs()))
    return out


@pytest.mark.parametrize("arm", O.ARMS)
def test_state_rows_match(pmsp, seeds, arm):
    bad = []
    for seed in seeds:
        for inst, obs in states(seed + 2, 40):
            want = O.state_rows(inst, obs, arm)
            got = np.asarray(pmsp.state_rows(inst, obs, arm), dtype=float)
            if got.shape != want.shape:
                bad.append(f"形状 {got.shape}，应为 {want.shape}（工件行 {len(obs['jobs'])} + 机器行 12，列宽 {O.WIDTH[arm]}）")
                continue
            diff = np.abs(got - want)
            if diff.max() > 1e-9:
                r, c = np.unravel_index(diff.argmax(), diff.shape)
                kind = "工件行" if r < len(obs["jobs"]) else "机器行"
                bad.append(f"N_F={inst['n_f']} {kind} {r} 第 {c} 列为 {got[r, c]:.6g}，应为 {want[r, c]:.6g}")
    assert not bad, f"{arm}：{len(bad)} 处不一致，第一处：{bad[0]}"


def test_width_does_not_depend_on_nf(pmsp):
    for arm in O.ARMS:
        for n_f in (8, 12, 16, 32):
            inst = O.generate_instance(n_f, 0.5, [n_f])
            obs = O.Sim(inst).obs()
            assert np.asarray(pmsp.state_rows(inst, obs, arm)).shape[1] == O.WIDTH[arm], f"{arm} 列宽随 N_F 变化"
