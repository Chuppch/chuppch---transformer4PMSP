"""Greedy evaluation, checkpoint storage, and the trial training decision."""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .config import TRAIN_CONFIG
from .environment import Env
from .network import make_agent, policy_probs


def evaluate(agent, insts, return_actions=False):
    """Run every instance greedily with ties going to the first candidate."""
    tardiness, traces = [], []
    for inst in insts:
        env = Env(inst)
        obs = env.reset()
        actions = []
        while obs["jobs"]:
            action = int(policy_probs(agent, inst, obs).argmax())
            obs, _, _, _ = env.step(action)
            actions.append(action)
        tardiness.append(env.total_tardiness)
        traces.append(actions)
    return (tardiness, traces) if return_actions else tardiness


def save_agent(agent, path, meta=None):
    """Save network and optimizer states, replacing the checkpoint after a complete write."""
    checkpoint = {
        "arm": agent.arm,
        "meta": dict(agent.meta if meta is None else meta),
        "actor": agent.actor.state_dict(),
        "critic": agent.critic.state_dict(),
        "optimizer_actor": agent.optimizer_actor.state_dict(),
        "optimizer_critic": agent.optimizer_critic.state_dict(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)


def load_agent(path):
    """Restore a self-contained checkpoint on the CPU."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    agent = make_agent(checkpoint["arm"], seed=0)
    agent.actor.load_state_dict(checkpoint["actor"])
    agent.critic.load_state_dict(checkpoint["critic"])
    agent.optimizer_actor.load_state_dict(checkpoint["optimizer_actor"])
    agent.optimizer_critic.load_state_dict(checkpoint["optimizer_critic"])
    agent.meta = checkpoint["meta"]
    return agent


def select_checkpoint(curve) -> int:
    """Return the episode with the lowest dev delay, breaking ties by episode."""
    episode, _ = min(curve, key=lambda point: (point[1], point[0]))
    return int(episode)


def pilot_verdict(curves) -> dict:
    """Check individual and cross-seed stability and select the formal horizon."""
    unstable = {"stable": False, "E": None}
    if not curves:
        return unstable

    full_horizon = TRAIN_CONFIG["pilot_episodes"]
    half_horizon = full_horizon // 2
    horizon = half_horizon
    metrics = defaultdict(list)
    for (arm, _), curve in curves.items():
        points = sorted(curve)
        if not points:
            return unstable

        best = float("inf")
        for k, (_, delay) in enumerate(points, start=1):
            if k >= 4 and delay > 3 * max(best, 1.0):
                return unstable
            best = min(best, delay)

        last = [delay for _, delay in points[-4:]]
        last_mean = sum(last) / len(last)
        best = max(best, 1.0)
        if last_mean > 1.5 * best:
            return unstable
        metrics[arm].append((best, max(last_mean, 1.0)))

        early = min((d for ep, d in points if ep <= half_horizon), default=None)
        late = min((d for ep, d in points if ep > half_horizon), default=None)
        if early is not None and late is not None and max(late, 1.0) < 0.95 * max(early, 1.0):
            horizon = full_horizon

    for runs in metrics.values():
        for measure in zip(*runs):
            if max(measure) / min(measure) > 1.5:
                return unstable

    return {"stable": True, "E": horizon}
