"""Continuous rollout sampling and a PPO update for the PMSP agents."""

from itertools import count, repeat

import numpy as np
import torch

from .config import TRAIN_CONFIG
from .environment import Env
from .instances import train_instance
from .network import value


def compute_gae(rewards, values, dones, v_last, gamma, lam):
    """Compute fixed advantages and value targets, cutting the trace at episode ends."""
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=bool)
    if rewards.ndim != 1 or rewards.shape != values.shape or rewards.shape != dones.shape:
        raise ValueError("rewards, values, and dones must be equally sized vectors")

    advantages = np.empty_like(rewards)
    next_value, trace = float(v_last), 0.0
    for step in range(len(rewards) - 1, -1, -1):
        if dones[step]:
            next_value, trace = 0.0, 0.0
        delta = rewards[step] + gamma * next_value - values[step]
        trace = delta + gamma * lam * trace
        advantages[step] = trace
        next_value = values[step]
    return advantages, advantages + values


class _Rollout:
    def __init__(self, agent, seed, instances):
        self.agent = agent
        self._instances = iter(instances)
        self._rng = torch.Generator().manual_seed(int(seed))
        self._env = None
        self._obs = None

    @torch.no_grad()
    def next_batch(self, n_steps):
        """Collect n_steps and retain the episode state for the next batch."""
        if n_steps < 1:
            raise ValueError("n_steps must be positive")

        batch = {key: [] for key in ("insts", "obs", "actions", "logp", "rewards", "dones", "values")}
        for _ in range(n_steps):
            if self._env is None:
                self._env = Env(next(self._instances))
                self._obs = self._env.reset()

            inst, obs = self._env.inst, self._obs
            logp = self.agent.actor(inst, obs).log_softmax(dim=0).cpu()
            action = int(torch.multinomial(logp.exp(), 1, generator=self._rng).item())
            estimate = value(self.agent, inst, obs)
            self._obs, reward, done, _ = self._env.step(action)

            batch["insts"].append(inst)
            batch["obs"].append(obs)
            batch["actions"].append(action)
            batch["logp"].append(logp[action].item())
            batch["rewards"].append(reward)
            batch["dones"].append(done)
            batch["values"].append(estimate)
            if done:
                self._env = None

        batch["v_last"] = 0.0 if self._env is None else value(self.agent, self._env.inst, self._obs)
        return batch


class Sampler(_Rollout):
    """Sample consecutive training episodes from the seeded instance stream."""

    def __init__(self, agent, seed):
        super().__init__(agent, seed, (train_instance(seed, ep) for ep in count(1)))


def collect(agent, inst, n_steps, seed) -> dict:
    """Start at reset on a fixed instance and collect the requested number of steps."""
    return _Rollout(agent, seed, repeat(inst)).next_batch(n_steps)


def _action_logp(actor, batch):
    return torch.stack([
        actor(inst, obs).log_softmax(dim=0)[action]
        for inst, obs, action in zip(batch["insts"], batch["obs"], batch["actions"])
    ])


@torch.no_grad()
def batch_logp(agent, batch) -> np.ndarray:
    """Recompute the log probability of each recorded action under the current actor."""
    return _action_logp(agent.actor, batch).cpu().numpy()


def _l2_norm(tensors):
    norms = [torch.linalg.vector_norm(t.detach()) for t in tensors]
    return torch.linalg.vector_norm(torch.stack(norms)).item() if norms else 0.0


def ppo_update(agent, batch) -> dict:
    """Use the same rollout and GAE targets for all four optimization rounds."""
    size = len(batch["actions"])
    fields = ("insts", "obs", "logp", "rewards", "dones", "values")
    if size == 0 or any(len(batch[key]) != size for key in fields):
        raise ValueError("PPO experience fields must have the same positive length")

    advantages, returns = compute_gae(
        batch["rewards"], batch["values"], batch["dones"], batch["v_last"],
        TRAIN_CONFIG["gamma"], TRAIN_CONFIG["gae_lambda"],
    )
    actor, critic = agent.actor, agent.critic
    actor_param = next(actor.parameters())
    adv = actor_param.new_tensor(advantages)
    old_logp = actor_param.new_tensor(batch["logp"])
    targets = next(critic.parameters()).new_tensor(returns)
    clip = TRAIN_CONFIG["clip"]

    for _ in range(TRAIN_CONFIG["epochs"]):
        agent.optimizer_actor.zero_grad()
        agent.optimizer_critic.zero_grad()
        ratio = (_action_logp(actor, batch) - old_logp).exp()
        actor_loss = -torch.minimum(ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv).mean()
        predictions = torch.stack([
            critic(inst, obs) for inst, obs in zip(batch["insts"], batch["obs"])
        ])
        critic_loss = (targets - predictions).square().mean()
        (actor_loss + critic_loss).backward()
        agent.optimizer_actor.step()
        agent.optimizer_critic.step()

    groups = {
        "grad_backbone": (actor.attention, actor.attention_2, critic.attention, critic.attention_2),
        "grad_head": (actor.fc_out, critic.fc_out),
        "grad_encoder": (actor.encoder, critic.encoder),
    }
    grad_norms = {
        key: _l2_norm(
            p.grad for part in parts if part is not None for p in part.parameters() if p.grad is not None
        )
        for key, parts in groups.items()
    }
    return {
        "actor_loss": actor_loss.item(),
        "critic_loss": critic_loss.item(),
        "adv_mean": float(advantages.mean()),
        "adv_std": float(advantages.std()),
        "ratio_mean": ratio.detach().mean().item(),
        "ratio_max": ratio.detach().max().item(),
        "lr": agent.optimizer_actor.param_groups[0]["lr"],
        **grad_norms,
        "param_norm": _l2_norm(p for net in (actor, critic) for p in net.parameters()),
    }
