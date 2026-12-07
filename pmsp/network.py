"""Construct agents and run policy and value inference for the four experiment arms."""

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from . import config
from ._attention import Linear, SelfAttention
from .family_encoder import FamilyEncoder
from .state import state_rows


_MODEL_WIDTHS = {
    "A0": 3,
    "A1": 2 + config.SLOT_COUNT + config.SLOT_COUNT ** 2,
    "A2": 4,
    "A3": 4 + config.MODEL_CONFIG["encoder_dim"],
}


def input_width(arm) -> int:
    """Return the input width of the first Transformer block."""
    try:
        return _MODEL_WIDTHS[arm]
    except KeyError:
        raise ValueError(f"unknown experiment arm: {arm!r}") from None


class _DispatchNetwork(nn.Module):
    def __init__(self, arm):
        super().__init__()
        dim = config.MODEL_CONFIG["dim"]
        heads = config.MODEL_CONFIG["heads"]
        self.arm = arm
        self.attention = SelfAttention(input_width(arm), dim, heads).float()
        self.attention_2 = SelfAttention(dim, dim, heads).float()
        self.fc_out = nn.Sequential(Linear(dim, dim), nn.ReLU(), Linear(dim, 1)).float()
        self.encoder = FamilyEncoder() if arm == "A3" else None

    def _represent_rows(self, inst, obs):
        rows = self.fc_out[0].weight.new_tensor(state_rows(inst, obs, self.arm))
        if self.encoder is not None:
            device = rows.device
            A = torch.as_tensor(inst["S"], dtype=torch.float64, device=device) / config.MEAN_SETUP
            R = torch.as_tensor(inst["R"], dtype=torch.float64, device=device)
            encoding = self.encoder(A, obs["last"][obs["m"]], R)
            encoding = torch.cat((encoding.new_zeros((1, encoding.shape[1])), encoding))
            jobs = [inst["family"][j] for j in obs["jobs"]]
            families = torch.tensor(jobs + list(obs["last"]), dtype=torch.long, device=device)
            rows = torch.cat((rows, encoding[families].to(rows.dtype)), dim=1)

        x, _ = self.attention(rows)
        x, _ = self.attention_2(x)
        return x


class _Actor(_DispatchNetwork):
    def forward(self, inst, obs):
        rows = self._represent_rows(inst, obs)
        return self.fc_out(rows).squeeze(-1)[:len(obs["jobs"])]


class _Critic(_DispatchNetwork):
    def forward(self, inst, obs):
        rows = self._represent_rows(inst, obs)
        return self.fc_out(rows.sum(dim=0, keepdim=True)).reshape(())


@dataclass
class Agent:
    arm: str
    actor: _Actor
    critic: _Critic
    optimizer_actor: torch.optim.Adam
    optimizer_critic: torch.optim.Adam
    meta: dict = field(default_factory=dict)


def make_agent(arm, seed) -> Agent:
    """Initialize independent actor and critic networks from a reproducible CPU seed."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        actor = _Actor(arm)
        critic = _Critic(arm)
    return Agent(
        arm,
        actor,
        critic,
        torch.optim.Adam(actor.parameters(), lr=config.LEARNING_RATE),
        torch.optim.Adam(critic.parameters(), lr=config.LEARNING_RATE),
    )


@torch.no_grad()
def policy_probs(agent, inst, obs) -> np.ndarray:
    """Return probabilities aligned with the observation's candidate jobs."""
    return agent.actor(inst, obs).softmax(dim=0).cpu().numpy()


@torch.no_grad()
def value(agent, inst, obs) -> float:
    """Return the critic's scalar estimate of the observed state."""
    return agent.critic(inst, obs).item()
