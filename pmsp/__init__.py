"""Public interfaces for the Transformer-PMSP experiment."""

from .config import MODEL_CONFIG, TRAIN_CONFIG
from .environment import Env
from .instances import generate_instance, train_instance
from .state import state_rows

_NETWORK_EXPORTS = ("FamilyEncoder", "input_width", "make_agent", "policy_probs", "value")
_PPO_EXPORTS = ("Sampler", "collect", "compute_gae", "batch_logp", "ppo_update")
_EVALUATION_EXPORTS = ("evaluate", "save_agent", "load_agent", "select_checkpoint", "pilot_verdict")

__all__ = [
    "Env", "generate_instance", "train_instance", "state_rows", "MODEL_CONFIG", "TRAIN_CONFIG",
    *_NETWORK_EXPORTS, *_PPO_EXPORTS, *_EVALUATION_EXPORTS,
]


def __getattr__(name):
    # Instance generation and the environment can run without PyTorch.
    if name in _NETWORK_EXPORTS:
        from . import network

        return getattr(network, name)
    if name in _PPO_EXPORTS:
        from . import ppo

        return getattr(ppo, name)
    if name in _EVALUATION_EXPORTS:
        from . import evaluation

        return getattr(evaluation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
