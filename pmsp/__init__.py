"""Public interfaces for the Transformer-PMSP experiment."""

from .config import MODEL_CONFIG
from .environment import Env
from .instances import generate_instance, train_instance
from .state import state_rows

_NETWORK_EXPORTS = ("FamilyEncoder", "input_width", "make_agent", "policy_probs", "value")

__all__ = ["Env", "generate_instance", "train_instance", "state_rows", "MODEL_CONFIG", *_NETWORK_EXPORTS]


def __getattr__(name):
    # Instance generation and the environment can run without PyTorch.
    if name in _NETWORK_EXPORTS:
        from . import network

        return getattr(network, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
