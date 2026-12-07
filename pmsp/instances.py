"""Deterministic scheduling instances for the family-count experiment."""

import math
from operator import index

import numpy as np

from . import config


JOB_COUNT = config.INITIAL_JOBS + len(config.ARRIVAL_TIMES) * config.JOBS_PER_BATCH
BATCH_IDS = (0,) * config.INITIAL_JOBS + tuple(
    batch
    for batch in range(1, len(config.ARRIVAL_TIMES) + 1)
    for _ in range(config.JOBS_PER_BATCH)
)
NOISE_RADIUS = config.NOISE_SCALE * math.sqrt(3.0)
MEAN_PROCESSING = sum(config.PROCESSING_BOUNDS) / 2.0
MEAN_LOAD = (
    MEAN_PROCESSING * JOB_COUNT + config.MEAN_SETUP * (JOB_COUNT + config.TRAIN_FAMILIES) / 2.0
) / len(config.MACHINE_TYPES)
D_MIN = (1.0 - config.DUE_TIGHTNESS - config.DUE_RANGE / 2.0) * MEAN_LOAD + config.MEAN_SETUP
D_MAX = (1.0 - config.DUE_TIGHTNESS + config.DUE_RANGE / 2.0) * MEAN_LOAD + config.MEAN_SETUP


def _setup_matrix(n_f, beta, rng):
    groups = np.arange(n_f) * config.GROUP_COUNT // n_f
    same_group = groups[:, None] == groups[None, :]
    base = np.where(same_group, 1.0, config.GROUP_COST_BASE ** beta)
    noise = rng.uniform(-NOISE_RADIUS, NOISE_RADIUS, size=(n_f, n_f))
    weights = base * np.exp(beta * noise)

    off_diagonal = ~np.eye(n_f, dtype=bool)
    if n_f > 1:
        weights = config.MEAN_SETUP * weights / weights[off_diagonal].mean()
    np.fill_diagonal(weights, 0.0)
    return weights


def generate_instance(n_f, beta, entropy) -> dict:
    """Generate one JSON-serializable instance from the six specified RNG streams."""
    n_f = index(n_f)
    if not 1 <= n_f <= config.SLOT_COUNT:
        raise ValueError(f"n_f must be between 1 and {config.SLOT_COUNT}")
    beta = float(beta)
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")

    seed_sequence = np.random.SeedSequence(entropy)
    processing, due, family, setup, slot, identity = (
        np.random.default_rng(child) for child in seed_sequence.spawn(6)
    )
    due_chunks = [due.uniform(D_MIN, D_MAX, size=config.INITIAL_JOBS)]
    for arrival in config.ARRIVAL_TIMES:
        batch_min = min(D_MIN, arrival + config.MEAN_SETUP + config.PROCESSING_BOUNDS[1])
        due_chunks.append(due.uniform(batch_min, D_MAX, size=config.JOBS_PER_BATCH))

    return {
        "n_f": n_f,
        "beta": beta,
        "entropy": np.asarray(seed_sequence.entropy).tolist(),
        "p": processing.uniform(*config.PROCESSING_BOUNDS, size=JOB_COUNT).tolist(),
        "d": np.concatenate(due_chunks).tolist(),
        "family": family.integers(1, n_f + 1, size=JOB_COUNT).tolist(),
        "batch": list(BATCH_IDS),
        "arrival": list(config.ARRIVAL_TIMES),
        "machine_type": list(config.MACHINE_TYPES),
        "S": _setup_matrix(n_f, beta, setup).tolist(),
        "slot": (slot.choice(config.SLOT_COUNT, size=n_f, replace=False) + 1).tolist(),
        "R": identity.standard_normal((n_f, config.IDENTITY_DIM)).tolist(),
    }


def train_instance(train_seed, episode) -> dict:
    """Return the instance for an episode in the given training stream."""
    return generate_instance(config.TRAIN_FAMILIES, config.MAIN_BETA, [train_seed, episode])
