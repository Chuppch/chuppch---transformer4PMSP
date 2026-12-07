"""Build the four state representations from an instance and observation."""

import numpy as np

from . import config
from .instances import D_MAX


def state_rows(inst, obs, arm) -> np.ndarray:
    """Return float64 job rows followed by machine rows, before any FRE encoding."""
    if arm not in ("A0", "A1", "A2", "A3"):
        raise ValueError(f"unknown experiment arm: {arm!r}")

    jobs = np.asarray(obs["jobs"], dtype=np.intp)
    processing = np.asarray(inst["p"], dtype=np.float64)[jobs]
    due = np.asarray(inst["d"], dtype=np.float64)[jobs]
    job_rows = np.column_stack((processing, due)) / D_MAX

    availability = np.asarray(obs["tau"], dtype=np.float64) / D_MAX
    speeds = [1.0 / config.PROCESSING_FACTORS[kind] for kind in inst["machine_type"]]
    machine_rows = np.column_stack((availability, speeds))
    base = np.vstack((job_rows, machine_rows))

    job_families = np.asarray(inst["family"], dtype=np.intp)[jobs]
    machine_families = np.asarray(obs["last"], dtype=np.intp)
    families = np.concatenate((job_families, machine_families))

    if arm == "A0":
        return np.column_stack((base, families / config.SLOT_COUNT))

    if arm == "A1":
        slots = np.asarray(inst["slot"], dtype=np.intp) - 1
        setup_grid = np.zeros((config.SLOT_COUNT, config.SLOT_COUNT), dtype=np.float64)
        setup_grid[np.ix_(slots, slots)] = np.asarray(inst["S"], dtype=np.float64) / config.MEAN_SETUP

        one_hot = np.zeros((len(families), config.SLOT_COUNT), dtype=np.float64)
        known_rows = np.flatnonzero(families)
        one_hot[known_rows, slots[families[known_rows] - 1]] = 1.0
        flat_setup = np.broadcast_to(setup_grid.ravel(), (len(families), setup_grid.size))
        return np.column_stack((base, one_hot, flat_setup))

    current_family = machine_families[obs["m"]]
    local_costs = np.zeros(len(families), dtype=np.float64)
    if current_family:
        known = families != 0
        setup = np.asarray(inst["S"], dtype=np.float64)
        local_costs[known] = setup[current_family - 1, families[known] - 1] / config.MEAN_SETUP

    same_family = families == current_family
    return np.column_stack((base, local_costs, same_family))
