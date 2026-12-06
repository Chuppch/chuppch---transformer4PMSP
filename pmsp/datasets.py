"""Regenerate the fixed experiment datasets with python -m pmsp.datasets."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import config
from .instances import generate_instance


FINGERPRINT_FIELDS = (
    ("p", np.float64),
    ("d", np.float64),
    ("family", np.int64),
    ("batch", np.int64),
    ("S", np.float64),
)


def _fingerprint(inst):
    digest = hashlib.sha256()
    for name, dtype in FINGERPRINT_FIELDS:
        field = np.asarray(inst[name], dtype=dtype)
        digest.update(hashlib.sha256(field.tobytes(order="C")).digest())
    return digest.hexdigest()


def _write_json(path, content):
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(content)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_fixed_datasets(data_dir):
    """Write ordered instance lists followed by their SHA-256 manifest."""
    datasets = {
        "dev_main": [
            generate_instance(config.TRAIN_FAMILIES, config.MAIN_BETA, [config.DEV_SEED, i])
            for i in range(config.DEV_COUNT)
        ],
        "holdout_main": [
            generate_instance(n_f, config.MAIN_BETA, [config.HOLDOUT_SEED, n_f, i])
            for n_f in config.TEST_FAMILY_COUNTS
            for i in range(config.TEST_COUNT)
        ],
        "anchor_b0": [
            generate_instance(config.TRAIN_FAMILIES, 0.0, [config.ANCHOR_SEED, i])
            for i in range(config.TEST_COUNT)
        ],
    }
    data_dir = Path(data_dir)
    data_dir.mkdir(exist_ok=True)
    manifest = {}
    for name, instances in datasets.items():
        rows = ",\n".join(json.dumps(inst, separators=(",", ":")) for inst in instances)
        _write_json(data_dir / f"{name}.json", f"[\n{rows}\n]\n")
        manifest[name] = [
            {"entropy": inst["entropy"], "fingerprint": _fingerprint(inst)}
            for inst in instances
        ]
    _write_json(data_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    write_fixed_datasets(Path(__file__).resolve().parents[1] / "data")
