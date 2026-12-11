from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

ACTIVATIONS = ("relu", "sigmoid", "tanh")
SCHEMA = 1

# scikit-learn can swallow Ctrl-C and return a partially trained epoch. Abort
# instead of caching an interrupted epoch as a completed scientific evaluation.
warnings.filterwarnings("error", message="Training interrupted by user.*", category=UserWarning,
                        module=r"sklearn\.neural_network\._multilayer_perceptron")


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    """Atomic checkpoint: a killed process cannot leave a partial result file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", prefix=path.name+".", suffix=".tmp",
                                     dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


@dataclass(frozen=True, order=True)
class Candidate:
    batch_size: int
    activation: str

    def __post_init__(self):
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
            raise ValueError("Batch size must be an integer")
        if not 16 <= self.batch_size <= 1024 or self.activation not in ACTIVATIONS:
            raise ValueError("Candidate outside the assignment search space")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class TrainConfig:
    hidden: int = 64
    learning_rate: float = 0.05
    momentum: float = 0.9
    max_epochs: int = 4000
    min_epochs: int = 100
    window: int = 25
    plateau_windows: int = 5
    abs_tolerance: float = 0.0005
    relative_tolerance: float = 0.002
    threads: int = 1

    def __post_init__(self):
        if self.hidden < 1 or self.learning_rate <= 0 or not 0 <= self.momentum < 1:
            raise ValueError("Invalid network or SGD settings")
        if self.window < 2 or self.min_epochs < 2 * self.window:
            raise ValueError("Need two full loss windows before assessing convergence")
        if self.max_epochs < self.min_epochs or self.plateau_windows < 1:
            raise ValueError("Invalid epoch limits")
        if min(self.abs_tolerance, self.relative_tolerance) < 0 or self.threads < 1:
            raise ValueError("Invalid convergence tolerance or thread count")
