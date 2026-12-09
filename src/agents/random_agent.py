"""Random agent: flaps with probability p_flap (0.5 by default). Required baseline.

It ignores the observation and never learns. With p_flap = 0.5 the bird climbs
to the top of the screen and hits the first upper pipe in practically every episode.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .base import BaseAgent


class RandomAgent(BaseAgent):
    name = "random"

    def __init__(self, p_flap: float = 0.5, seed: int = 0):
        if not 0.0 <= p_flap <= 1.0:
            raise ValueError("p_flap must be in [0, 1]")
        self.p_flap = p_flap
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def add_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--p-flap", type=float, default=0.5,
                            help="probability of flapping on each frame")

    @classmethod
    def from_args(cls, args: argparse.Namespace, seed: int) -> "RandomAgent":
        return cls(p_flap=args.p_flap, seed=seed)

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        # The policy is random by definition, also when explore=False.
        return int(self.rng.random() < self.p_flap)

    def save(self, path: str | Path) -> None:
        Path(path, "agent.json").write_text(json.dumps({"p_flap": self.p_flap}))

    def load(self, path: str | Path) -> None:
        self.p_flap = json.loads(Path(path, "agent.json").read_text())["p_flap"]
