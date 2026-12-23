"""Epsilon-greedy exploration, shared by the agents that learn Q-values.

With probability epsilon the agent takes a random action, which is a flap with
probability p_flap. p_flap only affects these random steps, never the greedy ones.
With p_flap = 0.5 a mostly random bird flies to the ceiling and dies at the first
pipe, so the default is lower (E4 compares the two).
"""

from __future__ import annotations

import argparse

import numpy as np


class EpsilonGreedy:
    """Epsilon falls linearly from eps_start to eps_end over decay_steps, then stays there."""

    def __init__(self, eps_start: float, eps_end: float, decay_steps: int,
                 p_flap: float, rng: np.random.Generator):
        if not (0.0 <= eps_end <= eps_start <= 1.0 and 0.0 <= p_flap <= 1.0):
            raise ValueError("need 0 <= eps_end <= eps_start <= 1 and 0 <= p_flap <= 1")
        self.eps_start, self.eps_end = eps_start, eps_end
        self.decay_steps = decay_steps
        self.p_flap = p_flap
        self.rng = rng
        self.steps = 0

    @staticmethod
    def add_args(parser: argparse.ArgumentParser, eps_decay_frac: float = 0.5,
                 eps_end: float = 0.01) -> None:
        parser.add_argument("--eps-start", type=float, default=1.0)
        parser.add_argument("--eps-end", type=float, default=eps_end)
        parser.add_argument("--eps-decay-frac", type=float, default=eps_decay_frac,
                            help="fraction of the budget over which epsilon falls")
        parser.add_argument("--p-flap", type=float, default=0.1,
                            help="probability of a flap on a random (exploring) step")

    @classmethod
    def from_args(cls, args: argparse.Namespace, rng: np.random.Generator) -> "EpsilonGreedy":
        return cls(args.eps_start, args.eps_end, int(args.eps_decay_frac * args.budget),
                   args.p_flap, rng)

    @property
    def epsilon(self) -> float:
        if self.steps >= self.decay_steps:
            return self.eps_end
        return self.eps_start + (self.eps_end - self.eps_start) * self.steps / self.decay_steps

    def random_action(self) -> int | None:
        """Call once per training step. Returns a random action, or None to act greedily."""
        eps = self.epsilon
        self.steps += 1
        if self.rng.random() < eps:
            return int(self.rng.random() < self.p_flap)
        return None
