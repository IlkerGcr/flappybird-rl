"""Common interface that every agent implements.

train.py and evaluate.py only talk to agents through these methods, so all
agents are trained and evaluated in exactly the same way.

Adding an agent:
1. Subclass BaseAgent, set `name`, implement act() and whatever else it needs.
2. Put its own hyperparameters in add_args() and read them in from_args().
3. Register it in AGENTS in src/agents/__init__.py.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Transition:
    """One environment step (s, a, r, s')."""

    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    terminated: bool  # the bird died: do not bootstrap from next_obs
    truncated: bool  # score limit reached: the episode stops, but still bootstrap


class BaseAgent:
    """Base class for all agents."""

    name: str = "base"

    # ------------------------------------------------------------------ #
    # Construction from the command line
    # ------------------------------------------------------------------ #
    @staticmethod
    def add_args(parser: argparse.ArgumentParser) -> None:
        """Add this agent's own hyperparameters to train.py's parser."""

    @classmethod
    def from_args(cls, args: argparse.Namespace, seed: int) -> "BaseAgent":
        """Build the agent from parsed arguments.

        args also holds the shared settings (gamma, ...). seed must be used for
        every random number the agent draws, so a run can be repeated exactly.
        evaluate.py calls this with the arguments stored in the run's config.json.
        """
        return cls()

    # ------------------------------------------------------------------ #
    # Acting and learning
    # ------------------------------------------------------------------ #
    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        """Return an action (0 = do nothing, 1 = flap).

        explore=False is used during evaluation and must give the greedy action.
        """
        raise NotImplementedError

    def update(self, transition: Transition) -> None:
        """Learn from one transition. Agents that do not learn leave this empty."""

    def end_episode(self) -> None:
        """Called after every complete training episode (epsilon decay, re-planning, ...)."""

    def stats(self) -> dict:
        """Values written to the episode log, e.g. {"epsilon": 0.3, "alpha": 0.1}."""
        return {}

    # ------------------------------------------------------------------ #
    # Saving
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        """Save everything needed to reload the agent. path is a directory
        (train.py creates it); the agent chooses the file names inside it."""

    def load(self, path: str | Path) -> None:
        """Load an agent saved with save() into this (freshly built) agent."""
