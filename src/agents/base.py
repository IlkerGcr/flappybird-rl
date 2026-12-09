"""Common interface that every agent implements.

train.py and evaluate.py only talk to agents through these methods, so all
agents are trained and evaluated in exactly the same way.
"""

from __future__ import annotations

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

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        """Return an action (0 = do nothing, 1 = flap).

        explore=False is used during evaluation and must give the greedy action.
        """
        raise NotImplementedError

    def update(self, transition: Transition) -> None:
        """Learn from one transition. Agents that do not learn leave this empty."""

    def end_episode(self) -> None:
        """Called after every training episode (epsilon decay, re-planning, ...)."""

    def save(self, path: str | Path) -> None:
        """Save everything needed to reload the agent."""

    def load(self, path: str | Path) -> None:
        """Load an agent saved with save()."""
