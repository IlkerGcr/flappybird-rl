"""Planner (lec02-03, lec07): online search with the known physics. No learning.

This is the upper reference. It shows how well the game can be played when the
transition model is known, which the RL agents have to do without.

State of the search: (frame, bird y, velocity), built only from the observation.
Nothing hidden is read from the environment. The search looks ahead until the last
pipe on the screen has been passed (at most 71 frames). Pipes are at least 144 px
apart, so a pipe that is not on the screen yet can only reach the bird after that:
inside the horizon nothing is random and the problem is a deterministic search.
On every step the agent runs a depth-first search for a path that survives the whole
horizon, trying first the action the hand-written rule would take, and plays the
first action of that path. States known to lead to a crash are remembered, so each
one is expanded only once.
"""

from __future__ import annotations

import math

import numpy as np

from src.envs import (GROUND_Y, PIPE_WIDTH, PLAYER_HEIGHT, PLAYER_WIDTH, PLAYER_X, VY_MAX,
                      VY_MIN, _is_placeholder, _pipes)

from .base import BaseAgent
from .heuristic import THRESHOLD

PIPE_SPEED = 4  # pixels per frame


def move(y: float, vy: float, action: int) -> tuple[float, float]:
    """Bird position and velocity one frame later (same order as the environment)."""
    if action == 1 and y > -2 * PLAYER_HEIGHT:
        vy = VY_MIN
    elif vy < VY_MAX:
        vy += 1
    return y + min(vy, GROUND_Y - y - PLAYER_HEIGHT), vy


def horizon(pipes) -> int:
    """Frames until the bird has passed every pipe it can see."""
    return max(1, *(math.ceil((x + PIPE_WIDTH - PLAYER_X) / PIPE_SPEED) for x, _, _ in pipes))


def corridor(pipes, frames: int):
    """For each future frame: (lowest allowed y, highest allowed y, gap centre to aim at)."""
    out = []
    for k in range(1, frames + 1):
        low, high = 0.0, GROUND_Y - 1 - PLAYER_HEIGHT - 1e-9  # no ceiling penalty, no ground
        aim = None
        for x, gap_top, gap_bottom in pipes:
            left = int(x - PIPE_SPEED * k)  # pygame.Rect truncates the position
            if left + PIPE_WIDTH <= PLAYER_X:
                continue  # already passed
            if aim is None:
                aim = (gap_top + gap_bottom) / 2
            if left < PLAYER_X + PLAYER_WIDTH:  # the bird overlaps this pipe horizontally
                low, high = max(low, gap_top), min(high, gap_bottom - PLAYER_HEIGHT)
        out.append((low, high, aim))
    return out


class PlannerAgent(BaseAgent):
    name = "planner"

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        return self.search(obs)[0]

    def search(self, obs: np.ndarray) -> tuple[int, bool]:
        """(action to play, can the bird still pass every pipe on the screen?)"""
        pipes = [p for p in _pipes(obs) if not _is_placeholder(p)]
        n_frames = horizon(pipes)
        limits = corridor(pipes, n_frames)
        dead: set = set()
        deepest = [-1, 0]  # if every path crashes, follow the one that survives longest

        def survives(k: int, y: float, vy: float, first: int | None) -> int | None:
            """First action of a surviving path from this state, or None."""
            if k == n_frames:
                return first
            if (k, y, vy) in dead:
                return None
            low, high, aim = limits[k]
            fall_y = y + min(vy + 1, VY_MAX)
            aim = aim if aim is not None else GROUND_Y / 2
            prefer = int(fall_y + PLAYER_HEIGHT / 2 - aim > THRESHOLD)
            for action in (prefer, 1 - prefer):
                y2, vy2 = move(y, vy, action)
                if low <= y2 <= high:
                    found = survives(k + 1, y2, vy2, action if first is None else first)
                    if found is not None:
                        return found
                elif k > deepest[0]:
                    deepest[:] = [k, action if first is None else first]
            dead.add((k, y, vy))
            return None

        action = survives(0, float(obs[9]), float(obs[10]), None)
        return (deepest[1], False) if action is None else (action, True)
