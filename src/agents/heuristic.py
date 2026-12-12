"""Hand-written controller that uses the bird's position and velocity. No learning.

Rule: flap if, without a flap, the bird's centre would be more than 22.5 px below
the centre of the target gap on the next frame.

The threshold comes from the physics and was not tuned on scores. A flap sets the
velocity to -9 and gravity adds 1 per frame, so one flap lifts the bird by
9 + 8 + ... + 1 = 45 px. Flapping half of that below the centre makes the bird
swing about 22.5 px to each side of it. The bird is 24 px tall, so this leaves
about 15 px of room above and below in a 100 px gap.

The rule looks only at the target pipe. It ignores the height of the pipe after it
(dy2), so it cannot prepare for a large step down between two gaps.
"""

from __future__ import annotations

import numpy as np

from src.envs import VY_MAX, features

from .base import BaseAgent

FLAP_HEIGHT = sum(range(1, 10))  # 45 px, rise of a single flap
THRESHOLD = FLAP_HEIGHT / 2  # 22.5 px below the gap centre


class HeuristicAgent(BaseAgent):
    name = "heuristic"

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        f = features(obs)
        next_dy = f.dy + min(f.vy + 1, VY_MAX)  # one frame of free fall
        return int(next_dy > THRESHOLD)
