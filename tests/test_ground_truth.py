"""Cross-checks src/envs.py against the environment's internal state.

Put this file in tests/ and run:  python -m tests.test_ground_truth

The observation is all the agents see, but env.unwrapped holds the real pipe
list and the bird's rectangle. These tests compare target_pipes() and
death_cause() with that ground truth, using policies that die in each of the
three ways (always flap -> upper pipe, never flap -> ground, rare flaps -> all three).
"""

import numpy as np
import pygame

from src.envs import (
    PIPE_HEIGHT,
    PIPE_WIDTH,
    PLAYER_HEIGHT,
    PLAYER_WIDTH,
    PLAYER_X,
    make_env,
    target_pipes,
)


POLICIES = {
    "never_flap": lambda obs, rng: 0,
    "always_flap": lambda obs, rng: 1,
    "flap_p0.1": lambda obs, rng: int(rng.random() < 0.1),
}


def true_death_cause(u) -> str:
    """Same checks, in the same order, as FlappyBirdEnv._check_crash()."""
    if u._player_y + PLAYER_HEIGHT >= u._ground["y"] - 1:
        return "ground"
    bird = pygame.Rect(u._player_x, u._player_y, PLAYER_WIDTH, PLAYER_HEIGHT)
    for up, low in zip(u._upper_pipes, u._lower_pipes):
        if bird.colliderect(pygame.Rect(up["x"], up["y"], PIPE_WIDTH, PIPE_HEIGHT)):
            return "upper_pipe"
        if bird.colliderect(pygame.Rect(low["x"], low["y"], PIPE_WIDTH, PIPE_HEIGHT)):
            return "lower_pipe"
    return "none"


def true_target_x(u) -> float:
    return min(p["x"] for p in u._upper_pipes if p["x"] + PIPE_WIDTH > PLAYER_X)


def test_against_ground_truth(episodes=100):
    env = make_env(score_limit=50)
    seen = set()
    for name, policy in POLICIES.items():
        for ep in range(episodes):
            obs, _ = env.reset(seed=ep)
            rng = np.random.default_rng(ep)
            done = False
            while not done:
                obs, _, term, trunc, info = env.step(policy(obs, rng))
                done = term or trunc
                assert target_pipes(obs)[0][0] == true_target_x(env.unwrapped), (name, ep)
            if term:
                cause = info["death_cause"]
                assert cause == true_death_cause(env.unwrapped), (name, ep, cause)
                seen.add(cause)
    assert seen == {"ground", "upper_pipe", "lower_pipe"}, seen
    print(f"target pipe and death cause match the ground truth; causes covered: {sorted(seen)}")


if __name__ == "__main__":
    test_against_ground_truth()
