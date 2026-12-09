"""Environment setup shared by every agent.

Everything here is a pure function of the raw 12-value observation, so every
agent, the plots and the failure analysis compute the same quantities the same way.

Raw observation (use_lidar=False, normalize_obs=False), in pixels:
    index 0-2   pipe A: x, gap top y, gap bottom y
    index 3-5   pipe B: x, gap top y, gap bottom y
    index 6-8   pipe C: x, gap top y, gap bottom y
    index 9     bird y (top edge; the y axis points down)
    index 10    bird vertical velocity (negative = moving up)
    index 11    bird rotation
Pipes are sorted by x. A pipe that has not entered the screen yet is reported
as (288, 0, 512), a placeholder. The environment calls pipe A "the last pipe",
but it is usually the pipe the bird is still approaching, so it must not be
used blindly: see target_pipes().
"""

from __future__ import annotations

from dataclasses import dataclass

import flappy_bird_gymnasium  # noqa: F401  (registers FlappyBird-v0)
import gymnasium as gym
import numpy as np

# Constants of flappy-bird-gymnasium 0.4.0 (checked in its source code).
SCREEN_WIDTH = 288
SCREEN_HEIGHT = 512
PLAYER_X = int(SCREEN_WIDTH * 0.2)  # 57, fixed
PLAYER_WIDTH = 34
PLAYER_HEIGHT = 24
PIPE_WIDTH = 52
PIPE_HEIGHT = 320
GROUND_Y = SCREEN_HEIGHT * 0.79  # 404.48
PLACEHOLDER_PIPE = (SCREEN_WIDTH, 0.0, SCREEN_HEIGHT)

# Vertical velocity is an integer in [-9, 10]: a flap sets it to -9, gravity adds 1
# per frame up to 10. (The environment defines PLAYER_MIN_VEL_Y = -8 but never uses it.)
VY_MIN, VY_MAX = -9, 10
# Gap top edge is one of these 8 values (gap bottom = top + pipe_gap), so the
# difference between two consecutive gap centres is a multiple of 10 in [-70, 70].
GAP_TOPS = tuple(range(100, 171, 10))

# Rewards given by the environment. They overwrite each other, they are not summed.
R_ALIVE, R_PIPE, R_DEATH, R_CEILING = 0.1, 1.0, -1.0, -0.5

DEATH_CAUSES = ("ground", "upper_pipe", "lower_pipe", "unknown")


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Features:
    """Derived features, all in pixels (y axis points down)."""

    dx: float  # pipe's left edge minus bird's left edge; negative while inside the pipe
    dy: float  # bird centre minus gap centre; positive = bird is below the centre
    vy: float  # vertical velocity; negative = moving up
    dy2: float  # next gap centre minus target gap centre; 0 if the next pipe is not visible
    next_visible: bool  # is the pipe after the target already on the screen?
    bird_y: float  # bird's top edge
    gap_top: float  # target gap, top edge
    gap_bottom: float  # target gap, bottom edge

    def as_array(self) -> np.ndarray:
        """[dx, dy, vy, dy2, next_visible].

        next_visible is included because dy2 = 0 is ambiguous: it is also the real
        value when two consecutive gaps have the same height (1 pipe in 8).
        """
        return np.array(
            [self.dx, self.dy, self.vy, self.dy2, float(self.next_visible)], dtype=np.float64
        )


def _pipes(obs: np.ndarray) -> list[tuple[float, float, float]]:
    return [tuple(float(v) for v in obs[i : i + 3]) for i in (0, 3, 6)]


def _is_placeholder(pipe: tuple[float, float, float]) -> bool:
    return pipe[1] == PLACEHOLDER_PIPE[1] and pipe[2] == PLACEHOLDER_PIPE[2]


def target_pipes(obs: np.ndarray):
    """Return (target pipe, next pipe or None).

    The target is the first real pipe whose right edge the bird has not passed
    yet, i.e. pipe_x + PIPE_WIDTH > PLAYER_X. That is the pipe the bird can
    still collide with.
    """
    real = [p for p in _pipes(obs) if not _is_placeholder(p)]
    ahead = [p for p in real if p[0] + PIPE_WIDTH > PLAYER_X]
    if not ahead:  # should not happen in FlappyBird-v0
        raise ValueError(f"no pipe ahead of the bird: {obs}")
    target = ahead[0]
    nxt = ahead[1] if len(ahead) > 1 else None
    return target, nxt


def gap_centre(pipe: tuple[float, float, float]) -> float:
    return (pipe[1] + pipe[2]) / 2.0


def features(obs: np.ndarray) -> Features:
    target, nxt = target_pipes(obs)
    bird_y = float(obs[9])
    bird_centre = bird_y + PLAYER_HEIGHT / 2.0
    return Features(
        dx=target[0] - PLAYER_X,
        dy=bird_centre - gap_centre(target),
        vy=float(obs[10]),
        dy2=(gap_centre(nxt) - gap_centre(target)) if nxt is not None else 0.0,
        next_visible=nxt is not None,
        bird_y=bird_y,
        gap_top=target[1],
        gap_bottom=target[2],
    )


# --------------------------------------------------------------------------- #
# Death cause
# --------------------------------------------------------------------------- #
def death_cause(terminal_obs: np.ndarray) -> str:
    """Why the episode ended, from the observation returned with terminated=True.

    The ceiling never kills the bird (it only gives -0.5 per frame), so a death is
    always the ground, the upper pipe or the lower pipe.
    """
    f = features(terminal_obs)
    if f.bird_y + PLAYER_HEIGHT >= GROUND_Y - 1:
        return "ground"
    if f.bird_y < f.gap_top:
        return "upper_pipe"
    if f.bird_y + PLAYER_HEIGHT > f.gap_bottom:
        return "lower_pipe"
    return "unknown"


# --------------------------------------------------------------------------- #
# Reward variants
# --------------------------------------------------------------------------- #
REWARD_TYPES = ("default", "sparse", "pbrs")


class RewardWrapper(gym.Wrapper):
    """Changes the training reward. Evaluation always uses the default reward.

    default : environment reward (+0.1 alive, +1 pipe, -1 death, -0.5 above the screen)
    sparse  : same, but 0 instead of +0.1 for staying alive
    pbrs    : default + potential-based shaping F = gamma * Phi(s') - Phi(s),
              Phi(s) = -w * |dy| / SCREEN_HEIGHT, and Phi = 0 in terminal states
              (Ng, Harada and Russell, 1999). This does not change the optimal policy.
    The original reward is kept in info["env_reward"] for every reward type, so
    logs can always report the return under the environment's own reward.

    Notes on pbrs:
    - gamma must be the agent's discount factor, otherwise the policy guarantee is lost.
    - With w = 1 the shaping term is tiny (median |F| ~ 0.008 against +0.1 for staying
      alive), so w has to be chosen in the pilot (e.g. 10-30) or swept.
    - Because Phi <= 0 and Phi(terminal) = 0, the shaping term on the death step is
      -Phi(s) = +w|dy|/512: dying far from the gap is penalised less. The shaped return
      is still G - Phi(s0), so the optimal policy is unchanged, but early learning can
      look odd. Truncation (score limit) does not reset Phi.
    """

    def __init__(self, env, reward_type="default", gamma=None, shaping_weight=1.0):
        super().__init__(env)
        if reward_type not in REWARD_TYPES:
            raise ValueError(f"reward_type must be one of {REWARD_TYPES}")
        if reward_type == "pbrs" and gamma is None:
            raise ValueError("pbrs needs gamma: pass the agent's discount factor")
        self.reward_type = reward_type
        self.gamma = gamma
        self.w = shaping_weight
        self._last_obs = None

    def _phi(self, obs) -> float:
        return -self.w * abs(features(obs).dy) / SCREEN_HEIGHT

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["env_reward"] = reward
        if self.reward_type == "sparse" and reward == R_ALIVE:
            reward = 0.0
        elif self.reward_type == "pbrs":
            phi_next = 0.0 if terminated else self._phi(obs)
            reward = reward + self.gamma * phi_next - self._phi(self._last_obs)
        self._last_obs = obs
        return obs, reward, terminated, truncated, info


class RawObservation(gym.ObservationWrapper):
    """Return the raw observation as float64 (the environment mixes ints and floats)."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(12,), dtype=np.float64)

    def observation(self, obs):
        return np.asarray(obs, dtype=np.float64)


class EpisodeInfo(gym.Wrapper):
    """Adds the death cause to info when the bird dies."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated:
            info["death_cause"] = death_cause(obs)
        return obs, reward, terminated, truncated, info


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def make_env(
    score_limit: int | None = None,
    pipe_gap: int = 100,
    reward_type: str = "default",
    gamma: float | None = None,
    shaping_weight: float = 1.0,
    render_mode: str | None = None,
) -> gym.Env:
    """FlappyBird-v0 with the settings every experiment shares.

    use_lidar=False also switches off the hidden -0.5 "too close" penalty of the LIDAR mode.
    score_limit ends the episode with truncated=True (not terminated) when reached.
    gamma is only used by reward_type="pbrs" and must be the agent's discount factor:
    train.py passes the same --gamma value to both.
    """
    env = gym.make(
        "FlappyBird-v0",
        use_lidar=False,
        normalize_obs=False,
        pipe_gap=pipe_gap,
        score_limit=score_limit,
        render_mode=render_mode,
        disable_env_checker=True,
    )
    env = RawObservation(env)
    env = EpisodeInfo(env)
    # Always applied (also for "default") so that info["env_reward"] exists in every run.
    env = RewardWrapper(env, reward_type, gamma, shaping_weight)
    return env
