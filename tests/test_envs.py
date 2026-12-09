"""Checks for src/envs.py. Run with:  python -m tests.test_envs"""

import numpy as np

from src.envs import PIPE_WIDTH, PLAYER_X, features, make_env, target_pipes


def simple_policy(obs):
    """Only used to get past a few pipes in these tests (not the project's heuristic)."""
    f = features(obs)
    return int(f.dy > 10 and f.vy >= 0)


def test_target_switches_only_after_the_pipe_is_passed(episodes=20):
    env = make_env(score_limit=30)
    switches = 0
    for ep in range(episodes):
        obs, info = env.reset(seed=ep)
        prev_target, prev_score = target_pipes(obs)[0], 0
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(simple_policy(obs))
            done = term or trunc
            target = target_pipes(obs)[0]
            if target[1:] != prev_target[1:] or target[0] > prev_target[0] + 10:
                # the old target must now be behind the bird
                old_x_now = prev_target[0] - 4  # pipes move 4 px per frame
                assert old_x_now + PIPE_WIDTH <= PLAYER_X, (prev_target, target)
                switches += 1
            prev_target = target
            prev_score = info["score"]
    assert switches > 0
    print(f"target switch check passed ({switches} switches)")


def test_death_causes_are_known(episodes=200):
    env = make_env()
    counts = {}
    for ep in range(episodes):
        env.reset(seed=1000 + ep)
        rng = np.random.default_rng(ep)
        done = False
        while not done:
            _, _, term, trunc, info = env.step(int(rng.random() < 0.5))
            done = term or trunc
        cause = info["death_cause"]
        counts[cause] = counts.get(cause, 0) + 1
    assert "unknown" not in counts, counts
    print(f"random agent death causes over {episodes} episodes: {counts}")


def test_score_limit_truncates():
    env = make_env(score_limit=3)
    obs, _ = env.reset(seed=0)
    term = trunc = False
    while not (term or trunc):
        obs, _, term, trunc, info = env.step(simple_policy(obs))
    assert trunc and not term and info["score"] == 3, (term, trunc, info)
    print("score limit gives truncated=True, terminated=False")


def test_reward_wrapper():
    # env_reward is logged for every reward type, including the default one
    for reward_type, gamma in (("default", None), ("sparse", None), ("pbrs", 0.99)):
        env = make_env(reward_type=reward_type, gamma=gamma)
        obs, _ = env.reset(seed=0)
        _, reward, _, _, info = env.step(0)
        assert "env_reward" in info, reward_type
        if reward_type == "default":
            assert reward == info["env_reward"]
    # pbrs refuses to run without the agent's gamma
    try:
        make_env(reward_type="pbrs")
    except ValueError:
        pass
    else:
        raise AssertionError("pbrs without gamma should raise")
    # the feature vector carries the next_visible flag
    assert features(obs).as_array().shape == (5,)
    print("reward wrapper and feature vector checks passed")


if __name__ == "__main__":
    test_target_switches_only_after_the_pipe_is_passed()
    test_death_causes_are_known()
    test_score_limit_truncates()
    test_reward_wrapper()
