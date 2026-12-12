"""Checks of the individual agents. Run with:  python -m tests.test_agents"""

import tempfile

import numpy as np

from src import evaluate, train
from src.agents import Transition
from src.agents.exploration import EpsilonGreedy
from src.agents.heuristic import FLAP_HEIGHT, HeuristicAgent
from src.agents.linear_q import FEATURE_SETS, LinearQAgent
from src.envs import make_env


def observations(n=300):
    env = make_env(score_limit=20)
    agent = HeuristicAgent()
    obs, _ = env.reset(seed=0)
    out = [obs]
    while len(out) < n:
        obs, _, term, trunc, _ = env.step(agent.act(obs))
        out.append(obs)
        if term or trunc:
            obs, _ = env.reset()
    env.close()
    return out


def test_flap_height():
    """The heuristic's threshold assumes that one flap lifts the bird by 45 px."""
    env = make_env()
    env.reset(seed=0)
    for _ in range(5):
        obs, *_ = env.step(0)
    y0 = obs[9]
    ys = [env.step(int(i == 0))[0][9] for i in range(12)]
    env.close()
    assert y0 - min(ys) == FLAP_HEIGHT == 45
    print("one flap lifts the bird by 45 px")


def test_epsilon_schedule():
    e = EpsilonGreedy(1.0, 0.1, 100, p_flap=0.3, rng=np.random.default_rng(0))
    assert e.epsilon == 1.0
    for _ in range(50):
        e.random_action()
    assert abs(e.epsilon - 0.55) < 1e-12
    for _ in range(100):
        e.random_action()
    assert e.epsilon == 0.1
    always = EpsilonGreedy(1.0, 1.0, 1, p_flap=0.3, rng=np.random.default_rng(0))
    flaps = np.mean([always.random_action() for _ in range(20_000)])
    assert abs(flaps - 0.3) < 0.02
    print("epsilon schedule and p_flap are correct")


def test_linear_q_update():
    """One update against the rule written out by hand, for the three kinds of ending."""
    obs_list = observations()
    s, s2 = obs_list[100], obs_list[101]
    for name, (f, n) in FEATURE_SETS.items():
        assert all(f(o).shape == (n,) and np.abs(f(o)).max() < 6 for o in obs_list)
        for terminated, truncated in ((False, False), (True, False), (False, True)):
            agent = LinearQAgent(name, alpha=0.1, gamma=0.9, exploration=None)
            agent.w = np.random.default_rng(1).normal(size=(2, n))
            w = agent.w.copy()
            bootstrap = 0.0 if terminated else 0.9 * max(w[0] @ f(s2), w[1] @ f(s2))
            delta = 0.1 + bootstrap - w[1] @ f(s)
            agent.update(Transition(s, 1, 0.1, s2, terminated, truncated))
            assert np.allclose(agent.w[1], w[1] + 0.1 * delta * f(s))
            assert np.array_equal(agent.w[0], w[0])  # the other action is untouched
    print("linear Q: update rule is correct, truncation still bootstraps")


def test_runs_are_reproducible():
    with tempfile.TemporaryDirectory() as tmp:
        for agent in ("heuristic", "linear_q"):
            runs = [train.main(["--agent", agent, "--budget", "3000", "--eval-every", "3000",
                                "--eval-score-limit", "5", "--tag", tag, "--out", tmp, "--quiet"])
                    for tag in ("a", "b")]
            logs = [(r / "episodes.csv").read_text() for r in runs]
            assert logs[0] == logs[1], agent
            loaded, _ = evaluate.load_agent(runs[0])
            summary, _ = evaluate.evaluate(loaded, evaluate.VALIDATION_SEEDS, 5)
            last = (runs[0] / "evals.csv").read_text().strip().splitlines()[-1].split(",")
            assert float(last[2]) == summary["mean_score"], agent
    print("same seed gives the same run, and a loaded agent plays like the saved one")


if __name__ == "__main__":
    test_flap_height()
    test_epsilon_schedule()
    test_linear_q_update()
    test_runs_are_reproducible()
