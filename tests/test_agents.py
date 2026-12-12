"""Checks of the individual agents. Run with:  python -m tests.test_agents"""

import tempfile

import numpy as np
import torch

from src import evaluate, train
from src.agents import Transition
from src.agents.dqn import DQNAgent, ReplayBuffer
from src.agents.exploration import EpsilonGreedy
from src.agents.heuristic import FLAP_HEIGHT, HeuristicAgent
from src.agents.linear_q import FEATURE_SETS, LinearQAgent
from src.agents.planner import PlannerAgent, corridor, move
from src.envs import _is_placeholder, _pipes, make_env
from src.fatal_decisions import after, hits_pipe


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


def test_learning_rate_schedule():
    agent = LinearQAgent("derived", alpha=0.1, gamma=0.9, exploration=None, alpha_decay=10)
    obs = observations(41)
    rates = []
    for i in range(40):
        rates.append(agent.alpha)
        agent.update(Transition(obs[i], 0, 0.1, obs[i + 1], False, False))
    assert np.allclose(rates, [0.1 * 10 / (10 + t) for t in range(40)])
    print("linear Q: learning rate follows alpha * K / (K + t)")


def test_planner():
    """The planner's copy of the physics against the environment, then its play."""
    env = make_env()
    rng = np.random.default_rng(0)
    for seed in range(40):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            action = int(rng.random() < 0.08)
            y, vy = move(obs[9], obs[10], action)
            low, high, _ = corridor([p for p in _pipes(obs) if not _is_placeholder(p)], 1)[0]
            obs, _, done, _, _ = env.step(action)
            assert abs(obs[9] - y) < 1e-9
            if y >= 0:  # the planner also avoids the ceiling, which does not kill
                assert (low <= y <= high) == (not done)
            if not done:  # the environment sets the velocity to 0 after a crash
                assert obs[10] == vy
    env.close()
    summary, _ = evaluate.evaluate(PlannerAgent(), range(30_000, 30_005), 30)
    assert summary["deaths"] == 0
    print("planner: physics matches the environment, no deaths in 5 episodes of 30 pipes")


def test_fatal_decisions():
    """The analysis predicts the next frame and the crashes into a pipe like the environment."""
    env = make_env()
    rng = np.random.default_rng(0)
    compared = crashes = 0
    for seed in range(60):
        obs, _ = env.reset(seed=seed)
        agent, died = HeuristicAgent(), False
        while not died:
            action = agent.act(obs) if rng.random() < 0.9 else int(rng.random() < 0.1)
            predicted = after(obs, action)
            obs, _, died, _, info = env.step(action)
            if died and info["death_cause"] == "ground":
                continue
            assert hits_pipe(predicted) == died
            crashes += died
            if not died and np.array_equal(predicted[[1, 4, 7]], obs[[1, 4, 7]]):
                assert np.allclose(predicted[:11], obs[:11])  # no pipe appeared or left
                compared += 1
    env.close()
    assert compared > 1000 and crashes > 20
    print(f"fatal decisions: {compared} predicted frames and {crashes} crashes match")


def test_replay_buffer():
    buf = ReplayBuffer(5, 1)
    for i in range(8):
        buf.add([i], i % 2, i, [i + 1], i == 7)
    assert buf.size == 5 and sorted(buf.x[:, 0]) == [3, 4, 5, 6, 7]  # oldest overwritten
    x, a, r, x2, term = buf.sample(200, np.random.default_rng(0))
    assert (x[:, 0] == r).all() and (x2[:, 0] == x[:, 0] + 1).all()  # rows stay together
    assert ((term == 1) == (r == 7)).all() and (a == r.long() % 2).all()
    print("replay buffer overwrites the oldest and keeps transitions intact")


def make_dqn(target_update):
    eps = EpsilonGreedy(0.0, 0.0, 1, 0.0, np.random.default_rng(0))
    return DQNAgent("derived", hidden=16, lr=1e-2, gamma=0.9, buffer_size=100, batch_size=8,
                    target_update=target_update, learning_starts=8, exploration=eps,
                    rng=np.random.default_rng(0), seed=0)


def test_dqn_targets():
    agent = make_dqn(target_update=10)
    with torch.no_grad():
        for p in agent.target.parameters():  # make target and online network different
            p.add_(0.1)
    x2, r = torch.randn(6, 5), torch.arange(6.0)
    term = torch.tensor([0.0, 1, 0, 1, 0, 0])
    y = agent.targets(r, x2, term)
    q = agent.target(x2).detach()
    for i in range(6):
        expected = r[i] + (0 if term[i] else 0.9 * max(q[i]))
        assert abs(y[i] - expected) < 1e-5

    obs = observations(40)
    for target_update in (10, 0):
        agent = make_dqn(target_update)
        for i in range(19):
            agent.update(Transition(obs[i], 0, 0.1, obs[i + 1], False, False))
        same = all(torch.equal(a, b) for a, b in
                   zip(agent.net.parameters(), agent.target.parameters()))
        assert same == (target_update == 0)  # the target network lags, unless it is removed
        if target_update:
            agent.update(Transition(obs[19], 0, 0.1, obs[20], False, True))
            assert agent.buffer.terminated.sum() == 0  # truncation is not termination
            assert all(torch.equal(a, b) for a, b in
                       zip(agent.net.parameters(), agent.target.parameters()))
    print("DQN: targets, termination and target network copies are correct")


def test_runs_are_reproducible():
    with tempfile.TemporaryDirectory() as tmp:
        for agent in ("heuristic", "linear_q", "dqn"):
            runs = [train.main(["--agent", agent, "--budget", "3000", "--eval-every", "3000",
                                "--eval-score-limit", "5", "--tag", tag, "--out", tmp, "--quiet"])
                    for tag in ("a", "b")]
            logs = [(r / "episodes.csv").read_text() for r in runs]
            assert logs[0] == logs[1], agent
            loaded, _ = evaluate.load_agent(runs[0], "final")
            summary, _ = evaluate.evaluate(loaded, evaluate.VALIDATION_SEEDS, 5)
            last = (runs[0] / "evals.csv").read_text().strip().splitlines()[-1].split(",")
            assert float(last[2]) == summary["mean_score"], agent
    print("same seed gives the same run, and a loaded agent plays like the saved one")


if __name__ == "__main__":
    test_flap_height()
    test_epsilon_schedule()
    test_linear_q_update()
    test_learning_rate_schedule()
    test_planner()
    test_fatal_decisions()
    test_replay_buffer()
    test_dqn_targets()
    test_runs_are_reproducible()
