# Reinforcement Learning on Flappy Bird

**CMP4501 Introduction to Artificial Intelligence and Expert Systems · Fall 2026

  Hüseyin İlker Göçer (2364087) · Mehmet Taha Doğan (2200299) · İbrahim Umut Üstündağ

>  This README will become the project report.

We compare reinforcement learning methods from the course on
[`FlappyBird-v0`](https://github.com/markub3327/flappy-bird-gymnasium):
model-based RL, tabular Q-learning, approximate (linear) Q-learning and DQN,
against a random agent and a hand-written heuristic.

## 1. Environment and problem
_TODO: observations, actions, goal, MDP formulation._

## 2. Method
_TODO: update rule of each method, with equations._

## 3. Reward and penalty design
_TODO_

## 4. Exploration
_TODO_

## 5. Experiments and comparisons
_TODO_

## 6. Results
_TODO_

## 7. Failure analysis
_TODO_

## 8. Videos
_TODO: early, middle and final stages of training._

## 9. How to run

Requires Python 3.13 (other recent versions may work).

```bash
git clone https://github.com/IlkerGcr/flappybird-rl.git
cd flappybird-rl
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Train** one agent with one seed (the budget is in environment steps):

```bash
python -m src.train --agent random --seed 0 --budget 200000
python -m src.train --agent linear_q --features derived --seed 0 --budget 300000
python -m src.train --agent random --help        # shared and agent-specific options
```

This writes `runs/<run name>/`: `config.json`, `episodes.csv` (one row per
episode), `evals.csv` (greedy evaluation on the validation seeds every
`--eval-every` steps), `checkpoints/` and `summary.json`.

**Evaluate** a trained run greedily on the 100 test seeds (same seeds for every agent):

```bash
python -m src.evaluate --run runs/random_s0 --split test --score-limit 200
python -m src.evaluate --run runs/random_s0 --split test --pipe-gap 90   # generalisation
```

The summary goes to `results/eval/*.json`.

**Tests**

```bash
python -m tests.test_envs
python -m tests.test_ground_truth
python -m tests.test_pipeline
python -m tests.test_agents
```

_TODO: one command that runs every experiment (`src/run_all.py`)._

## 10. Conclusion and limitations
_TODO_

## AI use declaration
_TODO_
