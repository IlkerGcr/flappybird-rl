# Reinforcement Learning on Flappy Bird

**CMP4501 Introduction to Artificial Intelligence and Expert Systems · Fall 2026

  Hüseyin İlker Göçer (2364087) · Mehmet Taha Doğan (2200299) · İbrahim Umut Üstündağ

>  This README will become the project report.

We compare reinforcement learning methods from the course on
[`FlappyBird-v0`](https://github.com/markub3327/flappy-bird-gymnasium):
model-based RL, tabular Q-learning, approximate (linear) Q-learning and DQN,
against a random agent and a hand-written heuristic.

## 1. Environment and problem

A bird flies through gaps between pipes. The pipes move left by 4 px per frame, gravity
pulls the bird down, and the only control is a flap. The goal is to pass as many pipes as
possible. The game has no natural end: a good enough player could play forever.

<p align="center"><img src="results/figures/check_target_pipe.png" width="850"
alt="Five frames with the target pipe and the distance dy drawn on them"></p>

*The pipe the bird has to pass next (red) and the vertical distance `dy` from the bird's
centre to the centre of its gap (yellow). Checked against the environment's internal state in
[`tests/test_ground_truth.py`](tests/test_ground_truth.py).*

### What the agent sees and does

| | |
|---|---|
| **Observation** | 12 numbers: for 3 pipes the x position, gap top and gap bottom; the bird's height, vertical velocity and rotation (`use_lidar=False`, raw pixels) |
| **Actions** | 0 = do nothing, 1 = flap |
| **Physics** | A flap sets the velocity to −9 px/frame, gravity adds 1 per frame up to +10. One flap lifts the bird 45 px |
| **Pipes** | Gap of 100 px. Its height is drawn uniformly from 8 values (10 px apart), so two gaps in a row differ by at most 70 px. A new pipe arrives every 37.7 frames on average |
| **End** | The bird hits a pipe or the ground. We also stop an episode at a score limit (100 pipes in training, 500 in the final tests) |

Two details of the environment mattered for our design:

- **The "next pipe" in the observation is often not the pipe the bird has to pass.** The bird
  can still hit a pipe that the environment already calls "last". We therefore compute the
  *target pipe* ourselves: the first pipe whose right edge the bird has not passed yet.
- **Touching the ceiling does not kill the bird**, it costs −0.5 per frame. So the bird dies in
  three ways: upper pipe, lower pipe, ground.

### As a Markov decision process

$$M = (S, A, T, R, \gamma)$$

- **States $S$.** The true state is the bird's height $y$, its velocity $v_y$ and the position and
  gap height of every pipe. Heights and velocities are integers and pipes move on a 4 px grid, so
  the true MDP is finite, but far too large for a plain table.
- **Actions $A$** = {nothing, flap}.
- **Transitions $T$.** The physics is deterministic. The only random event is the gap height of a
  new pipe.
- **Rewards $R$.** See [section 3](#3-reward-and-penalty-design).
- **Discount $\gamma = 0.99$.** Rewards about $1/(1-\gamma) = 100$ frames ahead still count, which is
  2 to 3 pipes. With $\gamma = 0.9$ the horizon would be 10 frames, less than one pipe. We test this in E8.
- **Termination.** Dying ends the episode and the value after it is 0. Reaching the score limit only
  *truncates* it: the bird could have continued, so the target still uses the value of the next state.

**What the agents use instead of the true state.** We derive five features from the observation
([`src/envs.py`](src/envs.py)):

| Feature | Meaning |
|---|---|
| `dx` | horizontal distance to the target pipe (negative while inside it) |
| `dy` | bird centre minus gap centre (positive = the bird is too low) |
| `vy` | vertical velocity |
| `dy2` | height of the next gap minus height of the target gap |
| `next_visible` | is the next pipe on the screen yet? |

The bird's absolute height is left out. This hides how close the ground and the ceiling are, so the
Markov property holds only approximately, but every gap then looks the same to the agent and it has
much less to learn.

## 2. Method

The methods go from simple to complex, and each one addresses a limit of the one before it.

| Method | Learns? | Uses | Lecture |
|---|---|---|---|
| Random | no | nothing (flaps with probability 0.5) | – |
| Heuristic | no | `dy`, `vy` | – |
| Model-based RL | yes | discretized state | lec06–08 |
| Tabular Q-learning | yes | discretized state | lec08 |
| Linear Q-learning | yes | features | lec09 |
| DQN | yes | features | lec09 |
| Planner | no | the known physics | lec02–03, lec07 |

All learning algorithms are our own code. PyTorch is used only for the neural network and its
gradients.

### References that do not learn

**Heuristic** ([`heuristic.py`](src/agents/heuristic.py)). Flap if, without a flap, the bird would be
more than 22.5 px below the gap centre on the next frame:

$$\text{flap} \iff dy + \min(v_y + 1,\ 10) > 22.5$$

22.5 px is half the height of one flap, so the bird swings symmetrically around the gap centre. We
fixed the rule from the physics before running any RL experiment and did not tune it on scores.

**Planner** ([`planner.py`](src/agents/planner.py)). It knows the physics exactly and searches for a
sequence of flaps that survives until every visible pipe has been passed (depth-first search over
(frame, $y$, $v_y$), at most 71 frames ahead). It uses only what is on the screen, not the hidden
future pipes. It is not a competitor: it shows how well the game can be played when the model is known,
while the RL agents have to learn from experience.

### Model-based RL and tabular Q-learning

_To be written together with their results._

### Linear Q-learning

([`linear_q.py`](src/agents/linear_q.py)) A table learns every cell separately. Linear Q-learning
replaces it with a weighted sum of features, so what is learned in one state carries over to similar ones:

$$Q(s,a) = w_a^\top f(s)$$

After each transition $(s, a, r, s')$, with $d = 1$ if the bird died and 0 otherwise:

$$\delta = r + \gamma\,(1 - d)\,\max_{a'} Q(s', a') - Q(s, a), \qquad w_a \leftarrow w_a + \alpha_t\,\delta\,f(s)$$

$w_a$ is the weight vector of action $a$, $\delta$ the TD error and $\alpha_t$ the learning rate. The
feature vector contains products, because flapping or not depends on combinations of position and velocity:

$$f(s) = [1,\ dx,\ dy,\ v_y,\ dy^2,\ dx \cdot v_y,\ dy \cdot v_y,\ \mathbb{1}(dy > 0),\ dy_2,\ \text{next visible}]$$

All features are scaled to a similar range. The learning rate falls as in lec08,
$\alpha_t = \alpha_0 \frac{K}{K + t}$, with $\alpha_0 = 0.01$ and $K = 100{,}000$ steps.

### DQN

([`dqn.py`](src/agents/dqn.py)) We had to design the products in $f(s)$ by hand. DQN replaces the linear
function with a neural network that finds useful combinations itself. It gets only the five basic features.
For a batch of stored transitions it minimises

$$L(\theta) = \text{Huber}\big(y - Q(s, a; \theta)\big), \qquad y = r + \gamma\,(1 - d)\,\max_{a'} Q(s', a'; \theta^-)$$

Two additions keep the learning stable:

- **Replay buffer.** Consecutive frames are almost identical. Training on random samples from the last
  50,000 transitions breaks this correlation.
- **Target network** $\theta^-$. A copy of $\theta$ that is refreshed only every 1,000 steps, so that the
  target does not move with every update.

| DQN setting | Value | | DQN setting | Value |
|---|---|---|---|---|
| Network | 5 – 64 – 64 – 2, ReLU | | Replay buffer | 50,000 |
| Optimizer | Adam, gradient norm ≤ 10 | | Batch size | 64, one update per step |
| Learning rate | $10^{-3} \cdot \frac{K}{K+t}$, $K = 10{,}000$ | | Target network copy | every 1,000 steps |
| Discount $\gamma$ | 0.99 | | Learning starts after | 1,000 steps |

## 3. Reward and penalty design

The environment's own reward is our default. Evaluation always uses the number of pipes passed, whatever
reward the agent was trained with.

| Event | Default | Sparse | Potential-based shaping |
|---|---|---|---|
| Staying alive for a frame | +0.1 | **0** | +0.1 |
| Passing a pipe | +1 | +1 | +1 |
| Dying | −1 | −1 | −1 |
| Above the top of the screen, per frame | −0.5 | −0.5 | −0.5 |
| Extra term | – | – | $F = \gamma \Phi(s') - \Phi(s)$ |

These values overwrite each other, they are not added. If the bird dies on the frame in which it passes a
pipe, it gets −1, not 0.

- **Sparse** removes the reward for staying alive. It tests whether that reward is a useful hint
  (there are about 38 frames between two pipes) or only noise.
- **Shaping** rewards moving towards the gap centre, with $\Phi(s) = -w \cdot |dy| / 512$ and
  $\Phi = 0$ after death. Because it is a difference of potentials, it does not change the optimal policy
  ([Ng, Harada and Russell, 1999](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)).
  A plain bonus for being near the centre would not have this guarantee. With $w = 1$ the term is tiny next
  to the +0.1 for staying alive, so we also test $w = 10$ and $w = 30$.
- The LIDAR mode of the environment has a hidden −0.5 penalty for being close to a pipe. We use the
  feature observation, which does not have it.

## 4. Exploration

Linear Q-learning and DQN use **ε-greedy**: with probability $\varepsilon$ a random action, otherwise the
best known one.

- **Over time.** $\varepsilon$ falls linearly from 1 to 0.01, then stays there. The fall takes the first
  50% of the training steps for linear Q-learning and 30% for DQN. At first the agent explores almost all
  the time, at the end it mostly uses what it has learned. E3 compares this with a constant $\varepsilon = 0.1$.
- **What a random action is.** This matters in Flappy Bird. Fair coin flips make the bird flap every second
  frame. It climbs to the ceiling and dies at the first pipe: our random agent does this in every
  episode, so it never sees the second pipe. Our exploring steps therefore flap with probability
  **`p_flap` = 0.1**. E4 compares this with 0.5.

Evaluation is always greedy ($\varepsilon = 0$).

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
