# Reinforcement Learning on Flappy Bird

**CMP4501 Introduction to Artificial Intelligence and Expert Systems · Fall 2026 · Group 10**

  Hüseyin İlker Göçer (2364087) · Mehmet Taha Doğan (2200299) · İbrahim Umut Üstündağ

We compare reinforcement learning methods from the course on
[`FlappyBird-v0`](https://github.com/markub3327/flappy-bird-gymnasium):
model-based RL, tabular Q-learning, approximate (linear) Q-learning and DQN,
against a random agent and a hand-written heuristic.

<p align="center"><img src="videos/comparison.gif" width="690"
alt="Random, heuristic, linear Q-learning and DQN playing the same pipes side by side"></p>

*The same pipes for every agent. The random agent dies at the first pipe, the heuristic after 7.*

**Results in short**

- **DQN passes 298 ± 86 pipes** on average, linear Q-learning 122 ± 29, the heuristic 30, the random
  agent 0 (5 training seeds, 100 test games each, at most 500 pipes per game).
- **The state representation matters most.** With the 12 raw observations instead of our derived
  features, DQN drops from 298 to 4 pipes and linear Q-learning from 122 to 0.
- **Most deaths have the same cause:** one flap in the last three frames before leaving a pipe, when the next gap is
  much lower. We tested this: if only these fatal flaps are taken away, the same DQN passes 441 pipes instead of 298.
- **The tabular methods need far more experience.** With the same 300,000 steps, model-based RL (20 ± 12) and tabular
  Q-learning (34 ± 18) stay at the level of the heuristic. With 3,000,000 steps and bins that are narrow at the gap edges,
  model-based RL passes 287 ± 88 pipes, close to DQN, after one minute of training on a CPU.
- **Learning is fast but never settles.** Scores swing strongly between evaluations, so *which*
  checkpoint is kept matters almost as much as the method.

**Contents:** [1 Environment](#1-environment-and-problem) · [2 Method](#2-method) ·
[3 Reward](#3-reward-and-penalty-design) · [4 Exploration](#4-exploration) ·
[5 Experiments](#5-experiments-and-comparisons) · [6 Results](#6-results) ·
[7 Failures](#7-failure-analysis) · [8 Videos](#8-videos) · [9 How to run](#9-how-to-run) ·
[10 Conclusion](#10-conclusion-and-limitations) · [AI declaration](#ai-use-declaration)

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
  the true MDP is finite. But with three visible pipes it has several hundred million states, far too many for a plain table.
- **Actions $A$** = {nothing, flap}.
- **Transitions $T(s, a, s')$.** The physics is deterministic. On every frame:

```math
v_y' = \begin{cases} -9 & a = \text{flap} \\ \min(v_y + 1, 10) & a = \text{nothing} \end{cases}
\qquad y' = y + v_y' \qquad x_i' = x_i - 4 \ \text{ for every pipe } i
```

  The only random event is the gap height of a new pipe. Then each of the 8 possible next states has probability $1/8$; on all other frames $T$ is 1 for one
  next state and 0 for the rest.
- **Rewards $R(s, a, s')$.** With the default reward (variants in [section 3](#3-reward-and-penalty-design)), the first case that applies counts:

```math
R = \begin{cases} -1 & \text{the bird dies} \\ -0.5 & \text{it is above the top of the screen} \\ +1 & \text{it passes the middle of a pipe} \\ +0.1 & \text{otherwise} \end{cases}
```

- **Discount $\gamma = 0.99$.** Rewards about $1/(1-\gamma) = 100$ frames ahead still count, which is
  2 to 3 pipes. With $\gamma = 0.9$ the horizon would be 10 frames, less than one pipe. We test this in E8.
- **Termination.** Dying ends the episode and the value after it is 0. Reaching the score limit only
  *truncates* it: the bird could have continued, so the target still uses the value of the next state.

**The goal** is a policy $\pi$ that maximises the expected discounted return $\mathbb{E}\left[\sum_t \gamma^t r_{t+1}\right]$. The best possible action values satisfy the
Bellman equation (lec06), and the best policy picks $\arg\max_a Q^\ast(s,a)$:

$$Q^\ast(s,a) = \sum_{s'} T(s,a,s') \left[ R(s,a,s') + \gamma \max_{a'} Q^\ast(s',a') \right]$$

Our RL agents do not know $T$ and $R$. Q-learning replaces the sum over $s'$ by the single transitions that the agent experiences.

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
| Model-based RL | yes | discretised state | lec06–08 |
| Tabular Q-learning | yes | discretised state | lec08 |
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

**States as boxes** ([`tabular.py`](src/agents/tabular.py)). A table needs a finite number of states, so the features are cut
into bins. One box is one row of the table: every situation in the same box gets the same values and the same action. A box is
given by three numbers:

| Number | Meaning | Bins (reference) |
|---|---|---|
| `dx` | horizontal distance to the target pipe | 10 equal bins from −52 to 230 px (28 px each) |
| `h` | bird's top edge minus the gap's bottom edge, $h = dy - 62$ | 20 equal bins from −205 to 205 px (20.5 px each) |
| `vy` | vertical velocity | 20 bins, one for every possible value |

We use `h` instead of `dy` because the dangerous heights are then easy to read: the bird touches the upper pipe at
$h = -100$ and the lower pipe at $h = -24$. The reference table has 10 × 20 × 20 = 4,000 boxes and two actions. `dy2` is left out
of the reference, E6 tests it. In a box where both actions have the same value (for example a box never visited), the bird does nothing.

E6 compares three layouts with the same idea, "narrow bins where the decision is hard":

| Layout | Boxes | Bins |
|---|---|---|
| even (reference) | 4,000 | as above |
| uneven | 4,000 | 8 px bins between the two gap edges, 20 px bins near the pipe, wide bins elsewhere |
| fine | 7,200 | the narrow bins of "uneven", and nowhere wider than the even layout |

**Model-based RL** ([`model_based.py`](src/agents/model_based.py)) learns the MDP first and then solves it. For every box $s$ and action $a$ it counts
how often $a$ was taken, $N(s,a)$, how often it led to box $s'$, $N(s,a,s')$, and the rewards received. This gives an estimated model

$$\hat T(s,a,s') = \frac{N(s,a,s')}{N(s,a)}, \qquad \hat R(s,a) = \frac{\text{sum of rewards after } (s,a)}{N(s,a)}$$

and value iteration (lec06) solves it every 5,000 steps and before every checkpoint:

$$Q(s,a) = \hat R(s,a) + \gamma \sum_{s'} \hat T(s,a,s') \max_{a'} Q(s',a')$$

A death leads to a terminal state with value 0. Reaching the score limit is not a death: $s'$ is the real next box. An action that was
never tried in a box has no model, so it gets $-\infty$ and a tried action is always preferred. Value iteration starts from the values of
the last round, so it needs only a few sweeps once the model changes little.

**Adaptive boxes** (option `--adaptive`). Instead of choosing the bins by hand, boxes can split themselves where they are too coarse.
Every stored step is labelled *doomed* if the bird died within the next 20 steps. A box that was visited at least 100 times and is
*mixed* (between 5 % and 95 % of its steps doomed) is cut in half along `dx`, `h` or `vy`, at the cut that best separates doomed
from safe steps (Gini impurity, at least 10 % better). Mixed boxes with the most doomed steps go first, at most 20 per planning round,
starting after 20 % of the training. The counts are then rebuilt from the stored steps, so both halves get an exact model.

**Tabular Q-learning** ([`tabular_q.py`](src/agents/tabular_q.py)) learns the Q-values directly, without a model (lec08). After each
transition, with $d = 1$ if the bird died:

$$Q(s,a) \leftarrow Q(s,a) + \alpha(s,a) \left[ r + \gamma (1-d) \max_{a'} Q(s',a') - Q(s,a) \right], \qquad \alpha(s,a) = \frac{K}{K + N(s,a)}$$

$N(s,a)$ counts the updates of this box and action, so every box has its own learning rate: large while the box is new, small once it
is well known. The pilot chose $K = 100$; a fixed $\alpha = 0.1$ learned almost nothing (2 validation pipes against 39). E3 also tests the
exploration function of lec09, $f(u, n) = u + k / \sqrt{n + 1}$, which replaces $\max_{a'} Q(s',a')$ in the target by $\max_{a'} f(Q(s',a'), N(s',a'))$.

**The difference.** Q-learning uses each transition once, for one value. Model-based RL keeps every transition in its model and reuses
all of them in every planning round, for every box at once. In exchange it has to store the model, and it trusts it: if a box mixes
situations with different outcomes, the model averages them.

### Linear Q-learning

([`linear_q.py`](src/agents/linear_q.py)) A table learns every cell separately. Linear Q-learning
replaces it with a weighted sum of features, so what is learned in one state carries over to similar ones:

$$Q(s,a) = w_a^\top f(s)$$

After each transition $(s, a, r, s')$, with $d = 1$ if the bird died and 0 otherwise:

$$\delta = r + \gamma (1 - d) \max_{a'} Q(s', a') - Q(s, a), \qquad w_a \leftarrow w_a + \alpha_t \delta f(s)$$

$w_a$ is the weight vector of action $a$, $\delta$ the TD error and $\alpha_t$ the learning rate. The
feature vector contains products, because flapping or not depends on combinations of position and velocity:

$$f(s) = [1,\ dx,\ dy,\ v_y,\ dy^2,\ dx \cdot v_y,\ dy \cdot v_y,\ \mathbb{1}(dy > 0),\ dy_2,\ \text{next visible}]$$

All features are scaled to a similar range. The learning rate falls as in lec08,
$\alpha_t = \alpha_0 \frac{K}{K + t}$, with $\alpha_0 = 0.01$ and $K = 100{,}000$ steps.

### DQN

([`dqn.py`](src/agents/dqn.py)) We had to design the products in $f(s)$ by hand. DQN replaces the linear
function with a neural network that finds useful combinations itself. It gets only the five basic features.
For a batch of stored transitions it minimises

$$L(\theta) = \text{Huber}\big(y - Q(s, a; \theta)\big), \qquad y = r + \gamma (1 - d) \max_{a'} Q(s', a'; \theta^-)$$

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
pipe, it gets −1, not −1 + 1 = 0.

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

All learning agents use **ε-greedy**: with probability $\varepsilon$ a random action, otherwise the
best known one. $\varepsilon$ depends on the training step $t$, with budget $B$ = 300,000 steps and $f$ = the part of the training in which it falls:

```math
a_t = \begin{cases} \text{flap with probability } p_{\text{flap}} \text{, else nothing} & \text{with probability } \varepsilon_t \\ \arg\max_a Q(s_t, a) & \text{with probability } 1 - \varepsilon_t \end{cases}
\qquad \varepsilon_t = \max\left(0.01, 1 - 0.99 \frac{t}{f B}\right)
```

- **Over time.** $\varepsilon$ falls linearly from 1 to 0.01, then stays there. The fall takes the first
  50% of the training steps for linear and tabular Q-learning ($f = 0.5$) and 30% for DQN and model-based RL ($f = 0.3$).
  For model-based RL the pilot chose to stop at $\varepsilon = 0.05$ instead of 0.01. At first the agent explores almost all
  the time, at the end it mostly uses what it has learned. The learning rate falls as well, so early mistakes
  are corrected quickly and late updates are small. E3 compares this with a constant $\varepsilon = 0.1$.

<p align="center"><img src="results/figures/schedules.png" width="760"
alt="Exploration rate and learning rate during training"></p>

- **What a random action is.** This matters in Flappy Bird. Fair coin flips make the bird flap every second
  frame. It climbs to the ceiling and dies at the first pipe: our random agent does this in every
  episode, so it never reaches the second pipe. Our exploring steps therefore flap with probability
  **`p_flap` = 0.1**. E4 compares this with 0.5.

Evaluation is always greedy ($\varepsilon = 0$).

## 5. Experiments and comparisons

### Setup

- **Same budget for everyone:** 300,000 environment steps per run, 5 training seeds (0–4).
- **Three separate sets of games.** Every 10,000 steps the agent plays 20 *validation* games without
  exploration (at most 100 pipes each). The checkpoint with the best validation score is kept. The final numbers
  come from 100 *test* games (at most 500 pipes each) that were not used for any choice.
- **Same games for all agents.** A seed fixes the gap heights, so every agent faces the same pipes.
- **Main metric: pipes passed.** We first average over the 100 games of a run. Mean ± std is then taken over the
  5 training seeds, because only the training runs are independent.
- **Deaths per pipe** $= \frac{\text{deaths}}{\text{pipes passed} + \text{deaths}}$. Unlike the score, it
  is still meaningful when games are stopped at the limit.
- **Hyperparameters** come from a pilot: 9 settings per learning method × 3 other training seeds (100–102), judged only on
  validation games ([all settings](results/pilot.md)). Every method got the same tuning effort.
  Smaller trial runs before the pilot, partly with training seeds 0–2 and also only on validation games, suggested the ranges and DQN's faster ε schedule.

Each experiment below changes **one thing** compared with the reference settings of section 2.

| | Question | Compared |
|---|---|---|
| E1 | Which method plays best? | all agents, same budget |
| E2 | Model-based or model-free, and how much experience? | model-based RL against tabular Q-learning with the same boxes; 300,000 and 3,000,000 steps |
| E3 | Does ε have to fall? | falling ε, constant ε = 0.1; for tabular Q-learning the exploration function |
| E4 | How often should an exploring bird flap? | `p_flap` = 0.1, 0.5 |
| E5 | Does the learning rate have to fall? | falling, constant |
| E6 | Which discretisation? | even, uneven and fine bins; adaptive boxes; `dy2` as a fourth number |
| E7 | Does a different reward help? | default, sparse, shaping with three strengths |
| E8 | How far ahead must the agent look? | γ = 0.9, 0.95, 0.99 |
| E9 | Do our derived features help? | 12 raw observations (DQN also with 1,000,000 steps), derived features |
| E10 | What do DQN's two additions bring? | without target network, with a tiny replay buffer |
| E11 | Does the policy work on other gap sizes? | gaps of 110 to 80 px, no retraining |
| E12 | Where and why does the bird die? | all agents |

### What each design choice changes

How we read the numbers: every experiment has only 5 training runs. We call a difference *clear* when all 5 seeds agree **and** the 95 % confidence
interval of the paired difference does not contain 0. Five equal signs alone happen by chance in 1 of 16 comparisons. We make 28 comparisons for linear Q-learning and DQN and 13 for the tabular methods, so one
or two of the weaker "clear" ones may still be luck. The large ones are not.

<p align="center"><img src="results/figures/ablations.png" width="900"
alt="Test score of every ablation for all four learning methods"></p>

*Large dots: mean of 5 seeds. Lines: ± 1 std. Small dots: single seeds. Dashed line: reference. The four
panels have different scales.*

<details><summary><b>Table with all numbers</b></summary>

"Difference" compares runs with the same training seed; in brackets the 95 % confidence interval (Student t), bold if 0 is outside. "Steps to 20" is the first evaluation with at least
20 pipes on the validation games.

<!-- table:ablations -->
| | Agent | What changes | Pipes passed (test) | Difference [95 % CI] | Seeds worse | Reached 20 pipes | Median steps to 20 |
|---|---|---|---|---|---|---|---|
|  | Model-based RL | **reference** | 19.6 ± 11.9 | – | – | 3 of 5 | 90K |
| E2 | Model-based RL | Tabular Q-learning | 34.3 ± 17.7 | +15 [-6, +35] | 1 of 5 | 4 of 5 | 135K |
| E2 | Model-based RL | 3M steps | 72.6 ± 39.9 | **+53 [+9, +97]** | 0 of 5 | 5 of 5 | 110K |
| E6 | Model-based RL | uneven bins | 20.7 ± 9.9 | +1 [-24, +26] | 3 of 5 | 5 of 5 | 210K |
| E6 | Model-based RL | fine bins | 35.9 ± 16.1 | +16 [-10, +43] | 1 of 5 | 5 of 5 | 140K |
| E6 | Model-based RL | adaptive boxes | 31.8 ± 7.5 | +12 [-5, +30] | 1 of 5 | 5 of 5 | 110K |
| E6 | Model-based RL | uneven bins, adaptive boxes | 23.5 ± 9.3 | +4 [-17, +25] | 2 of 5 | 3 of 5 | 180K |
| E6 | Model-based RL | uneven bins, 3M steps | 287.3 ± 87.5 | **+268 [+157, +379]** | 0 of 5 | 5 of 5 | 210K |
| E6 | Model-based RL | uneven bins, dy2 at the exit | 19.1 ± 9.9 | -0 [-22, +21] | 3 of 5 | 3 of 5 | 210K |
|  | Tabular Q-learning | **reference** | 34.3 ± 17.7 | – | – | 4 of 5 | 135K |
| E2 | Tabular Q-learning | 3M steps | 151.2 ± 46.5 | **+117 [+52, +182]** | 0 of 5 | 5 of 5 | 420K |
| E6 | Tabular Q-learning | uneven bins | 19.8 ± 9.0 | -15 [-34, +5] | 4 of 5 | 4 of 5 | 225K |
| E6 | Tabular Q-learning | fine bins | 9.2 ± 4.9 | **-25 [-49, -1]** | 5 of 5 | 1 of 5 | 250K |
| E3 | Tabular Q-learning | exploration function, k = 1 | 31.4 ± 10.0 | -3 [-26, +21] | 3 of 5 | 4 of 5 | 205K |
| E5 | Tabular Q-learning | constant α = 0.5 | 21.0 ± 11.1 | -13 [-41, +14] | 3 of 5 | 3 of 5 | 200K |
|  | Linear Q-learning | **reference** | 121.9 ± 28.6 | – | – | 5 of 5 | 80K |
| E9 | Linear Q-learning | raw 12 observations | 0.0 ± 0.0 | **-122 [-157, -86]** | 5 of 5 | 0 of 5 | – |
| E9 | Linear Q-learning | dx × dy2 features | 116.8 ± 39.5 | -5 [-60, +50] | 2 of 5 | 5 of 5 | 70K |
| E3 | Linear Q-learning | constant ε = 0.1 | 74.2 ± 11.8 | **-48 [-92, -4]** | 5 of 5 | 5 of 5 | 20K |
| E4 | Linear Q-learning | p_flap = 0.5 | 9.7 ± 6.1 | **-112 [-148, -76]** | 5 of 5 | 1 of 5 | 90K |
| E5 | Linear Q-learning | constant α = 0.01 | 93.1 ± 38.4 | -29 [-86, +29] | 4 of 5 | 5 of 5 | 70K |
| E5 | Linear Q-learning | constant α = 0.1 | 0.3 ± 0.4 | **-122 [-157, -86]** | 5 of 5 | 0 of 5 | – |
| E7 | Linear Q-learning | sparse reward | 97.2 ± 27.6 | -25 [-84, +35] | 3 of 5 | 5 of 5 | 80K |
| E7 | Linear Q-learning | shaping, w = 1 | 90.9 ± 18.6 | **-31 [-55, -7]** | 5 of 5 | 5 of 5 | 70K |
| E7 | Linear Q-learning | shaping, w = 10 | 46.6 ± 19.0 | **-75 [-129, -21]** | 5 of 5 | 5 of 5 | 80K |
| E7 | Linear Q-learning | shaping, w = 30 | 22.4 ± 26.4 | **-99 [-163, -36]** | 5 of 5 | 2 of 5 | 120K |
| E7 | Linear Q-learning | abs(dy) feature | 122.9 ± 40.6 | +1 [-36, +38] | 2 of 5 | 5 of 5 | 60K |
| E7 | Linear Q-learning | abs(dy) feature, shaping, w = 10 | 80.4 ± 15.0 | -41 [-90, +7] | 4 of 5 | 5 of 5 | 80K |
| E7 | Linear Q-learning | abs(dy) feature, shaping, w = 30 | 54.3 ± 18.6 | **-68 [-105, -30]** | 5 of 5 | 5 of 5 | 110K |
| E8 | Linear Q-learning | γ = 0.95 | 98.4 ± 30.6 | -24 [-61, +14] | 4 of 5 | 5 of 5 | 60K |
| E8 | Linear Q-learning | γ = 0.9 | 88.2 ± 35.1 | -34 [-97, +30] | 4 of 5 | 5 of 5 | 70K |
|  | DQN | **reference** | 298.0 ± 85.8 | – | – | 5 of 5 | 30K |
| E9 | DQN | raw 12 observations | 4.1 ± 0.7 | **-294 [-401, -187]** | 5 of 5 | 0 of 5 | – |
| E9 | DQN | raw, 1M steps | 5.4 ± 1.8 | **-293 [-398, -187]** | 5 of 5 | 0 of 5 | – |
| E3 | DQN | constant ε = 0.1 | 219.5 ± 161.8 | -78 [-254, +97] | 3 of 5 | 5 of 5 | 30K |
| E4 | DQN | p_flap = 0.5 | 197.3 ± 121.4 | -101 [-224, +23] | 5 of 5 | 5 of 5 | 230K |
| E5 | DQN | constant learning rate | 328.5 ± 44.3 | +30 [-100, +161] | 2 of 5 | 5 of 5 | 30K |
| E7 | DQN | sparse reward | 355.7 ± 84.7 | +58 [-88, +203] | 2 of 5 | 5 of 5 | 50K |
| E7 | DQN | shaping, w = 1 | 367.4 ± 92.1 | +69 [-104, +243] | 2 of 5 | 5 of 5 | 30K |
| E7 | DQN | shaping, w = 10 | 425.0 ± 41.5 | **+127 [+49, +205]** | 0 of 5 | 5 of 5 | 20K |
| E7 | DQN | shaping, w = 30 | 446.3 ± 65.5 | +148 [-14, +310] | 1 of 5 | 5 of 5 | 30K |
| E8 | DQN | γ = 0.95 | 322.8 ± 150.8 | +25 [-230, +279] | 3 of 5 | 5 of 5 | 40K |
| E8 | DQN | γ = 0.9 | 270.5 ± 128.9 | -28 [-173, +118] | 3 of 5 | 5 of 5 | 40K |
| E10 | DQN | no target network | 80.7 ± 110.1 | **-217 [-362, -73]** | 5 of 5 | 3 of 5 | 110K |
| E10 | DQN | replay buffer of 1,000 | 270.8 ± 81.2 | -27 [-185, +131] | 3 of 5 | 5 of 5 | 60K |
<!-- /table:ablations -->

</details>

**Model-based against model-free (E2).** With the same 4,000 boxes and 300,000 steps, model-based RL did *not* beat tabular Q-learning:
20 against 34 pipes, Q-learning better with 4 of 5 seeds, but the difference is not clear. The pilot had seen the opposite (61 against 39
on the validation games), so at this budget the two are about equal and both near the heuristic. 300,000 steps are only about 2,300 games,
and most of them are short, so most boxes are seen a few times only. Ten times more steps help both clearly and with every seed:
tabular Q-learning 34 → **151**, model-based RL 20 → 73. With even bins, Q-learning stays ahead. A likely reason, which we did not test:
a 20 px box mixes heights where a flap is safe with heights where it is fatal, and the model of such a box averages the two.

**Discretisation (E6).** At 300,000 steps no layout helps clearly. Finer boxes are even harmful for tabular Q-learning (fine bins: 9 pipes, worse
with every seed): more boxes means fewer visits per box. The adaptive boxes split only 8 to 80 boxes in 300,000 steps, because few boxes reach
the 100 visits needed to judge them, and do not change the result clearly (32 against 20). With 3,000,000 steps the picture changes:
model-based RL with **uneven bins passes 287 ± 88 pipes** (median 345, 35 % of the games reach the limit of 500), against 73 with even bins,
and is close to DQN (298). Where the bins are placed matters, but only once there is enough experience to fill them. Adding `dy2` in the exit zone
(the fourth number, only in the last part of a pipe) changes nothing at 300,000 steps (19 against 21).

**Features (E9): the largest effect.** Both methods fail on the raw observations. Linear Q-learning has to: what matters is the
distance between bird and gap, and *which* pipe counts changes during the game, which no fixed weighted sum can express.
A neural network could learn this, but within 300,000 steps it did not (4 pipes). More experience alone did not solve it: after
1,000,000 steps it passes 5. We tuned the learning rate with the derived features, so other settings may suit the raw observations better.

**Exploration (E3, E4).** Fair coin flips as exploring steps (`p_flap` = 0.5) lowered the score of both methods with every seed. Linear Q-learning
almost stops learning (10 pipes). For DQN the size of the loss is uncertain. It recovers once ε is small, but needs 230K steps instead of 30K to reach 20 pipes. A constant
ε = 0.1 starts faster for linear Q-learning (20K instead of 80K steps) but ends lower with every seed (74 instead of 122). For DQN
the runs vary too much for a conclusion. For tabular Q-learning the exploration function ($k = 1$) makes no reliable difference (31 against 34).

**Learning rate (E5).** Linear Q-learning with a constant α = 0.1 does not learn at all. With α = 0.01, the falling schedule beats the
constant one for 4 of 5 seeds. For DQN we see no reliable difference on the test games. For tabular Q-learning the learning rate per box, $K/(K+N)$, was the
largest effect in the pilot (39 against 2 validation pipes with a fixed α = 0.1); against the best fixed value of the pilot (α = 0.5) the difference
on the test games is not clear (34 against 21, better with 3 of 5 seeds).

**Reward (E7): the same shaping helps one method and hurts the other.** With $w = 1$, 10 and 30, DQN reaches 367, **425** and 446 pipes instead of 298.
The gain is clear for $w = 10$ (better with every seed) and likely for $w = 30$ (4 of 5 seeds, but the runs vary more). Linear Q-learning gets worse the stronger the shaping is (91, 47, 22 pipes). The
theorem says that the *optimal policy* stays the same, not that every learner can still represent its values. Shaping adds
$-\Phi(s)$ to the Q-values, which has the shape of $|dy|$, and $|dy|$ is not one of our linear features. We tested
this explanation afterwards by adding $|dy|$ as a feature: it changes nothing without shaping (123), but with shaping it recovers a part of the loss (47 → 80 with
$w = 10$, 22 → 54 with $w = 30$). So this is one reason, but not the only one. The sparse reward makes no reliable difference: passing
pipes and not dying are enough to learn from.

What does shaping fix in DQN? Exactly the main weakness: at gaps that are at least 40 px lower, the death rate falls from 1.3 % to 0.3 %
with every $w$ (see [section 7](#7-failure-analysis)). It does not make learning stable: the last checkpoint still scores far below the best one
(68 pipes with $w = 10$, 35 with $w = 30$).

**Discount (E8).** We expected $\gamma = 0.9$ to fail, because its horizon of 10 frames is shorter than one pipe. It did not: the
averages are lower (linear 88 instead of 122, DQN 271 instead of 298), but not with every seed, and the difference is within the variation
between seeds.

**Stability of DQN (E10).** Without the target network DQN loses 217 pipes on average and gets worse with every seed; two of five runs learn
almost nothing. A replay buffer of only 1,000 steps makes the curves visibly less stable, but the best checkpoints are about as good as
before.

<p align="center"><img src="results/figures/dqn_stability.png" width="850"
alt="Learning curves of DQN without target network and with a small replay buffer"></p>

## 6. Results

<!-- table:main -->
| Agent | Pipes passed | Median | Games with ≥ 50 pipes (%) | Games at the limit (%) | Deaths per 100 pipes | Last checkpoint: pipes | Last 15 averaged: pipes | Steps to 20 pipes | Training time (s) |
|---|---|---|---|---|---|---|---|---|---|
| Random | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 100.00 ± 0.00 | 0 ± 0 | – | – | – |
| Heuristic | 30 | 23 | 19 | 0 | 3.23 | 30 | – | – | – |
| Model-based RL | 20 ± 12 | 14 ± 7 | 10 ± 11 | 0 ± 0 | 6.66 ± 4.02 | 17 ± 11 | 15 ± 10 | 90K (3 of 5 runs) | 6 |
| Tabular Q-learning | 34 ± 18 | 24 ± 13 | 22 ± 17 | 0 ± 0 | 3.46 ± 1.63 | 37 ± 15 | 41 ± 20 | 135K (4 of 5 runs) | 5 |
| Linear Q-learning | 122 ± 29 | 98 ± 16 | 78 ± 7 | 1 ± 2 | 0.85 ± 0.24 | 46 ± 35 | 45 ± 26 | 80K | 10 |
| DQN | 298 ± 86 | 342 ± 152 | 91 ± 8 | 35 ± 20 | 0.26 ± 0.19 | 103 ± 59 | 224 ± 69 | 30K | 254 |
| Planner (knows the physics) | 500 | 500 | 100 | 100 | 0.00 | 500 | – | – | – |
<!-- /table:main -->

*Mean ± std over 5 training seeds, 100 test games per run, at most 500 pipes per game. "Last checkpoint" is the agent at the end of training instead of
the best one on the validation games, "last 15 averaged" is explained [below](#learning-curves). The heuristic and the planner are deterministic, so one run is enough. "Steps to 20 pipes" is the median over
the seeds; 20 pipes is about the level of the heuristic.*

- **The tabular methods stay at the level of the heuristic** with 300,000 steps: tabular Q-learning 34, model-based RL 20, heuristic 30. They
  learn every box on its own, and 300,000 steps are not enough experience to fill 4,000 boxes. With ten times more steps they pass 151
  (tabular Q-learning) and 287 pipes (model-based RL with uneven bins, [E2 and E6](#what-each-design-choice-changes)), which still costs
  only about one minute of training, a quarter of DQN's training time.

- **DQN beats linear Q-learning with every one of the 5 seeds** (176 pipes more, 95 % confidence interval 72 to 280) and kills the bird about 3 times less often per pipe (0.26 against 0.85 deaths per 100 pipes). It also
  needs fewer steps (30K against 80K to reach 20 pipes), but about 25 times more computing time.
- **Both beat the heuristic clearly**, although linear Q-learning uses only 10 weights per action.
- **The random agent never passes a pipe.** It is a weak baseline, which is why we also compare with the heuristic.
- **The game itself is not the limit.** The planner, which knows the physics, passes all 500 pipes in every game. The learned agents still
  lose to it, because they have to discover the physics from experience.

<details><summary><b>More metrics: reward, length of a game, cost of training</b></summary>

<!-- table:more -->
| Agent | Return per game (environment reward) | Frames per game | Training games | Deaths during training |
|---|---|---|---|---|
| Random | -8 ± 0 | 50 ± 0 | – | – |
| Heuristic | 143 | 1176 | – | – |
| Model-based RL | 95 ± 56 | 784 ± 448 | 2258 ± 206 | 2258 ± 206 |
| Tabular Q-learning | 164 ± 83 | 1341 ± 667 | 2580 ± 52 | 2579 ± 53 |
| Linear Q-learning | 572 ± 134 | 4639 ± 1078 | 2663 ± 67 | 2661 ± 67 |
| DQN | 1394 ± 400 | 11263 ± 3227 | 1409 ± 42 | 1403 ± 43 |
| Planner (knows the physics) | 2336 | 18856 | – | – |
<!-- /table:more -->

*The first two columns are per test game. "Training games" and deaths are counted over the 300,000 training steps.*

</details>

### Learning curves

<p align="center"><img src="results/figures/learning_curves.png" width="900"
alt="Validation score during training, mean over seeds and each seed on its own"></p>

Linear Q-learning and DQN pass the heuristic early. After that the score does not settle: a linear Q-learning run can fall from 82 pipes to 1 within
10,000 steps and come back, and DQN runs lose and regain 40 pipes. This is why the last checkpoint scores so much less than the best one (DQN 103 against 298). A likely explanation: the decision that
kills the bird is *one flap, a few frames too late* ([section 7](#7-failure-analysis)). A small change of the Q-values is enough to
flip it, and every update changes all states at once, because all states share the same weights.

The tabular methods start later (Q-learning needs about 100K steps before it passes a single pipe), but their curves are calmer: an update
changes only one box. At 300,000 steps their last checkpoint is about as good as the best one (37 against 34 for Q-learning, 17 against 20 for
model-based RL). With 3,000,000 steps this is no longer true: the last checkpoint of tabular Q-learning scores 38 against 151 for the best one, and
model-based RL with uneven bins 223 against 287. We did not find out why.

**Can we get a good agent without choosing a checkpoint?** We let the last 15 checkpoints (the second half of training) decide together, by the
average of their Q-values. We chose this idea and the number 15 on the pilot runs (seeds 100–102, validation games) and then tested it once. For DQN it
more than doubles the score at the end of training, from 103 to **224 ± 69** pipes, and is better with every seed: the errors of single checkpoints partly cancel. For
linear Q-learning it does not help (45 instead of 46). The best validation checkpoint still wins for both. Tabular Q-learning is the only
method where the average of the last 15 checkpoints beats the best checkpoint (41 against 34; better with 4 of 5 seeds, equal with the fifth).

### Regret: what does learning cost?

<p align="center"><img src="results/figures/regret.png" width="760"
alt="Cumulative deaths and lost pipes during training"></p>

$$\text{Regret}(t) = \sum_{\text{games finished before step } t} \left(100 - \text{pipes passed}\right)$$

100 pipes is a perfect training game. We plot over environment steps and not over games, because bad agents play more and shorter games. A flat
curve means that the agent has stopped making mistakes. DQN's curve flattens first. The heuristic has the lowest regret, since it plays decently from the first step, but it
also never improves.

### Generalisation to other gap sizes

<p align="center"><img src="results/figures/generalisation.png" width="680"
alt="Pipes passed for gaps between 110 and 80 pixels"></p>

<details><summary><b>Table with all numbers</b></summary>

<!-- table:gaps -->
| Agent | 110 px | 100 px | 95 px | 90 px | 85 px | 80 px |
|---|---|---|---|---|---|---|
| Random | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Heuristic | 31.4 | 29.9 | 30.1 | 30.5 | 24.9 | 4.7 |
| Model-based RL | 34.4 ± 11.0 | 19.6 ± 11.9 | 14.3 ± 9.9 | 8.9 ± 6.5 | 6.8 ± 4.4 | 3.9 ± 3.0 |
| Tabular Q-learning | 40.7 ± 18.7 | 34.3 ± 17.7 | 28.5 ± 12.4 | 20.7 ± 11.0 | 14.5 ± 9.8 | 4.3 ± 2.2 |
| Linear Q-learning | 125.9 ± 20.2 | 121.9 ± 28.6 | 89.9 ± 44.1 | 50.8 ± 45.7 | 13.5 ± 11.9 | 3.6 ± 1.6 |
| DQN | 318.9 ± 86.7 | 298.0 ± 85.8 | 190.0 ± 88.6 | 73.4 ± 82.9 | 15.3 ± 13.6 | 4.0 ± 3.2 |
| Planner (knows the physics) | 500.0 | 500.0 | 500.0 | 500.0 | 168.4 | 73.2 |
<!-- /table:gaps -->

</details>

The agents were trained with 100 px gaps only. Wider gaps are no problem. With narrower gaps they get worse quickly, and at 85 px the simple
heuristic (25 pipes) beats DQN (15), linear Q-learning (14) and the tabular methods (Q-learning 15, model-based RL 7). The planner still passes 500 pipes at 90 px and 168 at 85 px, so narrow gaps are
playable. The learned policies seem to have fitted themselves to the safety margins of a 100 px gap.

## 7. Failure analysis

<p align="center"><img src="results/figures/failures.png" width="850"
alt="What the bird hits, and death rate by height step between two gaps"></p>

**Where.** 93 to 97 % of the deaths of the heuristic, linear Q-learning and DQN happen when the next gap is at least 40 px *lower*, although only 1 in 6 pipes is like
that. For the tabular methods it is 78 % (Q-learning) and 61 % (model-based RL): their coarse boxes also cost deaths at other gaps. The bird then hits the **upper** pipe. Climbing to a higher gap is almost never a problem.

**Why.** It is a matter of timing. After a flap the bird needs 19 frames to come back down to the height where it flapped. Between leaving one
pipe and reaching the next it has only 15 to 20 frames. If it flaps just before the exit, it cannot come down in time.

**Which decision kills the bird?** The planner knows for every moment whether the bird can still be saved. For each death on the test games we
went back to the last moment when it could. What the agent did there was the fatal decision
([`fatal_decisions.py`](src/fatal_decisions.py), [results](results/fatal_decisions.md)):

<!-- table:fatal -->
| Agent | Deaths | Late flap, low gap next | Other flap | No flap |
|---|---|---|---|---|
| Heuristic | 100 | 74 % (74) | 18 % (18) | 8 % (8) |
| Model-based RL | 500 | 53 % (267) | 32 % (160) | 15 % (73) |
| Tabular Q-learning | 500 | 53 % (265) | 22 % (110) | 25 % (125) |
| Linear Q-learning | 494 | 86 % (426) | 3 % (17) | 10 % (51) |
| DQN | 326 | 78 % (254) | 1 % (4) | 21 % (68) |
<!-- /table:fatal -->

*"Late flap" = in the last 3 frames before leaving the pipe. "Low gap" = the next gap is at least 40 px lower.*

**Is the late flap really the cause?** So far this is only an observation. To test it, we let the same trained agents play the same test games again,
but took away some of their flaps:

<!-- table:blocked -->
| Agent | Flaps taken away | Pipes passed | Deaths per 100 pipes | Seeds with fewer deaths per pipe | Deaths at a lower pipe (%) |
|---|---|---|---|---|---|
| Heuristic | none | 30 | 3.23 | – | 0 |
| Heuristic | fatal late flaps | 78 | 1.27 | 1 of 1 | 0 |
| Heuristic | all late flaps | 78 | 1.27 | 1 of 1 | 0 |
| Heuristic | control: other gaps | 39 | 2.49 | 1 of 1 | 0 |
| Heuristic | control: early | 25 | 3.82 | 0 of 1 | 14 |
| Model-based RL | none | 20 ± 12 | 6.66 ± 4.02 | – | 9 |
| Model-based RL | fatal late flaps | 86 ± 95 | 3.98 ± 3.63 | 5 of 5 | 20 |
| Model-based RL | all late flaps | 71 ± 76 | 4.17 ± 3.72 | 5 of 5 | 33 |
| Model-based RL | control: other gaps | 19 ± 9 | 6.08 ± 2.98 | 4 of 5 | 25 |
| Model-based RL | control: early | 17 ± 10 | 7.11 ± 3.92 | 0 of 5 | 17 |
| Tabular Q-learning | none | 34 ± 18 | 3.46 ± 1.63 | – | 16 |
| Tabular Q-learning | fatal late flaps | 94 ± 76 | 1.77 ± 1.34 | 5 of 5 | 37 |
| Tabular Q-learning | all late flaps | 84 ± 63 | 1.85 ± 1.36 | 5 of 5 | 49 |
| Tabular Q-learning | control: other gaps | 28 ± 12 | 4.17 ± 2.20 | 1 of 5 | 42 |
| Tabular Q-learning | control: early | 21 ± 9 | 5.23 ± 1.80 | 0 of 5 | 46 |
| Linear Q-learning | none | 122 ± 29 | 0.85 ± 0.24 | – | 3 |
| Linear Q-learning | fatal late flaps | 312 ± 60 | 0.21 ± 0.11 | 5 of 5 | 7 |
| Linear Q-learning | all late flaps | 285 ± 63 | 0.26 ± 0.14 | 5 of 5 | 49 |
| Linear Q-learning | control: other gaps | 83 ± 30 | 1.37 ± 0.61 | 0 of 5 | 34 |
| Linear Q-learning | control: early | 47 ± 13 | 2.19 ± 0.55 | 0 of 5 | 59 |
| DQN | none | 298 ± 86 | 0.26 ± 0.19 | – | 6 |
| DQN | fatal late flaps | 441 ± 32 | 0.05 ± 0.04 | 5 of 5 | 21 |
| DQN | all late flaps | 322 ± 78 | 0.20 ± 0.12 | 3 of 5 | 88 |
| DQN | control: other gaps | 51 ± 25 | 2.31 ± 1.01 | 0 of 5 | 78 |
| DQN | control: early | 32 ± 9 | 3.23 ± 0.90 | 0 of 5 | 91 |
<!-- /table:blocked -->

- **Without the fatal late flaps** the score rises with every seed: linear Q-learning from 122 to 312 pipes, DQN from 298 to 441. This rule asks the planner which flaps are
  fatal, so it is a diagnosis and not a better agent.
- **Without any late flap** before a low gap, a rule that needs no planner, linear Q-learning still reaches 285. For DQN this is too crude (322 pipes, better with only 3 of 5 seeds): it also removes
  flaps that were necessary, and the bird now hits the *lower* pipe. So DQN's problem is not flapping late in general, but flapping late in the wrong moments.
- **The tabular methods** die less often from this one flap (53 % of their deaths) and more often from flaps elsewhere (22 and 32 %): with
  boxes 20 px high they cannot aim precisely. Taking away their fatal late flaps still helps with every seed: model-based RL 20 → 86 pipes,
  tabular Q-learning 34 → 94.
- **Controls.** Taking away flaps at other moments makes both learned agents much worse. So the gain does not come from flapping less. For the heuristic, removing late flaps
  helps a little everywhere.

**What the policies look like.** The maps show where each agent flaps while it is inside a gap, 6 frames before the exit.

<p align="center"><img src="results/figures/decision_maps.png" width="760"
alt="Decision maps: share of seeds that flap for each vertical distance and velocity"></p>

The heuristic does not look at the next gap, so its three maps are identical. The same holds for the tabular methods, whose reference boxes do
not contain `dy2`; their maps show the boxes as coarse blocks: they flap only when the bird is at least 20 px below the gap centre and falls fast. Linear Q-learning and DQN wait a little longer when the next gap is
lower (right), but the shift is only a few pixels. The different shades show that the
five training runs do not agree on the exact border.

<p align="center"><img src="videos/failure.gif" width="345"
alt="The heuristic and linear Q-learning hit the upper pipe before a lower gap"></p>

*The last 6 seconds of two games: both birds hit the upper pipe in front of a lower gap.*

**Can we fix it with a better feature?** "Shortly before the exit" (`dx`) and "much lower" (`dy2`) only matter *together*, and our linear features contain no
product of the two. We therefore added $dx \cdot dy_2$ and $\mathbb{1}(dx < 0) \cdot dy_2$ and trained 5 new runs. It did **not** help: 117 ± 40 pipes instead of 122 ± 29, and
the death rate at these low gaps stayed the same (5.1 % instead of 4.9 %). So the missing product is not what holds linear Q-learning back. Our guess, which we did not test directly, is
the unstable learning itself: the right timing is found and lost again.

## 8. Videos

All panels of a clip show the same pipes, without exploration. We show training seed 1, the run with the **median** test score of both
methods, not the best one. The `.mp4` files are in [`videos/`](videos).

**DQN** after 10K steps (1 pipe), after 20K steps (14 pipes) and the best checkpoint, our final agent (70K steps, still flying at the end of the clip):

<p align="center"><img src="videos/dqn_stages.gif" width="520"
alt="DQN at three stages of training"></p>

**Linear Q-learning** after 10K steps (1 pipe), after 50K steps (11 pipes) and the best checkpoint, our final agent (210K steps, still flying at the end of the
clip):

<p align="center"><img src="videos/linear_q_stages.gif" width="520"
alt="Linear Q-learning at three stages of training"></p>

## 9. How to run

Tested with Python 3.13 on Windows and Linux ([automatic tests](.github/workflows/tests.yml) run on every push).

```bash
git clone https://github.com/IlkerGcr/flappybird-rl.git
cd flappybird-rl
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Watch or test our trained agents** (no training needed, the models are in `results/models/`):

```bash
python -m src.evaluate --run results/models/dqn_s1                    # 100 test games
python -m src.make_videos                                             # the clips of this README
```

**Train and evaluate one agent:**

```bash
python -m src.train --agent dqn --seed 0 --budget 300000        # or model_based, tabular_q, linear_q, heuristic, random, planner
python -m src.train --agent dqn --help                          # all options
python -m src.evaluate --run runs/dqn_s0 --split test           # add --pipe-gap 90 for a narrower gap
```

Training writes `runs/<run name>/` with the settings, one row per game, the validation scores and the checkpoints.
Model-based RL and tabular Q-learning take about 10 seconds, linear Q-learning less than a minute, DQN about 5 minutes on a CPU.
Options of the tabular methods: `--bins even|uneven|fine`, `--dy2 none|exit|all`, and `--adaptive` for model-based RL.

**Reproduce everything in this README:**

```bash
python -m src.pilot              # hyperparameters           -> results/pilot.md
python -m src.run_all            # all experiments, 5 seeds  -> results/  (one to two hours on 16 cores)
python -m src.fatal_decisions    # analysis in section 7     -> results/fatal_decisions.md  (3 minutes)
python -m src.plots              # only redraw the figures and tables from results/
```

`python -m src.run_all --quick` checks the whole pipeline in under a minute. All random seeds are fixed. On the same computer and with the same
library versions a run gives identical results; on other computers small differences are possible.

**Tests:**

```bash
python -m tests.test_envs            # features, rewards, end of an episode
python -m tests.test_ground_truth    # target pipe and death cause against the environment's internal state
python -m tests.test_pipeline        # training, logging, evaluation
python -m tests.test_agents          # update rules, exploration, planner, reproducibility
python -m tests.test_tabular         # boxes, Q-learning update, value iteration, adaptive boxes, reproducibility
```

**Code:** [`src/envs.py`](src/envs.py) environment, features and rewards · [`src/agents/`](src/agents) one file per method ·
[`src/train.py`](src/train.py), [`src/evaluate.py`](src/evaluate.py) · [`src/experiments.py`](src/experiments.py) all configurations ·
[`src/plots.py`](src/plots.py) figures and tables.

## 10. Conclusion and limitations

**What we learned**

1. A good description of the state was worth more than a stronger algorithm. Linear Q-learning with five sensible features is far better than DQN with
   raw observations.
2. With the same features, the neural network is better than the linear function: it learns faster and kills the bird 3 times less often per pipe.
3. Small, game-specific decisions matter. Letting the exploring bird flap with probability 0.1 instead of 0.5 decided whether linear Q-learning passes 122 pipes or 10.
4. A change that is safe in theory is not always safe in practice: potential-based shaping gave our best DQN and broke linear Q-learning.
5. Knowing the physics is still unbeatable here: with the normal gap a simple search never dies.
6. A table needs experience, a function generalises. With 300,000 steps the tabular methods stay at the heuristic's level; with ten times more,
   model-based RL with well placed bins comes close to DQN. Having a model was not an advantage by itself: with even bins model-free Q-learning was better.
7. Finding the cause of a failure is not the same as fixing it. Taking away the late flaps proved that they kill the bird, but the obvious feature for it did not make the agent learn this.

**Limitations**

- **No run converged.** The results depend on keeping the best validation checkpoint. The last checkpoint is much worse.
- **Five seeds are few.** Most differences in E5 and E8, and those of DQN in E3, may be chance.
- **Our best setting is not our main DQN.** DQN with shaping ($w = 10$ or 30) was better than the reference, but we fixed the reference before looking at
  any test game and did not change it afterwards.
- **The features contain our knowledge of the game** (target pipe, distance to the gap). An agent that plays from pixels or raw observations would need far more training.
- **The tabular methods were tuned at 300,000 steps.** The 3,000,000-step runs reuse these settings, and tabular Q-learning was not run
  with uneven bins at 3,000,000 steps, so the two methods are compared at the longer budget only with even bins.
- **The policies are specialised.** They were trained on one gap size and fail on narrower ones.

**What we would try next:** make learning more stable first. Averaging checkpoints after training already helped DQN, so averaging during training (a slowly moving target
network) and a smaller final learning rate are the natural next steps. Then train DQN with shaping for longer and with several gap sizes.

## References

- Course slides CMP4501, lectures 6–9 (MDPs, reinforcement learning), adapted from UC Berkeley CS188.
- V. Mnih et al., *Human-level control through deep reinforcement learning*, Nature, 2015 (DQN).
- A. Ng, D. Harada, S. Russell, *Policy invariance under reward transformations*, ICML, 1999 (shaping).
- M. Kubovčík, [`flappy-bird-gymnasium`](https://github.com/markub3327/flappy-bird-gymnasium), version 0.4.0.

## AI use declaration

We used an AI assistant (Claude, through Claude Code) for the parts below. The group chose the environment, the methods and who works on which part.

| Part | How AI was used |
|---|---|
| Project plan and experiment design | drafted and reviewed together with the assistant |
| Code: environment wrapper, random, heuristic, planner, linear Q-learning, DQN, training, evaluation, figures, videos, tests | written with the assistant |
| Running the experiments, failure analysis | done with the assistant |
| Text of this README | drafted by the assistant from the measured results |
| Model-based RL, tabular Q-learning | the author chose the methods and proposed the uneven bins, the adaptive boxes (splitting the boxes with the most doomed steps) and `dy2` as a category; the code, the experiments and the analysis were written and run with the assistant; the text of these parts was drafted by the assistant from the measured results |

No reinforcement learning library was used. All numbers, figures and videos come from the code in this repository and can be reproduced with the commands in section 9.
