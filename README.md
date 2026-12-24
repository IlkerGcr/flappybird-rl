# Reinforcement Learning on Flappy Bird

**CMP4501 Introduction to Artificial Intelligence and Expert Systems · Fall 2026**

  Hüseyin İlker Göçer (2364087) · Mehmet Taha Doğan (2200299) · İbrahim Umut Üstündağ (2367093)

In this project we compare reinforcement learning methods from the course on [`FlappyBird-v0`](https://github.com/markub3327/flappy-bird-gymnasium).
We trained model-based RL, tabular Q-learning, approximate (linear) Q-learning and DQN, and measured them against a random agent and a heuristic that we wrote by hand.

<p align="center"><img src="videos/comparison.gif" width="690"
alt="Random, heuristic, linear Q-learning and DQN playing the same pipes side by side"></p>

*Every agent gets the same pipes here. The random agent dies at the first pipe and the heuristic after 7.*

**Results in short**

- DQN is the best learned agent with **298 ± 86 pipes** on average. Linear Q-learning passes 122 ± 29, the heuristic 30 and the random agent 0. These are averages over 5 training seeds with 100 test games each, and a game stops at 500 pipes.
- What the agent sees matters more than which algorithm it uses. When we give the 12 raw observations instead of our own features, DQN drops from 298 pipes to 4 and linear Q-learning from 122 to 0.
- Most deaths come from the same mistake, a flap in the last three frames before leaving a pipe while the next gap is much lower. We tested this by taking away only these fatal flaps, and the same DQN then passed 441 pipes.
- The tabular methods need a lot more experience. With 300,000 steps, tabular Q-learning (34 ± 18) and model-based RL (20 ± 12) stay near the heuristic. After 3,000,000 steps, and with narrow bins around the gap edges, model-based RL reaches 287 ± 88 pipes.
- Learning is fast but it never really settles. The scores of linear Q-learning and DQN go up and down a lot during training, so it matters almost as much which checkpoint we keep as which method we use.

**Contents:** [1 Environment](#1-environment-and-problem) · [2 Method](#2-method) ·
[3 Reward](#3-reward-and-penalty-design) · [4 Exploration](#4-exploration) ·
[5 Experiments](#5-experiments-and-comparisons) · [6 Results](#6-results) ·
[7 Failures](#7-failure-analysis) · [8 Videos](#8-videos) · [9 How to run](#9-how-to-run) ·
[10 Conclusion](#10-conclusion-and-limitations) · [Division of work](#division-of-work) · [AI declaration](#ai-use-declaration)

## 1. Environment and problem

A bird flies through the gaps between pipes. The pipes move 4 px to the left on every frame, gravity pulls the bird down, and the only thing we control is the flap. The goal is to pass as many pipes as possible. There is no natural end to the game, so a good enough player could go on forever.

<p align="center"><img src="results/figures/check_target_pipe.png" width="850"
alt="Five frames with the target pipe and the distance dy drawn on them"></p>

*In red, the pipe that the bird has to pass next. In yellow, the vertical distance `dy` from the centre of the bird to the centre of the gap. We checked both against the internal state of the environment in [`tests/test_ground_truth.py`](tests/test_ground_truth.py).*

### What the agent sees and does

| | |
|---|---|
| **Observation** | 12 numbers. For 3 pipes the x position, gap top and gap bottom, then the bird's height, vertical velocity and rotation (`use_lidar=False`, raw pixels) |
| **Actions** | 0 = do nothing, 1 = flap |
| **Physics** | A flap sets the velocity to −9 px/frame, gravity adds 1 per frame up to +10. One flap lifts the bird 45 px |
| **Pipes** | Gap of 100 px. Its height is drawn uniformly from 8 values (10 px apart), so two gaps in a row differ by at most 70 px. A new pipe arrives every 37.7 frames on average |
| **End** | The bird hits a pipe or the ground. We also stop an episode at a score limit (100 pipes in training, 500 in the final tests) |

Two details of the environment changed our design.

The first one is that the "next pipe" in the observation is often not the pipe the bird has to pass. Even when the environment already calls a pipe "last", the bird can still hit it. For this reason we find the *target pipe* ourselves, as the first pipe whose right edge is not behind the bird yet.

The second one is the ceiling. Touching it does not kill the bird, it only costs −0.5 per frame. That leaves three ways to die, the upper pipe, the lower pipe and the ground.

### As a Markov decision process

$$M = (S, A, T, R, \gamma)$$

**States $S$.** The true state contains the bird's height $y$, its velocity $v_y$ and the position and gap height of every pipe. Heights and velocities are integers and the pipes move on a 4 px grid, so the MDP is finite. With three visible pipes, however, it has several hundred million states, which is far too many for a plain table.

**Actions $A$** are {nothing, flap}.

**Transitions $T(s, a, s')$.** The physics is deterministic. On every frame we have

```math
v_y' = \begin{cases} -9 & a = \text{flap} \\ \min(v_y + 1, 10) & a = \text{nothing} \end{cases}
\qquad y' = y + v_y' \qquad x_i' = x_i - 4 \ \text{ for every pipe } i
```

Only the gap height of a new pipe is random. When one appears, each of the 8 possible next states has probability $1/8$. On all other frames $T$ is 1 for a single next state and 0 for the rest.

**Rewards $R(s, a, s')$.** For the default reward the first case that applies counts. The variants are in [section 3](#3-reward-and-penalty-design).

```math
R = \begin{cases} -1 & \text{the bird dies} \\ -0.5 & \text{it is above the top of the screen} \\ +1 & \text{it passes the middle of a pipe} \\ +0.1 & \text{otherwise} \end{cases}
```

**Discount $\gamma = 0.99$.** Rewards about $1/(1-\gamma) = 100$ frames ahead still count, and this is 2 to 3 pipes. With $\gamma = 0.9$ the horizon would only be 10 frames, less than one pipe. We test this in E8.

**Termination.** Dying ends the episode and the value after it is 0. Reaching the score limit is different, because it only *truncates* the episode. The bird could have continued, so the target still uses the value of the next state.

We look for a policy $\pi$ that maximises the expected discounted return $\mathbb{E}\left[\sum_t \gamma^t r_{t+1}\right]$. The best possible action values satisfy the Bellman equation (lec06), and the best policy picks $\arg\max_a Q^\ast(s,a)$.

$$Q^\ast(s,a) = \sum_{s'} T(s,a,s') \left[ R(s,a,s') + \gamma \max_{a'} Q^\ast(s',a') \right]$$

Our RL agents do not know $T$ and $R$. Q-learning gets around this by replacing the sum over $s'$ with the single transitions that the agent experiences.

### Features used instead of the true state

From the observation we derive five features ([`src/envs.py`](src/envs.py)).

| Feature | Meaning |
|---|---|
| `dx` | horizontal distance to the target pipe (negative while inside it) |
| `dy` | bird centre minus gap centre (positive = the bird is too low) |
| `vy` | vertical velocity |
| `dy2` | height of the next gap minus height of the target gap |
| `next_visible` | is the next pipe on the screen yet? |

The absolute height of the bird is left out on purpose. The agent then cannot see how close the ground and the ceiling are, so the Markov property holds only approximately. In return every gap looks the same to it, and there is much less to learn.

## 2. Method

We go from simple methods to complex ones, and each step deals with a limit of the one before.

| Method | Learns? | Uses | Lecture |
|---|---|---|---|
| Random | no | nothing (flaps with probability 0.5) | – |
| Heuristic | no | `dy`, `vy` | – |
| Model-based RL | yes | discretised state | lec06–08 |
| Tabular Q-learning | yes | discretised state | lec08 |
| Linear Q-learning | yes | features | lec09 |
| DQN | yes | features | lec09 |
| Planner | no | the known physics | lec02–03, lec07 |

No learning algorithm comes from a library. PyTorch is only there for the neural network and its gradients.

### References that do not learn

**Heuristic** ([`heuristic.py`](src/agents/heuristic.py)). It flaps if the bird would otherwise be more than 22.5 px below the gap centre on the next frame.

$$\text{flap} \iff dy + \min(v_y + 1,\ 10) > 22.5$$

Since 22.5 px is half the height of one flap, the bird swings evenly around the gap centre. The rule comes from the physics. We fixed it before running any RL experiment and never tuned it on scores.

**Planner** ([`planner.py`](src/agents/planner.py)). The planner knows the physics exactly and searches for a sequence of flaps that survives until every visible pipe is passed. It is a depth-first search over (frame, $y$, $v_y$), at most 71 frames ahead, and it only uses what is on the screen. We do not see it as a competitor, because the RL agents have to learn from experience what the planner already knows. It is there to show how well the game can be played.

### Model-based RL and tabular Q-learning

These two methods keep one value per state and action in a table, and for that the number of states has to be finite.

**States as boxes** ([`tabular.py`](src/agents/tabular.py)). We cut the features into bins and call one combination of bins a *box*. A box is one row of the table, so all situations that fall into it share the same values and the same action.

| Number | Meaning | Bins (reference) |
|---|---|---|
| `dx` | horizontal distance to the target pipe | 10 equal bins from −52 to 230 px (28 px each) |
| `h` | bird's top edge minus the gap's bottom edge, $h = dy - 62$ | 20 equal bins from −205 to 205 px (20.5 px each) |
| `vy` | vertical velocity | 20 bins, one for every possible value |

We use `h`, which is just `dy` with a shifted zero, because the dangerous heights are easier to read in it. The bird touches the upper pipe at $h = -100$ and the lower pipe at $h = -24$. In total the reference table has 10 × 20 × 20 = 4,000 boxes. `dy2` is not part of it, but we try it in E6. When both actions have the same value, for example in a box that was never visited, the bird does nothing.

**Tabular Q-learning** ([`tabular_q.py`](src/agents/tabular_q.py)) learns the values directly from each transition and needs no model. With $d = 1$ if the bird died and 0 otherwise, the update is

$$Q(s,a) \leftarrow Q(s,a) + \alpha(s,a) \left[ r + \gamma (1-d) \max_{a'} Q(s',a') - Q(s,a) \right], \qquad \alpha(s,a) = \frac{K}{K + N(s,a)}$$

where $N(s,a)$ counts how many times this box and action were updated. Every box therefore has its own learning rate, large at the beginning and small once the box is well known. In the pilot $K = 100$ worked best.

**Model-based RL** ([`model_based.py`](src/agents/model_based.py)) learns the MDP first and solves it afterwards. It counts how often action $a$ was taken in box $s$, $N(s,a)$, and how often this led to box $s'$, $N(s,a,s')$. From these counts we get an estimated model.

$$\hat T(s,a,s') = \frac{N(s,a,s')}{N(s,a)}, \qquad \hat R(s,a) = \frac{\text{sum of rewards after } (s,a)}{N(s,a)}$$

Value iteration (lec06) then solves this model every 5,000 steps and before every checkpoint.

$$Q(s,a) = \hat R(s,a) + \gamma \sum_{s'} \hat T(s,a,s') \max_{a'} Q(s',a')$$

Death is a terminal state with value 0. If an action was never tried in a box there is no model for it, so its value is $-\infty$ and the agent prefers the action it has tried.

The main difference between the two is how they use the data. Q-learning uses each transition once and for one value only, while model-based RL goes back to all transitions in every planning round. The price is that it has to trust its model. If one box mixes situations with different outcomes, the model simply averages them.

**Adaptive boxes** (`--adaptive`). Model-based RL can also split its boxes by itself, so that we do not have to choose the bins by hand. We call a stored step *doomed* if the bird died within the next 20 steps. A box is split once it has at least 100 visits and between 5 and 95 % of its steps are doomed. It is cut in half along `dx`, `h` or `vy`, wherever the cut separates doomed and safe steps best (Gini impurity). Splitting starts after the first 20 % of the training.

### Linear Q-learning

A table learns every cell separately. Linear Q-learning ([`linear_q.py`](src/agents/linear_q.py)) uses a weighted sum of features instead, so what it learns in one state also carries over to similar ones.

$$Q(s,a) = w_a^\top f(s)$$

After each transition $(s, a, r, s')$, again with $d = 1$ if the bird died, the weights are updated as follows.

$$\delta = r + \gamma (1 - d) \max_{a'} Q(s', a') - Q(s, a), \qquad w_a \leftarrow w_a + \alpha_t \delta f(s)$$

Here $w_a$ is the weight vector of action $a$, $\delta$ the TD error and $\alpha_t$ the learning rate. Whether to flap depends on position and velocity together, which is why the feature vector also contains products.

$$f(s) = [1,\ dx,\ dy,\ v_y,\ dy^2,\ dx \cdot v_y,\ dy \cdot v_y,\ \mathbb{1}(dy > 0),\ dy_2,\ \text{next visible}]$$

All features are scaled to a similar range. As in lec08 the learning rate falls over time, $\alpha_t = \alpha_0 \frac{K}{K + t}$ with $\alpha_0 = 0.01$ and $K = 100{,}000$ steps.

### DQN

The products in $f(s)$ had to be designed by hand. DQN ([`dqn.py`](src/agents/dqn.py)) replaces the linear function with a neural network that can find such combinations itself, so it only gets the five basic features. For a batch of stored transitions it minimises

$$L(\theta) = \text{Huber}\big(y - Q(s, a; \theta)\big), \qquad y = r + \gamma (1 - d) \max_{a'} Q(s', a'; \theta^-)$$

Two additions keep the learning stable. The first is a **replay buffer**. Frames that follow each other are almost identical, and training on random samples from the last 50,000 transitions breaks this correlation. The second is a **target network** $\theta^-$, a copy of $\theta$ that we refresh only every 1,000 steps. Without it the target would move with every update.

| DQN setting | Value | | DQN setting | Value |
|---|---|---|---|---|
| Network | 5 – 64 – 64 – 2, ReLU | | Replay buffer | 50,000 |
| Optimizer | Adam, gradient norm ≤ 10 | | Batch size | 64, one update per step |
| Learning rate | $10^{-3} \cdot \frac{K}{K+t}$, $K = 10{,}000$ | | Target network copy | every 1,000 steps |
| Discount $\gamma$ | 0.99 | | Learning starts after | 1,000 steps |

## 3. Reward and penalty design

Our default is the reward of the environment itself. No matter which reward an agent was trained with, we always evaluate it by the number of pipes passed.

| Event | Default | Sparse | Potential-based shaping |
|---|---|---|---|
| Staying alive for a frame | +0.1 | **0** | +0.1 |
| Passing a pipe | +1 | +1 | +1 |
| Dying | −1 | −1 | −1 |
| Above the top of the screen, per frame | −0.5 | −0.5 | −0.5 |
| Extra term | – | – | $F = \gamma \Phi(s') - \Phi(s)$ |

These values overwrite each other and are not added up. If the bird dies on the same frame in which it passes a pipe, it gets −1 and not 0.

The **sparse** reward gives nothing for staying alive. There are about 38 frames between two pipes, and we wanted to know if the small reward on each of them is a useful hint or only noise.

**Shaping** rewards the bird for moving towards the gap centre, with $\Phi(s) = -w \cdot |dy| / 512$ and $\Phi = 0$ after death. Because the extra term is a difference of potentials, the optimal policy stays the same ([Ng, Harada and Russell, 1999](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)). A simple bonus for being near the centre would not give this guarantee. With $w = 1$ the term is tiny next to the +0.1 for staying alive, so we also test $w = 10$ and $w = 30$.

The LIDAR mode of the environment has a hidden −0.5 penalty for being close to a pipe. We use the feature observation, where this penalty does not exist.

## 4. Exploration

All learning agents use **ε-greedy**. With probability $\varepsilon$ they take a random action, otherwise the best one they know. In the formula $t$ is the training step, $B$ the number of training steps of the run, $f$ the part of the training in which $\varepsilon$ falls and $\varepsilon_{\text{end}}$ its final value.

```math
a_t = \begin{cases} \text{flap with probability } p_{\text{flap}} \text{, else nothing} & \text{with probability } \varepsilon_t \\ \arg\max_a Q(s_t, a) & \text{with probability } 1 - \varepsilon_t \end{cases}
\qquad \varepsilon_t = \max\left(\varepsilon_{\text{end}},\ 1 - (1 - \varepsilon_{\text{end}}) \frac{t}{f B}\right)
```

**How exploration changes over time.** $\varepsilon$ falls linearly from 1 to 0.01 and then stays there. For tabular and linear Q-learning this takes the first half of the training ($f = 0.5$), for DQN and model-based RL the first 30 % ($f = 0.3$). Model-based RL stops at 0.05, since this was better in the pilot. So the agent explores almost all the time at first and mostly uses what it has learned at the end. The learning rate falls too, except in model-based RL, which has none. Early mistakes can be corrected quickly that way, and late updates stay small. E3 compares this with a constant $\varepsilon = 0.1$.

<p align="center"><img src="results/figures/schedules.png" width="760"
alt="Exploration rate and learning rate during training"></p>

**What a random action is.** This choice matters a lot in Flappy Bird. With fair coin flips the bird flaps every second frame, climbs to the ceiling and dies at the first pipe. Our random agent does exactly this in every episode and never reaches the second pipe. In our exploring steps the bird therefore flaps only with probability **`p_flap` = 0.1**, which E4 compares with 0.5.

Evaluation is always greedy ($\varepsilon = 0$).

## 5. Experiments and comparisons

### Setup

- Every method gets the same budget of 300,000 environment steps per run and 5 training seeds (0–4). A few runs are longer. They are marked and not part of the main comparison.
- We use three separate sets of games. Every 10,000 steps (100,000 in the 3M runs) the agent plays 20 *validation* games without exploration, at most 100 pipes each, and we keep the checkpoint with the best score. The final numbers come from 100 *test* games of at most 500 pipes, which were not used for any choice.
- A seed fixes the gap heights, so all agents face the same pipes.
- Our main metric is the number of pipes passed. We average over the 100 games of a run first and then take mean ± std over the 5 training seeds, because only the training runs are independent.
- We also report deaths per pipe, $\frac{\text{deaths}}{\text{pipes passed} + \text{deaths}}$. Unlike the score, it still makes sense when games are stopped at the limit.
- The hyperparameters come from a pilot with 9 settings per learning method and 3 other training seeds (100–102), judged only on validation games ([all settings](results/pilot.md)). Every method got the same tuning effort. Before the pilot we did some smaller trial runs, partly with training seeds 0–2 and also only on validation games. They gave us the ranges and the faster ε schedule of DQN.

Each experiment changes one thing compared with the reference settings of section 2. Where we changed two, the name says so, as in "uneven bins, 3M steps".

| | Question | Compared |
|---|---|---|
| E1 | Which method plays best? | all agents, same budget |
| E2 | Does learning a model help? | model-based RL and tabular Q-learning, each with 300,000 and 3,000,000 steps |
| E3 | Does ε have to fall? | falling ε, constant ε = 0.1, exploration function (tabular Q-learning) |
| E4 | How often should an exploring bird flap? | `p_flap` = 0.1, 0.5 |
| E5 | Does the learning rate have to fall? | falling, constant |
| E6 | How should the state be cut into boxes? | even, uneven, fine and adaptive boxes, `dy2` as a fourth number |
| E7 | Does a different reward help? | default, sparse, shaping with three strengths |
| E8 | How far ahead must the agent look? | γ = 0.9, 0.95, 0.99 |
| E9 | Do our derived features help? | 12 raw observations (DQN also with 1,000,000 steps), derived features |
| E10 | What do DQN's two additions bring? | without target network, with a tiny replay buffer |
| E11 | Does the policy work on other gap sizes? | gaps of 110 to 80 px, no retraining |
| E12 | Where and why does the bird die? | all agents |

### What each design choice changes

Every experiment has only 5 training runs, so we have to be careful with the numbers. We call a difference *clear* when all 5 seeds agree **and** the 95 % confidence interval of the paired difference does not contain 0. Five equal signs alone would happen by chance in 1 of 16 comparisons. The table has 41 comparisons, so one or two of the weaker "clear" ones may still be luck. The large ones are not.

<p align="center"><img src="results/figures/ablations.png" width="900"
alt="Test score of every ablation for all four learning methods"></p>

*Large dots are the mean of 5 seeds, lines show ± 1 std and small dots are single seeds. The dashed line is the reference. Note that the four panels have different scales.*

<details><summary><b>Table with all numbers</b></summary>

"Difference" compares runs with the same training seed. The 95 % confidence interval (Student t) is in brackets, and the value is bold if 0 is outside. "Steps to 20" is the first evaluation with at least 20 pipes on the validation games.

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

**Model-based or model-free (E2).** Learning a model did not turn out to be an advantage. With the same 4,000 boxes and 300,000 steps, tabular Q-learning passes 34 pipes and model-based RL 20. This difference is not clear (4 of 5 seeds), and on the validation games of the pilot the order was even the other way round (39 against 61). Ten times more steps help both methods with every seed. Tabular Q-learning then reaches **151** pipes and model-based RL 73, again better for Q-learning with 4 of 5 seeds and again not clear. One reason could be that a box 20 px high mixes heights where a flap is safe with heights where it is fatal, and the model averages them. We did not test this.

**Discretisation (E6).** How we cut the state matters a lot, but only when there is enough experience. We compared three fixed layouts.

| Layout | Boxes | Bins |
|---|---|---|
| even (reference) | 4,000 | all of the same size |
| uneven | 4,000 | `h` in 8 px steps between the two gap edges, `dx` in 20 px steps near the pipe, both wider elsewhere |
| fine | 7,200 | the narrow bins of "uneven", and nowhere wider than "even" |

At 300,000 steps no layout helps clearly. Fine bins even hurt tabular Q-learning with every seed (34 → 9), because the same experience is spread over more boxes. At 3,000,000 steps the picture is different. Model-based RL passes **287 ± 88** pipes with uneven bins and only 73 with even bins, a gain of 215 pipes (95 % confidence interval 60 to 369) that we see with every seed. In 35 % of its games it reaches the limit of 500. That is about the level of DQN (298), although with ten times the experience.

The other two ideas did not change much. Adaptive boxes reach 32 pipes against 20, which is not a clear difference, and in 300,000 steps only 8 to 80 boxes are split. Adding `dy2` near the exit of a pipe makes no difference at this budget either (19 against 21 with uneven bins).

**Features (E9).** This is the largest effect of all. Linear Q-learning and DQN both fail on the raw observations. For linear Q-learning there is no way around it, since what matters is the distance between bird and gap, and *which* pipe counts changes during the game. No fixed weighted sum can express that. A neural network could learn it, but within 300,000 steps ours did not (4 pipes). More experience alone was not enough either, as it passes only 5 pipes after 1,000,000 steps. We should add that the learning rate was tuned with the derived features, so other settings may suit the raw observations better.

**Exploration (E3, E4).** Using fair coin flips as exploring steps (`p_flap` = 0.5) lowered the score of linear Q-learning and DQN with every seed. Linear Q-learning almost stops learning (10 pipes). For DQN the size of the loss is uncertain. It recovers once ε is small, but needs 230K steps instead of 30K to reach 20 pipes. A constant ε = 0.1 gives linear Q-learning a faster start (20K instead of 80K steps) and a lower end with every seed (74 instead of 122), while the DQN runs vary too much for a conclusion. For tabular Q-learning we also tried the exploration function of lec09, $f(u, n) = u + k / \sqrt{n + 1}$, which makes rarely tried actions look better in the update target. With $k = 1$ we saw no reliable difference (31 against 34).

**Learning rate (E5).** With a constant α = 0.1 linear Q-learning does not learn at all. With α = 0.01 the falling schedule is better for 4 of 5 seeds. For DQN there is no reliable difference on the test games. Tabular Q-learning learned almost nothing in the pilot with a fixed α = 0.1, only 2 validation pipes against 39 with one learning rate per box. Compared with the best fixed value, α = 0.5, the gain on the test games is not clear (34 against 21, better with 3 of 5 seeds).

**Reward (E7).** The same shaping helps DQN and hurts linear Q-learning. With $w = 1$, 10 and 30, DQN reaches 367, **425** and 446 pipes instead of 298. The gain is clear for $w = 10$ and likely for $w = 30$ (4 of 5 seeds, but the runs vary more). Linear Q-learning gets worse the stronger the shaping is (91, 47 and 22 pipes).

Why does this not contradict the theorem? It only says that the *optimal policy* stays the same, not that every learner can still represent the values. Shaping adds $-\Phi(s)$ to the Q-values. This has the shape of $|dy|$, and $|dy|$ is not one of our linear features. We checked this afterwards by adding it as a feature. Without shaping it changes nothing (123), but with shaping it brings back a part of the loss (47 → 80 with $w = 10$, 22 → 54 with $w = 30$). So it is one reason, though not the only one. The sparse reward makes no reliable difference, which means that passing pipes and not dying are enough to learn from.

In DQN the shaping fixes exactly the main weakness. At gaps that are at least 40 px lower, the death rate falls from 1.3 % to 0.3 % with every $w$ (see [section 7](#7-failure-analysis)). It does not make learning stable, though. The last checkpoint is still far below the best one, with 68 pipes for $w = 10$ and 35 for $w = 30$.

**Discount (E8).** We expected $\gamma = 0.9$ to fail, because its horizon of 10 frames is shorter than one pipe. It did not. The averages are lower (88 instead of 122 for linear Q-learning, 271 instead of 298 for DQN), but not with every seed, and the difference is within the variation between seeds.

**Stability of DQN (E10).** Without the target network DQN loses 217 pipes on average and gets worse with every seed. Two of the five runs learn almost nothing. A replay buffer of only 1,000 steps makes the curves visibly less stable, but the best checkpoints stay about as good as before.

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

*Mean ± std over 5 training seeds, with 100 test games per run and at most 500 pipes per game. "Last checkpoint" is the agent at the end of training instead of the best one on the validation games. "Last 15 averaged" is explained [below](#learning-curves). The heuristic and the planner are deterministic, so one run is enough. "Steps to 20 pipes" is the median over the seeds, and 20 pipes is about the level of the heuristic.*

DQN beats linear Q-learning with every one of the 5 seeds, by 176 pipes on average (95 % confidence interval 72 to 280). Per pipe it kills the bird about 3 times less often, 0.26 against 0.85 deaths per 100 pipes. It also needs fewer steps to reach 20 pipes (30K against 80K), but about 25 times more computing time. Both are clearly better than the heuristic and the tabular methods, and linear Q-learning manages this with only 10 weights per action.

The tabular methods stay near the heuristic, with 34 and 20 pipes against 30. They learn every box on its own, so nothing carries over to similar states. After 300,000 steps the agent has seen only about 1,600 of the 4,000 boxes (we counted this for seed 0). With ten times more steps tabular Q-learning passes 151 pipes and model-based RL with uneven bins 287, as shown in [E2 and E6](#what-each-design-choice-changes). Even that takes only one minute of training, a quarter of what DQN needs.

The random agent never passes a pipe. As a baseline it is weak, and this is why we also compare with the heuristic. On the other side stands the planner, which knows the physics and passes all 500 pipes in every game. So the game itself is not the limit. The learned agents lose to the planner because they have to discover the physics from experience.

<details><summary><b>More metrics (reward, length of a game, cost of training)</b></summary>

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

*The first two columns are per test game. Training games and deaths are counted over the 300,000 training steps.*

</details>

### Learning curves

<p align="center"><img src="results/figures/learning_curves.png" width="900"
alt="Validation score during training, mean over seeds and each seed on its own"></p>

*The mean over 5 seeds is at the top. Below it every line is a single seed.*

Linear Q-learning and DQN pass the heuristic early, but after that the score does not settle. A linear Q-learning run can fall from 82 pipes to 1 within 10,000 steps and come back, and DQN runs lose and regain 40 pipes. This is why the last checkpoint is so much worse than the best one (103 against 298 for DQN). Our explanation is that the decision that kills the bird is a single flap, a few frames too late ([section 7](#7-failure-analysis)). A small change of the Q-values is enough to flip it, and since all states share the same weights, every update changes all of them at once.

The curves of the tabular methods are calmer, because there an update changes only one box. Tabular Q-learning starts late and needs about 100K steps to pass a pipe. At 300,000 steps its last checkpoint is as good as the best one (37 against 34), and for model-based RL the two are also close (17 against 20). In the 3M runs this is no longer true. Tabular Q-learning falls from 151 to 38 and model-based RL with uneven bins from 287 to 223, and we did not find out why.

**Can we get a good agent without choosing a checkpoint?** We let the last 15 checkpoints, which cover the second half of training, decide together by averaging their Q-values. The idea and the number 15 were chosen on the pilot runs (seeds 100–102, validation games) and then tested once. For DQN this more than doubles the score at the end of training, from 103 to **224 ± 69** pipes, and it is better with every seed. The errors of single checkpoints seem to cancel out in part. Linear Q-learning does not profit (45 instead of 46), and for both methods the best validation checkpoint is still better. Only for tabular Q-learning does the average beat the best checkpoint (41 against 34, better with 4 of 5 seeds and equal with the fifth).

### Regret

How much does learning cost? To measure this we count the pipes that were lost during training.

<p align="center"><img src="results/figures/regret.png" width="760"
alt="Cumulative deaths and lost pipes during training"></p>

$$\text{Regret}(t) = \sum_{\text{games finished before step } t} \left(100 - \text{pipes passed}\right)$$

A perfect training game has 100 pipes. We plot over environment steps and not over games, because bad agents play more and shorter games. When a curve gets flat, the agent has stopped making mistakes. The curve of DQN flattens first. Tabular Q-learning learns late but then makes few mistakes, while model-based RL keeps losing games at a steady rate. The heuristic has the lowest regret since it plays decently from the first step, but it also never improves.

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

The agents were trained with 100 px gaps only. Wider gaps are no problem for them. With narrower gaps they get worse quickly, and at 85 px the simple heuristic (25 pipes) beats every learned agent (DQN 15, tabular Q-learning 15, linear Q-learning 14, model-based RL 7). Narrow gaps are still playable, as the planner passes 500 pipes at 90 px and 168 at 85 px. It looks like the learned policies have adapted to the safety margins of a 100 px gap.

## 7. Failure analysis

<p align="center"><img src="results/figures/failures.png" width="850"
alt="What the bird hits, and death rate by height step between two gaps"></p>

**Where the bird dies.** For the heuristic, linear Q-learning and DQN, 93 to 97 % of the deaths happen when the next gap is at least 40 px *lower*, although only 1 in 6 pipes is like that. The bird then hits the **upper** pipe. Climbing to a higher gap is almost never a problem. For the tabular methods the share is smaller, 78 % for Q-learning and 61 % for model-based RL. Their coarse boxes also cost deaths at other gaps.

**Why it dies.** It comes down to timing. After a flap the bird needs 19 frames to come back to the height where it flapped, but between leaving one pipe and reaching the next it has only 15 to 20. If it flaps just before the exit, it cannot come down in time.

**Which decision is the fatal one.** At every moment the planner can tell us whether the bird can still be saved. For each death on the test games we went back to the last moment when it could, and looked at what the agent did there ([`fatal_decisions.py`](src/fatal_decisions.py), [results](results/fatal_decisions.md)).

<!-- table:fatal -->
| Agent | Deaths | Late flap, low gap next | Other flap | No flap |
|---|---|---|---|---|
| Heuristic | 100 | 74 % (74) | 18 % (18) | 8 % (8) |
| Model-based RL | 500 | 53 % (267) | 32 % (160) | 15 % (73) |
| Tabular Q-learning | 500 | 53 % (265) | 22 % (110) | 25 % (125) |
| Linear Q-learning | 494 | 86 % (426) | 3 % (17) | 10 % (51) |
| DQN | 326 | 78 % (254) | 1 % (4) | 21 % (68) |
<!-- /table:fatal -->

*A late flap is one in the last 3 frames before leaving the pipe. A low gap means that the next gap is at least 40 px lower.*

**Is the late flap really the cause?** Up to here this is only an observation. To test it, we let the same trained agents play the same test games again, but took away some of their flaps.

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

Without the fatal late flaps the score rises with every seed, from 122 to 312 pipes for linear Q-learning and from 298 to 441 for DQN. The rule has to ask the planner which flaps are fatal, so this is a diagnosis and not a better agent.

We also tried a rule that needs no planner and simply forbids every late flap before a low gap. Linear Q-learning still reaches 285 pipes with it. For DQN it is too crude (322 pipes, better with only 3 of 5 seeds), because it also removes flaps that were necessary, and now the bird hits the *lower* pipe. DQN does flap late at the right moments too. Its problem is that it sometimes picks the wrong ones.

The tabular methods make the same mistake in 53 % of their deaths, but they also die more often from other flaps (22 % for Q-learning, 32 % for model-based RL). When we take away the fatal late flaps, both die less often per pipe with every seed. Tabular Q-learning goes from 34 to 94 pipes and model-based RL from 20 to 86.

As a control we took away flaps at other moments. Linear Q-learning and DQN get much worse, tabular Q-learning somewhat worse, and model-based RL hardly changes. The gain therefore does not come from flapping less in general. Only the heuristic also gains a little when we remove its late flaps before other gaps.

**Do the agents look at the next gap?** We placed the falling bird inside a gap, 6 frames before the exit, and measured how far below the gap centre it is when the agent decides to flap. If the next gap is much lower, a later flap would be the safer choice.

<p align="center"><img src="results/figures/flap_heights.png" width="700"
alt="How far below the gap centre each agent flaps when the next gap is higher, at the same height or lower"></p>

*Mean over 5 seeds for a bird that falls at 9 px per frame. A taller bar means a later flap.*

The three bars of each agent are almost the same, so the next gap hardly changes the decision. For the heuristic and the tabular methods this has to be so, because they do not see `dy2`. Linear Q-learning and DQN do see it, but in this situation linear Q-learning waits only 2 px longer for a lower gap and DQN does not wait longer at all. This fits the late flaps that we found above.

<p align="center"><img src="videos/failure.gif" width="345"
alt="The heuristic and linear Q-learning hit the upper pipe before a lower gap"></p>

*The last 6 seconds of two games. Both birds hit the upper pipe in front of a lower gap.*

**Can we fix it with a better feature?** "Shortly before the exit" (`dx`) and "much lower" (`dy2`) only matter *together*, and our linear features have no product of the two. So we added $dx \cdot dy_2$ and $\mathbb{1}(dx < 0) \cdot dy_2$ and trained 5 new runs. It did **not** help. The new runs pass 117 ± 40 pipes instead of 122 ± 29, and the death rate at these low gaps stayed about the same (5.1 % instead of 4.9 %). The missing product is not what holds linear Q-learning back, then. We think it is the unstable learning itself, where the right timing is found and lost again, but we did not test this directly.

## 8. Videos

All panels of a clip show the same pipes, without exploration. We show training seed 1, which has the **median** test score for both DQN and linear Q-learning, and not our best run. The `.mp4` files are in [`videos/`](videos).

**DQN** after 10K steps (1 pipe), after 20K steps (14 pipes) and with the best checkpoint, our final agent (70K steps, still flying at the end of the clip).

<p align="center"><img src="videos/dqn_stages.gif" width="520"
alt="DQN at three stages of training"></p>

**Linear Q-learning** after 10K steps (1 pipe), after 50K steps (11 pipes) and with the best checkpoint, our final agent (210K steps, still flying at the end of the clip).

<p align="center"><img src="videos/linear_q_stages.gif" width="520"
alt="Linear Q-learning at three stages of training"></p>

## 9. How to run

Tested with Python 3.13 on Windows and Linux. The [automatic tests](.github/workflows/tests.yml) run on every push.

```bash
git clone https://github.com/IlkerGcr/flappybird-rl.git
cd flappybird-rl
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Watch or test our trained agents.** No training is needed, the models are in `results/models/`.

```bash
python -m src.evaluate --run results/models/dqn_s1                    # 100 test games
python -m src.make_videos                                             # the clips of this README
```

**Train and evaluate one agent**

```bash
python -m src.train --agent dqn --seed 0 --budget 300000        # or tabular_q, model_based, linear_q, heuristic, random, planner
python -m src.train --agent dqn --help                          # all options
python -m src.evaluate --run runs/dqn_s0 --split test           # add --pipe-gap 90 for a narrower gap
```

Training writes `runs/<run name>/` with the settings, one row per game, the validation scores and the checkpoints. On a CPU the tabular methods take about 20 seconds, linear Q-learning less than a minute and DQN about 5 minutes. The boxes are set with `--bins even|uneven|fine`, `--dy2 none|exit|all` and, for model-based RL, `--adaptive`.

**Reproduce everything in this README**

```bash
python -m src.pilot              # hyperparameters           -> results/pilot.md
python -m src.run_all            # all experiments, 5 seeds  -> results/  (one to two hours on 16 cores)
python -m src.fatal_decisions    # analysis in section 7     -> results/fatal_decisions.md  (3 minutes)
python -m src.plots              # only redraw the figures and tables from results/
```

`python -m src.run_all --quick` checks the whole pipeline in under a minute. All random seeds are fixed, so a run gives identical results on the same computer with the same library versions. On other computers small differences are possible.

**Tests**

```bash
python -m tests.test_envs            # features, rewards, end of an episode
python -m tests.test_ground_truth    # target pipe and death cause against the environment's internal state
python -m tests.test_pipeline        # training, logging, evaluation
python -m tests.test_agents          # update rules, exploration, planner, reproducibility
python -m tests.test_tabular         # boxes, Q-learning update, value iteration, adaptive boxes
```

**Code**

| File | Content |
|---|---|
| [`src/envs.py`](src/envs.py) | environment, features and rewards |
| [`src/agents/`](src/agents) | one file per method |
| [`src/train.py`](src/train.py), [`src/evaluate.py`](src/evaluate.py) | training and evaluation |
| [`src/experiments.py`](src/experiments.py) | all configurations |
| [`src/plots.py`](src/plots.py) | figures and tables |

## 10. Conclusion and limitations

**What we learned**

1. A good description of the state was worth more than a stronger algorithm. Linear Q-learning with our features is far better than DQN with raw observations.
2. With the same information the neural network beats the linear function. It learns faster and kills the bird 3 times less often per pipe.
3. Small decisions that are specific to the game matter. Letting the exploring bird flap with probability 0.1 instead of 0.5 decided whether linear Q-learning passes 122 pipes or 10.
4. What is safe in theory is not always safe in practice. Potential-based shaping gave us our best DQN and broke linear Q-learning.
5. A table needs experience, while a function generalises. With 300,000 steps the tabular methods stay near the heuristic. With ten times more, model-based RL reaches the level of DQN, but only if the bins are narrow where the decision is hard.
6. Learning a model was not an advantage by itself. With the same even boxes, model-based RL was never clearly better than Q-learning.
7. Knowing the physics is still unbeatable here. With the normal gap a simple search never dies.
8. Finding the cause of a failure does not mean that we can fix it. Taking away the late flaps proved that they kill the bird, but the obvious feature for it did not teach the agent to avoid them.

**Limitations**

- No run converged, so the results depend on keeping the best validation checkpoint. For linear Q-learning, DQN and the 3M runs the last checkpoint is clearly worse.
- Five seeds are few. Most differences in E5 and E8, and those of DQN in E3, may be chance.
- Our main DQN is not our best setting. DQN with shaping ($w = 10$ or 30) scored higher, but we had fixed the reference before looking at any test game and did not change it afterwards.
- Only the tabular methods got 3,000,000 steps, with settings tuned for 300,000. DQN and linear Q-learning might improve with more steps too. We also did not run tabular Q-learning with uneven bins at this budget, so we cannot say which tabular method is better there.
- The features contain our own knowledge of the game, such as the target pipe and the distance to the gap. An agent that plays from pixels or raw observations would need far more training.
- The policies were trained on one gap size and fail on narrower ones.

As a next step we would try to make learning more stable. Averaging checkpoints after training already helped DQN, so averaging during training (a slowly moving target network) and a smaller final learning rate seem natural. After that we would train DQN with shaping for longer and with several gap sizes.

## References

- Course slides CMP4501, lectures 6–9 (MDPs, reinforcement learning), adapted from UC Berkeley CS188.
- V. Mnih et al., *Human-level control through deep reinforcement learning*, Nature, 2015 (DQN).
- A. Ng, D. Harada, S. Russell, *Policy invariance under reward transformations*, ICML, 1999 (shaping).
- M. Kubovčík, [`flappy-bird-gymnasium`](https://github.com/markub3327/flappy-bird-gymnasium), version 0.4.0.

## Division of work

| | Responsible for |
|---|---|
| **Hüseyin İlker Göçer** | environment and features, training and evaluation code, heuristic, planner, linear Q-learning, DQN and their experiments, failure analysis, figures, videos and website |
| **Mehmet Taha Doğan** | discretised states, tabular Q-learning, model-based RL with adaptive boxes, their experiments (E2, E6 and the tabular runs of the others) and tests |

## AI use declaration

We chose the environment, the methods and the split of the work ourselves. The uneven bins, the adaptive boxes and `dy2` as a category were Taha's ideas. During the project we used Claude (through Claude Code) as an assistant.

| Part | How AI was used |
|---|---|
| Experiment plan | drafted and reviewed together with the assistant |
| Code and tests | written with the assistant |
| Experiments and failure analysis | done with the assistant |
| Text of this README | drafted by the assistant from our measured results, then revised after our feedback |

We did not use a reinforcement learning library. All numbers, figures and videos come from the code in this repository and can be reproduced with the commands in section 9.
