# Pilot

Written by `python -m src.pilot`. Validation seeds, score limit 100, 300,000 steps, mean over training seeds 100–102. K = 0: constant learning rate.

## tabular_q

| Setting | Best validation score | Mean of the last 10 evaluations |
|---|---|---|
| alpha=0.1 | 2.0 | 1.3 |
| alpha=0.3 | 17.3 | 17.1 |
| alpha=0.5 | 28.5 | 24.6 |
| alpha=K/(K+N), K=1 | 1.1 | 1.0 |
| alpha=K/(K+N), K=10 | 17.6 | 16.2 |
| **alpha=K/(K+N), K=100** (chosen) | 38.6 | 34.2 |
| alpha=K/(K+N), K=10, bonus k=0.1 | 20.7 | 17.2 |
| alpha=K/(K+N), K=10, bonus k=1 | 18.9 | 17.2 |
| alpha=0.3, eps-decay-frac=0.2 | 2.9 | 2.8 |

## model_based

| Setting | Best validation score | Mean of the last 10 evaluations |
|---|---|---|
| eps falls over 10%, eps_end=0.0 | 4.1 | 2.8 |
| eps falls over 10%, eps_end=0.01 | 5.8 | 3.7 |
| eps falls over 10%, eps_end=0.05 | 24.7 | 16.6 |
| eps falls over 30%, eps_end=0.0 | 15.2 | 10.5 |
| eps falls over 30%, eps_end=0.01 | 40.4 | 30.9 |
| **eps falls over 30%, eps_end=0.05** (chosen) | 61.3 | 48.9 |
| eps falls over 50%, eps_end=0.0 | 48.3 | 31.6 |
| eps falls over 50%, eps_end=0.01 | 57.1 | 36.3 |
| eps falls over 50%, eps_end=0.05 | 48.2 | 38.5 |

## linear_q

| Setting | Best validation score | Mean of the last 10 evaluations |
|---|---|---|
| alpha=0.001, K=0 | 23.5 | 9.1 |
| alpha=0.003, K=0 | 67.1 | 34.4 |
| alpha=0.01, K=0 | 65.4 | 7.5 |
| alpha=0.03, K=0 | 34.2 | 9.8 |
| alpha=0.003, K=100000 | 52.9 | 16.5 |
| alpha=0.01, K=30000 | 74.9 | 29.1 |
| **alpha=0.01, K=100000** (chosen) | 76.6 | 32.4 |
| alpha=0.03, K=10000 | 71.0 | 27.4 |
| alpha=0.03, K=30000 | 75.8 | 33.8 |

## dqn

| Setting | Best validation score | Mean of the last 10 evaluations |
|---|---|---|
| lr=0.0001, K=0 | 97.6 | 68.1 |
| lr=0.0003, K=0 | 95.7 | 38.4 |
| lr=0.001, K=0 | 93.1 | 21.5 |
| lr=0.0003, K=50000 | 98.2 | 60.6 |
| **lr=0.001, K=10000** (chosen) | 100.0 | 79.1 |
| lr=0.001, K=30000 | 94.0 | 51.7 |
| lr=0.0001, K=0, hidden=128 | 97.3 | 74.5 |
| lr=0.0001, K=0, target-update=5000 | 95.5 | 47.3 |
| lr=0.001, K=10000, hidden=128 | 94.1 | 63.7 |
