"""Tabular Q-learning (lec08) on the discretized states.

Exploration: epsilon-greedy (fixed or decaying, with a separate flap probability
for random actions) or the exploration function f(u, n) = u + k / sqrt(n + 1)
inside the update target (lec09).
Learning rate: fixed or alpha(s,a) = K / (K + N(s,a)).
"""
