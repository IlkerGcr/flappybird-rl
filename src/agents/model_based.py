"""Model-based RL (lec06-08).

Estimate T(s,a,s') and R(s,a,s') from counts on the discretized states,
solve the learned MDP with value iteration, act with the resulting policy,
collect more data and re-solve every few episodes.
Unvisited (s,a) pairs get an optimistic default value.
"""
