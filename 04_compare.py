"""
04_compare.py — Compare the three agents in one chart
=====================================================
Run: python 04_compare.py

Output: compare_agents.png
Requirement: pip install matplotlib
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import random
import pickle
from collections import defaultdict

from env.grid_env import GridEnv, UP, DOWN, LEFT, RIGHT, ACTION_DELTA

ACTIONS = [UP, DOWN, LEFT, RIGHT]


# ── Helpers ────────────────────────────────────────────────────────────────────

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ── Rule-Based Agent ───────────────────────────────────────────────────────────
from collections import deque

def bfs_to_target(env, start, target):
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        pos, path = queue.popleft()
        if pos == target:
            return path[0] if path else None
        for action in ACTIONS:
            dr, dc = ACTION_DELTA[action]
            npos = (pos[0]+dr, pos[1]+dc)
            if npos not in visited and not env._is_wall(*npos):
                visited.add(npos)
                queue.append((npos, path + [action]))
    return None

def rule_agent(env, state):
    pr, pc, gr, gc, food_set = state
    pacman, ghost = (pr, pc), (gr, gc)
    if manhattan(pacman, ghost) <= 2:
        best = max(env.valid_actions(),
                   key=lambda a: manhattan((pr+ACTION_DELTA[a][0], pc+ACTION_DELTA[a][1]), ghost))
        return best
    if food_set:
        nearest = min(food_set, key=lambda f: manhattan(pacman, f))
        a = bfs_to_target(env, pacman, nearest)
        if a is not None:
            return a
    return env.valid_actions()[0]


# ── Q-Learning Agent (simple, train here) ─────────────────────────────────────

def compact_state(state):
    pr, pc, gr, gc, food_set = state
    ghost_close = int(manhattan((pr,pc),(gr,gc)) <= 2)
    if food_set:
        nearest = min(food_set, key=lambda f: abs(f[0]-pr)+abs(f[1]-pc))
        food_dir = (int(nearest[0]>pr)-int(nearest[0]<pr), int(nearest[1]>pc)-int(nearest[1]<pc))
    else:
        food_dir = (0, 0)
    ghost_dir = (int(gr>pr)-int(gr<pr), int(gc>pc)-int(gc<pc))
    return (pr, pc, ghost_close, ghost_dir, food_dir, len(food_set))

def train_q(episodes=1500):
    env = GridEnv()
    q   = defaultdict(float)
    alpha, gamma, eps = 0.1, 0.95, 1.0

    for ep in range(episodes):
        s = compact_state(env.reset())
        for _ in range(300):
            valid = env.valid_actions()
            a = random.choice(valid) if random.random() < eps else \
                max(valid, key=lambda a: q[(s, a)])
            raw_next, r, done, _ = env.step(a)
            ns = compact_state(raw_next)
            nv = env.valid_actions()
            best_next = max(q[(ns, na)] for na in nv) if nv else 0
            q[(s, a)] += alpha * (r + gamma * best_next - q[(s, a)])
            s = ns
            if done: break
        eps = max(0.05, eps * 0.997)

    def agent(env, state):
        s = compact_state(state)
        valid = env.valid_actions()
        return max(valid, key=lambda a: q[(s, a)])

    return agent


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(agent_fn, label, trials=200, max_steps=300):
    env = GridEnv()
    rewards = []
    wins = 0
    for _ in range(trials):
        state = env.reset()
        total = 0
        for _ in range(max_steps):
            action = agent_fn(env, state)
            state, r, done, info = env.step(action)
            total += r
            if done:
                if info.get("reason") == "win":
                    wins += 1
                break
        rewards.append(total)
    avg = sum(rewards) / len(rewards)
    print(f"{label:20s} | Avg Reward: {avg:7.1f} | Win Rate: {wins/trials*100:.1f}%")
    return rewards


def main():
    print("=== Training Q-Learning Agent... ===")
    q_agent_fn = train_q(1500)

    print("\n=== Evaluating 200 Episodes ===")
    r_rule = evaluate(rule_agent, "Rule-Based (BFS)")
    r_q    = evaluate(q_agent_fn, "Q-Learning")

    # Try to load DQN if available
    dqn_rewards = None
    try:
        import torch
        from env.grid_env import ACTION_DELTA as AD
        sys.path.insert(0, os.path.dirname(__file__))
        from _03_dqn_helpers import encode_state_standalone
    except Exception:
        pass

    try:
        import torch
        from torch import nn

        STATE_DIM = 19
        DEVICE = torch.device("cpu")

        class DQN(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(STATE_DIM, 128), nn.ReLU(),
                    nn.Linear(128, 128),       nn.ReLU(),
                    nn.Linear(128, 4)
                )
            def forward(self, x): return self.net(x)

        from env.grid_env import GridEnv as GE
        from __import__('03_dqn', fromlist=['encode_state', 'DQNAgent']) as dqn_mod
        pass  # skip if import fails
    except Exception:
        pass

    # Plot
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')

        fig, ax = plt.subplots(figsize=(10, 5))

        def smooth(arr, w=20):
            return [sum(arr[max(0,i-w):i+1])/len(arr[max(0,i-w):i+1]) for i in range(len(arr))]

        ax.plot(smooth(r_rule), label='Rule-Based (BFS)', color='blue')
        ax.plot(smooth(r_q),    label='Q-Learning',       color='orange')
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total Reward (smoothed w=20)")
        ax.set_title("Pac-Man Agent Comparison")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("compare_agents.png", dpi=120)
        print("\nChart saved → compare_agents.png")
    except ImportError:
        print("\nMatplotlib not available. Skipping chart.")


if __name__ == "__main__":
    main()
