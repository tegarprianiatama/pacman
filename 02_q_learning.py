"""
02_q_learning.py — Tabular Q-Learning for Pac-Man Grid
=======================================================
Approach: Q-Learning (Model-Free Reinforcement Learning)

Update formula:
  Q(s,a) ← Q(s,a) + α × [r + γ × max Q(s',a') - Q(s,a)]

State representation (discrete):
  (pacman_row, pacman_col, ghost_row, ghost_col,
   frozenset of food positions)

Pure Q-table problem: the state space is HUGE because of food_set.
Interim solution here: use a compact state version (food count + nearest food direction).

Run: python 02_q_learning.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import random
import pickle
from collections import defaultdict
from env.grid_env import GridEnv, UP, DOWN, LEFT, RIGHT, ACTION_DELTA, ACTION_NAME

ACTIONS = [UP, DOWN, LEFT, RIGHT]


def compact_state(state):
    """
    Shrink the state space: replace the food frozenset with:
    - number of remaining food
    - direction of the nearest food (0-3)
    - whether the ghost is close (bool)
    """
    pr, pc, gr, gc, food_set = state

    ghost_close = int(abs(pr - gr) + abs(pc - gc) <= 2)

    if food_set:
        nearest = min(food_set, key=lambda f: abs(f[0]-pr) + abs(f[1]-pc))
        dr = nearest[0] - pr
        dc = nearest[1] - pc
        food_dir = (int(dr > 0) - int(dr < 0), int(dc > 0) - int(dc < 0))
    else:
        food_dir = (0, 0)

    food_count = len(food_set)
    # Ghost direction relative to Pac-Man
    ghost_dir = (int(gr > pr) - int(gr < pr), int(gc > pc) - int(gc < pc))

    return (pr, pc, ghost_close, ghost_dir, food_dir, food_count)


class QLearningAgent:
    def __init__(self, alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995):
        self.alpha   = alpha
        self.gamma   = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table = defaultdict(float)  # (state, action) → Q-value

    def get_q(self, state, action):
        return self.q_table[(state, action)]

    def choose_action(self, state, valid_actions):
        if random.random() < self.epsilon:
            return random.choice(valid_actions)
        return max(valid_actions, key=lambda a: self.get_q(state, a))

    def update(self, state, action, reward, next_state, next_valid, done):
        current_q = self.get_q(state, action)
        if done:
            target = reward
        else:
            best_next = max(self.get_q(next_state, a) for a in next_valid)
            target = reward + self.gamma * best_next
        self.q_table[(state, action)] += self.alpha * (target - current_q)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path="q_table.pkl"):
        with open(path, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
        print(f"Q-table saved: {len(self.q_table)} entries → {path}")

    def load(self, path="q_table.pkl"):
        with open(path, 'rb') as f:
            self.q_table = defaultdict(float, pickle.load(f))
        self.epsilon = self.epsilon_min
        print(f"Q-table loaded: {len(self.q_table)} entries")


def train(episodes=2000, max_steps=300, render_every=500):
    env   = GridEnv()
    agent = QLearningAgent()

    rewards_log = []

    print("=== Training Q-Learning Agent ===")
    print(f"Episodes: {episodes} | α={agent.alpha} | γ={agent.gamma} | ε decay: {agent.epsilon_decay}\n")

    for ep in range(1, episodes + 1):
        raw_state = env.reset()
        state     = compact_state(raw_state)
        total_reward = 0
        render = (ep % render_every == 0)

        for _ in range(max_steps):
            valid = env.valid_actions()
            action = agent.choose_action(state, valid)
            raw_next, reward, done, info = env.step(action)
            next_state = compact_state(raw_next)
            next_valid = env.valid_actions()

            agent.update(state, action, reward, next_state, next_valid, done)
            state = next_state
            total_reward += reward

            if done:
                break

        agent.decay_epsilon()
        rewards_log.append(total_reward)

        if ep % 100 == 0:
            avg = sum(rewards_log[-100:]) / 100
            print(f"Episode {ep:4d} | ε={agent.epsilon:.3f} | Avg Reward (100ep): {avg:.1f} | Q-table size: {len(agent.q_table)}")

        if render:
            print(f"\n--- Render Episode {ep} ---")
            demo(agent)

    agent.save()
    return agent, rewards_log


def demo(agent, max_steps=100):
    """Run one episode without exploration (greedy)."""
    env = GridEnv()
    raw_state = env.reset()
    state = compact_state(raw_state)
    total_reward = 0

    env.render()
    for step in range(max_steps):
        valid = env.valid_actions()
        action = max(valid, key=lambda a: agent.get_q(state, a))
        raw_next, reward, done, info = env.step(action)
        state = compact_state(raw_next)
        total_reward += reward
        env.render()
        print(f"Step {step+1}: {ACTION_NAME[action]} | Reward: {reward} | Total: {total_reward}")
        if done:
            print(f"Done: {info.get('reason','?')}")
            break
    return total_reward


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        agent = QLearningAgent()
        try:
            agent.load()
        except FileNotFoundError:
            print("q_table.pkl not found. Run training first.")
            sys.exit(1)
        demo(agent)
    else:
        agent, log = train(episodes=2000)
        print(f"\nDemo of the trained agent:")
        demo(agent)
