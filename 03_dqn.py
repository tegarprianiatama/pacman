"""
03_dqn.py — Deep Q-Network (DQN) for Pac-Man Grid
==================================================
Approach: DQN (Mnih et al., 2015)

Why DQN solves the Q-table problem:
  Q-table: 7×7 grid × 7×7 ghost × 2^9 food = ~100K+ unique states
  DQN: Neural Network approximation → generalises to unseen states

Key components:
  1. Policy Network     — predicts Q(s,a)
  2. Target Network     — stable Q-target (slow update)
  3. Experience Replay  — buffer (s,a,r,s',done), sample random batch
  4. ε-greedy decay     — exploration → exploitation

State vector (NN input, 20 features):
  - Pac-Man position (row, col) normalised
  - Ghost position (row, col) normalised
  - Manhattan distance to ghost (normalised)
  - Nearest food direction (dr, dc) normalised
  - Number of remaining food (normalised)
  - 4 booleans: whether a wall is at Pac-Man's UP/DOWN/LEFT/RIGHT
  - 4 booleans: whether a wall is at the Ghost's UP/DOWN/LEFT/RIGHT
  - Absolute position of the nearest food (row, col)
  - 2 booleans: ghost quadrant relative to Pac-Man

Run: python 03_dqn.py
Requirement: pip install torch
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import random
import math
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

from env.grid_env import GridEnv, UP, DOWN, LEFT, RIGHT, ACTION_DELTA, ACTION_NAME

ACTIONS = [UP, DOWN, LEFT, RIGHT]
DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# ── State Encoder ─────────────────────────────────────────────────────────────

def encode_state(raw_state, env):
    pr, pc, gr, gc, food_set = raw_state
    rows, cols = env.rows, env.cols

    features = [
        pr / rows, pc / cols,
        gr / rows, gc / cols,
        (abs(pr - gr) + abs(pc - gc)) / (rows + cols),  # ghost manhattan distance
    ]

    # Nearest food direction
    if food_set:
        nearest = min(food_set, key=lambda f: abs(f[0]-pr) + abs(f[1]-pc))
        features += [(nearest[0] - pr) / rows, (nearest[1] - pc) / cols,
                     nearest[0] / rows, nearest[1] / cols]
    else:
        features += [0.0, 0.0, 0.0, 0.0]

    features.append(len(food_set) / max(1, len(env.food_set) + len(food_set)))  # food ratio

    # Walls around Pac-Man
    for action in ACTIONS:
        dr, dc = ACTION_DELTA[action]
        features.append(float(env._is_wall(pr + dr, pc + dc)))

    # Walls around Ghost
    for action in ACTIONS:
        dr, dc = ACTION_DELTA[action]
        features.append(float(env._is_wall(gr + dr, gc + dc)))

    # Ghost quadrant relative to Pac-Man
    features.append(float(gr > pr))
    features.append(float(gc > pc))

    assert len(features) == STATE_DIM, f"encode_state={len(features)} vs STATE_DIM={STATE_DIM}"
    return torch.tensor(features, dtype=torch.float32, device=DEVICE)

STATE_DIM = 20


# ── Neural Network ─────────────────────────────────────────────────────────────

class DQN(nn.Module):
    def __init__(self, state_dim=STATE_DIM, n_actions=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128),       nn.ReLU(),
            nn.Linear(128, n_actions)
        )

    def forward(self, x):
        return self.net(x)


# ── Experience Replay ──────────────────────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, capacity=10_000):
        self.buf = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buf.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.stack(states),
            torch.tensor(actions, dtype=torch.long, device=DEVICE),
            torch.tensor(rewards, dtype=torch.float32, device=DEVICE),
            torch.stack(next_states),
            torch.tensor(dones, dtype=torch.float32, device=DEVICE),
        )

    def __len__(self):
        return len(self.buf)


# ── DQN Agent ─────────────────────────────────────────────────────────────────

class DQNAgent:
    def __init__(
        self,
        lr=1e-3,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.998,
        batch_size=64,
        target_update=100,   # steps between target network syncs
    ):
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size    = batch_size
        self.target_update = target_update
        self.steps_done    = 0

        self.policy_net = DQN().to(DEVICE)
        self.target_net = DQN().to(DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buffer    = ReplayBuffer()
        self.loss_fn   = nn.SmoothL1Loss()  # Huber loss — more stable than MSE

    def choose_action(self, state_tensor, valid_actions):
        if random.random() < self.epsilon:
            return random.choice(valid_actions)

        with torch.no_grad():
            q_vals = self.policy_net(state_tensor.unsqueeze(0))[0]

        # Mask invalid actions with a very small value
        masked = torch.full((4,), -1e9, device=DEVICE)
        for a in valid_actions:
            masked[a] = q_vals[a]
        return masked.argmax().item()

    def learn(self):
        if len(self.buffer) < self.batch_size:
            return 0.0

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        # Q(s, a) from the policy network
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # max Q(s', a') from the target network
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(1).values
            target_q   = rewards + self.gamma * max_next_q * (1 - dones)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping — prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10)
        self.optimizer.step()

        self.steps_done += 1
        if self.steps_done % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path="dqn_weights.pt"):
        torch.save(self.policy_net.state_dict(), path)
        print(f"Model saved → {path}")

    def load(self, path="dqn_weights.pt"):
        self.policy_net.load_state_dict(torch.load(path, map_location=DEVICE))
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.epsilon = self.epsilon_min
        print(f"Model loaded ← {path}")


# ── Training Loop ──────────────────────────────────────────────────────────────

def train(episodes=3000, max_steps=300, render_every=1000):
    env   = GridEnv()
    agent = DQNAgent()
    rewards_log = []
    losses_log  = []

    print("=== Training DQN Agent ===")
    print(f"Episodes: {episodes} | Device: {DEVICE} | State dim: {STATE_DIM}\n")

    for ep in range(1, episodes + 1):
        raw_state = env.reset()
        state     = encode_state(raw_state, env)
        total_reward = 0
        ep_loss = []

        for _ in range(max_steps):
            valid   = env.valid_actions()
            action  = agent.choose_action(state, valid)
            raw_next, reward, done, info = env.step(action)
            next_state = encode_state(raw_next, env)

            agent.buffer.push(state, action, reward, next_state, done)
            loss = agent.learn()
            if loss:
                ep_loss.append(loss)

            state = next_state
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()
        rewards_log.append(total_reward)
        if ep_loss:
            losses_log.append(sum(ep_loss) / len(ep_loss))

        if ep % 200 == 0:
            avg_r = sum(rewards_log[-200:]) / 200
            avg_l = sum(losses_log[-200:]) / max(1, len(losses_log[-200:]))
            print(f"Episode {ep:4d} | ε={agent.epsilon:.3f} | AvgReward: {avg_r:.1f} | AvgLoss: {avg_l:.4f} | Buffer: {len(agent.buffer)}")

        if ep % render_every == 0:
            print(f"\n--- Demo Episode {ep} ---")
            demo(agent)
            print()

    agent.save()
    return agent, rewards_log


def demo(agent, max_steps=100):
    env = GridEnv()
    raw_state = env.reset()
    state = encode_state(raw_state, env)
    total_reward = 0

    env.render()
    for step in range(max_steps):
        valid  = env.valid_actions()
        action = agent.choose_action(state, valid)
        raw_next, reward, done, info = env.step(action)
        state  = encode_state(raw_next, env)
        total_reward += reward
        env.render()
        print(f"Step {step+1}: {ACTION_NAME[action]} | Reward: {reward} | Total: {total_reward}")
        if done:
            print(f"Done: {info.get('reason','?')}")
            break
    return total_reward


if __name__ == "__main__":
    if "--demo" in sys.argv:
        agent = DQNAgent()
        try:
            agent.load()
        except FileNotFoundError:
            print("dqn_weights.pt not found. Run training first.")
            sys.exit(1)
        demo(agent)
    else:
        agent, log = train(episodes=3000)
        print("\nDemo of the trained agent:")
        demo(agent)
