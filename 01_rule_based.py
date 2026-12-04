"""
01_rule_based.py — Traditional Pac-Man AI (BFS Heuristic)
==========================================================
Approach: Rule-Based + BFS (Breadth-First Search)

Logic:
  1. If a ghost is close (Manhattan distance ≤ 2): RUN from the ghost.
  2. If safe: Find the nearest food via BFS, follow that path.

There is no "learning". All logic is hand-coded by the programmer.

Run: python 01_rule_based.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from collections import deque
from env.grid_env import GridEnv, UP, DOWN, LEFT, RIGHT, ACTION_DELTA

ACTIONS = [UP, DOWN, LEFT, RIGHT]


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def bfs_to_target(env, start, target):
    """BFS: return the first action toward the target."""
    queue = deque([(start, [])])
    visited = {start}

    while queue:
        pos, path = queue.popleft()
        if pos == target:
            return path[0] if path else None

        for action in ACTIONS:
            dr, dc = ACTION_DELTA[action]
            npos = (pos[0] + dr, pos[1] + dc)
            if npos not in visited and not env._is_wall(*npos):
                visited.add(npos)
                queue.append((npos, path + [action]))
    return None


def bfs_away_from_ghost(env, pacman, ghost):
    """Find the action that moves Pac-Man away from the ghost."""
    best_action = None
    best_dist = -1

    for action in env.valid_actions():
        dr, dc = ACTION_DELTA[action]
        new_pos = (pacman[0] + dr, pacman[1] + dc)
        dist = manhattan(new_pos, ghost)
        if dist > best_dist:
            best_dist = dist
            best_action = action

    return best_action


def rule_based_agent(env, state):
    pacman = (state[0], state[1])
    ghost  = (state[2], state[3])
    food_set = state[4]

    # Rule 1: Avoid the ghost when close
    if manhattan(pacman, ghost) <= 2:
        return bfs_away_from_ghost(env, pacman, ghost)

    # Rule 2: Chase the nearest food
    if food_set:
        nearest_food = min(food_set, key=lambda f: manhattan(pacman, f))
        action = bfs_to_target(env, pacman, nearest_food)
        if action is not None:
            return action

    # Fallback: first valid move
    valid = env.valid_actions()
    return valid[0] if valid else UP


def run(render=True, max_steps=200):
    env = GridEnv()
    state = env.reset()
    total_reward = 0

    print("=== Rule-Based Pac-Man Agent ===\n")

    for step in range(max_steps):
        if render:
            env.render()

        action = rule_based_agent(env, state)
        state, reward, done, info = env.step(action)
        total_reward += reward

        if render:
            from env.grid_env import ACTION_NAME
            print(f"Step {step+1}: Action={ACTION_NAME[action]}, Reward={reward}, Total={total_reward}")

        if done:
            if render:
                env.render()
                print(f"\nDone! Reason: {info.get('reason','?')} | Total Reward: {total_reward}")
            break
    else:
        if render:
            print(f"\nTimeout ({max_steps} steps). Total Reward: {total_reward}")

    return total_reward


if __name__ == "__main__":
    run(render=True)
