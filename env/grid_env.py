"""
env/grid_env.py — Custom Pac-Man Grid Environment
Used by all agents (rule-based, Q-learning, DQN).

Grid 7x7:
  P = Pac-Man
  G = Ghost (moves randomly)
  . = Food (dot)
  # = Wall
  ' '= Empty
"""

import random
from copy import deepcopy

WALL  = '#'
FOOD  = '.'
EMPTY = ' '
PACMAN = 'P'
GHOST  = 'G'

# Action constants
UP    = 0
DOWN  = 1
LEFT  = 2
RIGHT = 3
ACTION_DELTA = {UP: (-1,0), DOWN: (1,0), LEFT: (0,-1), RIGHT: (0,1)}
ACTION_NAME  = {UP:'UP', DOWN:'DOWN', LEFT:'LEFT', RIGHT:'RIGHT'}

DEFAULT_GRID = [
    "####### ",
    "#P....#",
    "#.###.#",
    "#.....#",
    "#.###.#",
    "#....G#",
    "#######",
]


class GridEnv:
    """
    State is returned as a tuple:
      (pacman_row, pacman_col, ghost_row, ghost_col,
       frozenset of remaining food positions)

    Reward:
      +10  eat a dot
      -1   each step (encourage efficiency)
      +100 win (all dots eaten)
      -100 caught by ghost (death)
    """

    def __init__(self, grid=None):
        self.base_grid = grid if grid else DEFAULT_GRID
        self.reset()

    def reset(self):
        self.grid = [list(row.ljust(7)) for row in self.base_grid]
        self.rows = len(self.grid)
        self.cols = len(self.grid[0])
        self._parse_initial()
        self.done = False
        self.steps = 0
        return self._state()

    def _parse_initial(self):
        self.food_set = set()
        for r, row in enumerate(self.grid):
            for c, cell in enumerate(row):
                if cell == PACMAN:
                    self.pacman = (r, c)
                    self.grid[r][c] = EMPTY
                elif cell == GHOST:
                    self.ghost = (r, c)
                    self.grid[r][c] = EMPTY
                elif cell == FOOD:
                    self.food_set.add((r, c))

    def _state(self):
        return (
            self.pacman[0], self.pacman[1],
            self.ghost[0],  self.ghost[1],
            frozenset(self.food_set)
        )

    def _is_wall(self, r, c):
        if r < 0 or r >= self.rows or c < 0 or c >= self.cols:
            return True
        return self.grid[r][c] == WALL

    def _move(self, pos, action):
        dr, dc = ACTION_DELTA[action]
        nr, nc = pos[0] + dr, pos[1] + dc
        if self._is_wall(nr, nc):
            return pos  # Stuck, no movement
        return (nr, nc)

    def _move_ghost(self):
        moves = [a for a in ACTION_DELTA if not self._is_wall(
            self.ghost[0] + ACTION_DELTA[a][0],
            self.ghost[1] + ACTION_DELTA[a][1]
        )]
        return self._move(self.ghost, random.choice(moves))

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset() first.")

        self.steps += 1
        self.pacman = self._move(self.pacman, action)
        self.ghost  = self._move_ghost()

        reward = -1  # Each step has a cost

        if self.pacman == self.ghost:
            reward = -100
            self.done = True
            return self._state(), reward, self.done, {"reason": "caught"}

        if self.pacman in self.food_set:
            self.food_set.remove(self.pacman)
            reward += 10

        if not self.food_set:
            reward += 100
            self.done = True
            return self._state(), reward, self.done, {"reason": "win"}

        return self._state(), reward, self.done, {}

    def valid_actions(self):
        return [a for a in ACTION_DELTA
                if not self._is_wall(
                    self.pacman[0] + ACTION_DELTA[a][0],
                    self.pacman[1] + ACTION_DELTA[a][1]
                )]

    def render(self):
        display = deepcopy(self.grid)
        for (r, c) in self.food_set:
            display[r][c] = FOOD
        pr, pc = self.pacman
        gr, gc = self.ghost
        display[pr][pc] = PACMAN
        display[gr][gc] = GHOST
        print("+" + "-" * self.cols + "+")
        for row in display:
            print("|" + "".join(row) + "|")
        print("+" + "-" * self.cols + "+")
        print(f"Food left: {len(self.food_set)}  Steps: {self.steps}")
        print()
