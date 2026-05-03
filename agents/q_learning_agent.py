"""
Tabular Q-Learning Agent (Off-policy TD Control)

Discretises the continuous observation vector into a hashable state tuple
and maintains a dictionary-based Q-table for tractable lookup.
"""

from __future__ import annotations

import numpy as np
import pickle
import os
from config import TRAINING_CONFIG, HOSPITAL_CONFIG


class QLearningAgent:
    """
    Off-policy tabular Q-Learning with epsilon-greedy exploration.

    Hyperparameters
    ---------------
    learning_rate  : α  — step size for Q updates
    gamma          : γ  — discount factor
    epsilon        : ε  — initial exploration probability
    epsilon_decay  : multiplicative decay applied after each episode
    epsilon_min    : floor for epsilon
    n_actions      : size of discrete action space (5)
    """

    def __init__(
        self,
        n_actions: int = 5,
        learning_rate: float = TRAINING_CONFIG["learning_rate"],
        gamma: float = TRAINING_CONFIG["gamma"],
        epsilon: float = TRAINING_CONFIG["epsilon_start"],
        epsilon_decay: float = TRAINING_CONFIG["epsilon_decay"],
        epsilon_min: float = TRAINING_CONFIG["epsilon_min"],
    ):
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # Q-table: state_tuple → np.ndarray of shape (n_actions,)
        self.q_table: dict[tuple, np.ndarray] = {}

        # Logging
        self.episode_rewards: list[float] = []
        self.epsilons: list[float] = []

    # ------------------------------------------------------------------
    # State discretisation
    # ------------------------------------------------------------------

    def _discretise(self, obs: np.ndarray) -> tuple:
        """
        Bin the continuous observation into integer buckets.

        obs layout (see hospital_env.py):
          [0] general_beds_avail  (0-50)  → 5 bins of width 10
          [1] icu_beds_avail      (0-15)  → 5 bins of width 3
          [2] ventilators_avail   (0-10)  → 5 bins of width 2
          [3] general_queue_len   (0-30)  → 5 bins of width 6
          [4] icu_queue_len       (0-30)  → 5 bins of width 6
          [5] ventilator_queue_len(0-30)  → 5 bins of width 6
          [6] avg_severity_gen_q  (0-3)   → 3 levels (floor)
          [7] avg_severity_icu_q  (0-3)   → 3 levels (floor)
          [8] avg_severity_vent_q (0-3)   → 3 levels (floor)
          [9] normalised timestep (0-1)   → 5 bins
        """
        cfg = HOSPITAL_CONFIG
        bins = [
            int(obs[0] / (cfg["total_general_beds"] / 5 + 1e-9)),
            int(obs[1] / (cfg["total_icu_beds"] / 5 + 1e-9)),
            int(obs[2] / (cfg["total_ventilators"] / 5 + 1e-9)),
            int(obs[3] / (cfg["max_queue_size"] / 5 + 1e-9)),
            int(obs[4] / (cfg["max_queue_size"] / 5 + 1e-9)),
            int(obs[5] / (cfg["max_queue_size"] / 5 + 1e-9)),
            int(obs[6]),     # severity 0/1/2/3
            int(obs[7]),
            int(obs[8]),
            int(obs[9] * 5),  # 5 time buckets
        ]
        return tuple(np.clip(bins, 0, 4).tolist())

    def _get_q(self, state: tuple) -> np.ndarray:
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.n_actions)
        return self.q_table[state]

    # ------------------------------------------------------------------
    # Policy
    # ------------------------------------------------------------------

    def select_action(
        self,
        obs: np.ndarray,
        greedy: bool = False,
        valid_actions: list[int] | None = None,
    ) -> int:
        state = self._discretise(obs)
        allowed = valid_actions if valid_actions else list(range(self.n_actions))
        if not greedy and np.random.rand() < self.epsilon:
            return int(np.random.choice(allowed))
        q = self._get_q(state)
        return int(max(allowed, key=lambda a: q[a]))

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ):
        state = self._discretise(obs)
        next_state = self._discretise(next_obs)

        q_current = self._get_q(state)[action]
        q_next_max = 0.0 if done else np.max(self._get_q(next_state))

        td_target = reward + self.gamma * q_next_max
        self._get_q(state)[action] += self.lr * (td_target - q_current)

    def end_episode(self, total_reward: float):
        """Call once at the end of every training episode."""
        self.episode_rewards.append(total_reward)
        self.epsilons.append(self.epsilon)
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {
            "q_table": self.q_table,
            "epsilon": self.epsilon,
            "episode_rewards": self.episode_rewards,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = data["q_table"]
        self.epsilon = data.get("epsilon", self.epsilon_min)
        self.episode_rewards = data.get("episode_rewards", [])
