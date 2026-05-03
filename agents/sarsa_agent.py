"""
SARSA Agent (On-policy TD Control)

Uses the same state discretisation as QLearningAgent but applies the
on-policy update rule:
    Q(s, a) += α * [r + γ * Q(s', a') - Q(s, a)]
where a' is selected by the current ε-greedy policy.
"""

from __future__ import annotations

import numpy as np
import pickle
import os
from config import TRAINING_CONFIG, HOSPITAL_CONFIG


class SARSAAgent:
    """
    On-policy tabular SARSA with epsilon-greedy exploration.

    The agent pre-selects the next action a' during `update()` so that the
    TD backup stays on-policy.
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

        self.q_table: dict[tuple, np.ndarray] = {}

        self.episode_rewards: list[float] = []
        self.epsilons: list[float] = []

    # ------------------------------------------------------------------
    # State discretisation (identical to Q-Learning)
    # ------------------------------------------------------------------

    def _discretise(self, obs: np.ndarray) -> tuple:
        cfg = HOSPITAL_CONFIG
        bins = [
            int(obs[0] / (cfg["total_general_beds"] / 5 + 1e-9)),
            int(obs[1] / (cfg["total_icu_beds"] / 5 + 1e-9)),
            int(obs[2] / (cfg["total_ventilators"] / 5 + 1e-9)),
            int(obs[3] / (cfg["max_queue_size"] / 5 + 1e-9)),
            int(obs[4] / (cfg["max_queue_size"] / 5 + 1e-9)),
            int(obs[5] / (cfg["max_queue_size"] / 5 + 1e-9)),
            int(obs[6]),
            int(obs[7]),
            int(obs[8]),
            int(obs[9] * 5),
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
    # On-policy SARSA update
    # ------------------------------------------------------------------

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_action: int,
        done: bool,
    ):
        """
        SARSA update using the actual next action a' (on-policy).

        Q(s,a) += α * [r + γ * Q(s',a') - Q(s,a)]
        """
        state = self._discretise(obs)
        next_state = self._discretise(next_obs)

        q_current = self._get_q(state)[action]
        q_next = 0.0 if done else self._get_q(next_state)[next_action]

        td_target = reward + self.gamma * q_next
        self._get_q(state)[action] += self.lr * (td_target - q_current)

    def end_episode(self, total_reward: float):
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
