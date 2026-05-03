"""
Deep Q-Network (DQN) Agent

Architecture:
    Input(state_dim) → Linear(128, ReLU) → Linear(64, ReLU) → Linear(action_dim)

Features:
  - Experience replay buffer (capacity = 10,000)
  - Separate target network, hard-updated every `target_update_freq` steps
  - Epsilon-greedy exploration with exponential decay
  - PyTorch backend
"""

from __future__ import annotations

import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import TRAINING_CONFIG


# ---------------------------------------------------------------------------
# Neural network
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------

class DQNAgent:
    def __init__(
        self,
        state_dim: int = 10,
        n_actions: int = 5,
        learning_rate: float = 1e-3,
        gamma: float = TRAINING_CONFIG["gamma"],
        epsilon: float = TRAINING_CONFIG["epsilon_start"],
        epsilon_decay: float = TRAINING_CONFIG["epsilon_decay"],
        epsilon_min: float = TRAINING_CONFIG["epsilon_min"],
        batch_size: int = TRAINING_CONFIG["batch_size"],
        buffer_size: int = TRAINING_CONFIG["replay_buffer_size"],
        target_update_freq: int = TRAINING_CONFIG["target_update_freq"],
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = QNetwork(state_dim, n_actions).to(self.device)
        self.target_net = QNetwork(state_dim, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()

        self.replay_buffer = ReplayBuffer(buffer_size)

        self.steps_done = 0
        self.episode_rewards: list[float] = []
        self.epsilons: list[float] = []
        self.losses: list[float] = []

    # ------------------------------------------------------------------
    # Policy
    # ------------------------------------------------------------------

    def select_action(
        self,
        obs: np.ndarray,
        greedy: bool = False,
        valid_actions: list[int] | None = None,
    ) -> int:
        allowed = valid_actions if valid_actions else list(range(self.n_actions))
        if not greedy and np.random.rand() < self.epsilon:
            return int(np.random.choice(allowed))

        state_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_t)
        q_np = q_values.squeeze(0).detach().cpu().numpy()
        return int(max(allowed, key=lambda a: q_np[a]))

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def push(self, obs, action, reward, next_obs, done):
        self.replay_buffer.push(obs, action, reward, next_obs, done)

    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )

        states_t = torch.tensor(states, device=self.device)
        actions_t = torch.tensor(actions, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, device=self.device)
        next_states_t = torch.tensor(next_states, device=self.device)
        dones_t = torch.tensor(dones, device=self.device)

        # Current Q-values for selected actions
        q_values = self.policy_net(states_t).gather(1, actions_t).squeeze(1)

        # Target Q-values (using frozen target network)
        with torch.no_grad():
            q_next = self.target_net(next_states_t).max(dim=1).values
            q_target = rewards_t + self.gamma * q_next * (1.0 - dones_t)

        loss = self.loss_fn(q_values, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.steps_done += 1
        if self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        loss_val = float(loss.item())
        self.losses.append(loss_val)
        return loss_val

    def end_episode(self, total_reward: float):
        self.episode_rewards.append(total_reward)
        self.epsilons.append(self.epsilon)
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "steps_done": self.steps_done,
                "episode_rewards": self.episode_rewards,
            },
            path,
        )

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon_min)
        self.steps_done = checkpoint.get("steps_done", 0)
        self.episode_rewards = checkpoint.get("episode_rewards", [])
