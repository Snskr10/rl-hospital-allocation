"""
Training Script — trains Q-Learning, SARSA, and DQN for 500 episodes each.

Usage
-----
    python train.py

Outputs
-------
  models/q_learning.pkl      — saved Q-table
  models/sarsa.pkl           — saved Q-table
  models/dqn.pt              — saved PyTorch checkpoint
  results/learning_curves.png
  results/training_metrics.json
"""

from __future__ import annotations

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import HOSPITAL_CONFIG, TRAINING_CONFIG, MODELS_DIR, RESULTS_DIR
from hospital_env import HospitalEnv
from agents.q_learning_agent import QLearningAgent
from agents.sarsa_agent import SARSAAgent
from agents.dqn_agent import DQNAgent
from utils.metrics import MetricsTracker


os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

EPISODES = TRAINING_CONFIG["episodes"]


# ---------------------------------------------------------------------------
# Individual training loops
# ---------------------------------------------------------------------------

def train_q_learning(env: HospitalEnv, episodes: int = EPISODES):
    agent = QLearningAgent()
    tracker = MetricsTracker(
        env.total_general_beds, env.total_icu_beds, env.total_ventilators
    )
    all_summaries = []

    print(f"\n{'='*50}")
    print("  Training Q-Learning Agent")
    print(f"{'='*50}")

    for ep in range(episodes):
        obs, _ = env.reset()
        tracker.reset()
        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(obs, valid_actions=env.get_valid_actions())
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.update(obs, action, reward, next_obs, done)

            tracker.log_resource_snapshot(
                env.occupied_general, env.occupied_icu, env.occupied_ventilators
            )
            total_reward += reward
            obs = next_obs

        agent.end_episode(total_reward)
        summary = tracker.get_episode_summary()
        summary["total_reward"] = total_reward
        all_summaries.append(summary)

        if (ep + 1) % 50 == 0:
            avg_r = np.mean([s["total_reward"] for s in all_summaries[-50:]])
            print(
                f"  Episode {ep+1:4d}/{episodes} | "
                f"Avg Reward (last 50): {avg_r:8.2f} | "
                f"eps={agent.epsilon:.4f}"
            )

    agent.save(os.path.join(MODELS_DIR, "q_learning.pkl"))
    print("  Saved: models/q_learning.pkl")
    return agent, all_summaries


def train_sarsa(env: HospitalEnv, episodes: int = EPISODES):
    agent = SARSAAgent()
    tracker = MetricsTracker(
        env.total_general_beds, env.total_icu_beds, env.total_ventilators
    )
    all_summaries = []

    print(f"\n{'='*50}")
    print("  Training SARSA Agent")
    print(f"{'='*50}")

    for ep in range(episodes):
        obs, _ = env.reset()
        tracker.reset()
        total_reward = 0.0
        done = False
        action = agent.select_action(obs, valid_actions=env.get_valid_actions())

        while not done:
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            next_action = agent.select_action(
                next_obs, valid_actions=env.get_valid_actions()
            )
            agent.update(obs, action, reward, next_obs, next_action, done)

            tracker.log_resource_snapshot(
                env.occupied_general, env.occupied_icu, env.occupied_ventilators
            )
            total_reward += reward
            obs = next_obs
            action = next_action

        agent.end_episode(total_reward)
        summary = tracker.get_episode_summary()
        summary["total_reward"] = total_reward
        all_summaries.append(summary)

        if (ep + 1) % 50 == 0:
            avg_r = np.mean([s["total_reward"] for s in all_summaries[-50:]])
            print(
                f"  Episode {ep+1:4d}/{episodes} | "
                f"Avg Reward (last 50): {avg_r:8.2f} | "
                f"eps={agent.epsilon:.4f}"
            )

    agent.save(os.path.join(MODELS_DIR, "sarsa.pkl"))
    print("  Saved: models/sarsa.pkl")
    return agent, all_summaries


def train_dqn(env: HospitalEnv, episodes: int = EPISODES):
    state_dim = env.observation_space.shape[0]
    agent = DQNAgent(state_dim=state_dim, n_actions=env.action_space.n)
    tracker = MetricsTracker(
        env.total_general_beds, env.total_icu_beds, env.total_ventilators
    )
    all_summaries = []

    print(f"\n{'='*50}")
    print("  Training DQN Agent")
    print(f"{'='*50}")

    for ep in range(episodes):
        obs, _ = env.reset()
        tracker.reset()
        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(obs, valid_actions=env.get_valid_actions())
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.push(obs, action, reward, next_obs, done)
            agent.update()

            tracker.log_resource_snapshot(
                env.occupied_general, env.occupied_icu, env.occupied_ventilators
            )
            total_reward += reward
            obs = next_obs

        agent.end_episode(total_reward)
        summary = tracker.get_episode_summary()
        summary["total_reward"] = total_reward
        all_summaries.append(summary)

        if (ep + 1) % 50 == 0:
            avg_r = np.mean([s["total_reward"] for s in all_summaries[-50:]])
            print(
                f"  Episode {ep+1:4d}/{episodes} | "
                f"Avg Reward (last 50): {avg_r:8.2f} | "
                f"eps={agent.epsilon:.4f}"
            )

    agent.save(os.path.join(MODELS_DIR, "dqn.pt"))
    print("  Saved: models/dqn.pt")
    return agent, all_summaries


# ---------------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------------

def _smooth(values: list[float], window: int = 20) -> np.ndarray:
    if len(values) < window:
        return np.array(values)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_learning_curves(
    ql_summaries: list[dict],
    sarsa_summaries: list[dict],
    dqn_summaries: list[dict],
    save_path: str,
):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Training Learning Curves — Hospital RL", fontsize=14, fontweight="bold")

    agents = {
        "Q-Learning": ql_summaries,
        "SARSA": sarsa_summaries,
        "DQN": dqn_summaries,
    }
    colours = {"Q-Learning": "#2196F3", "SARSA": "#4CAF50", "DQN": "#FF5722"}

    # 1. Episode reward
    ax = axes[0, 0]
    for name, summaries in agents.items():
        rewards = [s["total_reward"] for s in summaries]
        smoothed = _smooth(rewards)
        ax.plot(smoothed, label=name, color=colours[name], linewidth=1.5)
    ax.set_title("Episode Reward (smoothed)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.legend()
    ax.grid(alpha=0.3)

    # 2. Average wait time
    ax = axes[0, 1]
    for name, summaries in agents.items():
        wt = [s["avg_wait_time"] for s in summaries]
        smoothed = _smooth(wt)
        ax.plot(smoothed, label=name, color=colours[name], linewidth=1.5)
    ax.set_title("Avg Patient Wait Time (smoothed)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Timesteps")
    ax.legend()
    ax.grid(alpha=0.3)

    # 3. Resource utilisation
    ax = axes[1, 0]
    for name, summaries in agents.items():
        util = [s["avg_utilisation"] for s in summaries]
        smoothed = _smooth(util)
        ax.plot(smoothed, label=name, color=colours[name], linewidth=1.5)
    ax.set_title("Avg Resource Utilisation (smoothed)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Utilisation Rate")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)

    # 4. Denial rate
    ax = axes[1, 1]
    for name, summaries in agents.items():
        dr = [s["denial_rate"] for s in summaries]
        smoothed = _smooth(dr)
        ax.plot(smoothed, label=name, color=colours[name], linewidth=1.5)
    ax.set_title("Patient Denial Rate (smoothed)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Denial Rate")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Learning curves saved: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    env = HospitalEnv(HOSPITAL_CONFIG)
    start = time.time()

    ql_agent, ql_summaries = train_q_learning(env)
    sarsa_agent, sarsa_summaries = train_sarsa(env)
    dqn_agent, dqn_summaries = train_dqn(env)

    elapsed = time.time() - start
    print(f"\n  Total training time: {elapsed:.1f}s")

    # Save summaries for evaluate.py
    training_data = {
        "q_learning": ql_summaries,
        "sarsa": sarsa_summaries,
        "dqn": dqn_summaries,
    }
    metrics_path = os.path.join(RESULTS_DIR, "training_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(training_data, f, indent=2)
    print(f"  Training metrics saved: {metrics_path}")

    # Learning curves plot
    plot_learning_curves(
        ql_summaries,
        sarsa_summaries,
        dqn_summaries,
        save_path=os.path.join(RESULTS_DIR, "learning_curves.png"),
    )

    env.close()
    print("\nTraining complete! Check results/ for plots.")


if __name__ == "__main__":
    main()
