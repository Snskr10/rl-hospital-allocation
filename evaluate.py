"""
Evaluation & Comparison Script

Loads saved models and runs 100 greedy evaluation episodes per agent.
Outputs:
  - Console table with aggregate statistics
  - results/eval_comparison.png  (bar charts)
  - results/eval_metrics.json    (raw numbers)

Usage
-----
    python evaluate.py
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import HOSPITAL_CONFIG, MODELS_DIR, RESULTS_DIR
from hospital_env import HospitalEnv
from agents.q_learning_agent import QLearningAgent
from agents.sarsa_agent import SARSAAgent
from agents.dqn_agent import DQNAgent
from utils.metrics import MetricsTracker


os.makedirs(RESULTS_DIR, exist_ok=True)

EVAL_EPISODES = 100


# ---------------------------------------------------------------------------
# Single-agent evaluation loop
# ---------------------------------------------------------------------------

def evaluate_agent(agent, env: HospitalEnv, episodes: int = EVAL_EPISODES, agent_type: str = "ql") -> list[dict]:
    tracker = MetricsTracker(
        env.total_general_beds, env.total_icu_beds, env.total_ventilators
    )
    summaries = []

    for _ in range(episodes):
        obs, _ = env.reset()
        tracker.reset()
        total_reward = 0.0
        done = False

        if agent_type == "sarsa":
            action = agent.select_action(
                obs, greedy=True, valid_actions=env.get_valid_actions()
            )

        while not done:
            if agent_type == "sarsa":
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                next_action = agent.select_action(
                    next_obs, greedy=True, valid_actions=env.get_valid_actions()
                )
                action = next_action
                obs = next_obs
            else:
                action = agent.select_action(
                    obs, greedy=True, valid_actions=env.get_valid_actions()
                )
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

            tracker.log_resource_snapshot(
                env.occupied_general, env.occupied_icu, env.occupied_ventilators
            )
            total_reward += reward

        summary = tracker.get_episode_summary()
        summary["total_reward"] = total_reward
        summary["avg_wait_time"] = env.get_avg_wait_time()
        summary["denial_rate"] = env.get_denial_rate()
        util = env.get_resource_utilisation()
        summary["utilisation_general"] = util["general"]
        summary["utilisation_icu"] = util["icu"]
        summary["utilisation_ventilators"] = util["ventilators"]
        bd = env.get_denial_breakdown()
        summary["overflow_share_of_arrivals"] = bd["overflow_share_of_arrivals"]
        summary["referrals_per_episode"] = bd["referrals"]
        summaries.append(summary)

    return summaries


# ---------------------------------------------------------------------------
# Load helpers
# ---------------------------------------------------------------------------

def load_agents(env: HospitalEnv):
    agents = {}

    ql_path = os.path.join(MODELS_DIR, "q_learning.pkl")
    if os.path.exists(ql_path):
        ql = QLearningAgent()
        ql.load(ql_path)
        ql.epsilon = 0.0
        agents["Q-Learning"] = ("ql", ql)
    else:
        print(f"  [WARN] {ql_path} not found. Run train.py first.")

    sarsa_path = os.path.join(MODELS_DIR, "sarsa.pkl")
    if os.path.exists(sarsa_path):
        sa = SARSAAgent()
        sa.load(sarsa_path)
        sa.epsilon = 0.0
        agents["SARSA"] = ("sarsa", sa)
    else:
        print(f"  [WARN] {sarsa_path} not found. Run train.py first.")

    dqn_path = os.path.join(MODELS_DIR, "dqn.pt")
    if os.path.exists(dqn_path):
        state_dim = env.observation_space.shape[0]
        dqn = DQNAgent(state_dim=state_dim, n_actions=env.action_space.n)
        dqn.load(dqn_path)
        dqn.epsilon = 0.0
        agents["DQN"] = ("dqn", dqn)
    else:
        print(f"  [WARN] {dqn_path} not found. Run train.py first.")

    return agents


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------

def print_report(results: dict[str, dict]):
    header = (
        f"{'Agent':<15} | {'Avg Reward':>12} | {'Avg Wait':>10} | "
        f"{'Util Gen':>10} | {'Util ICU':>10} | {'Util Vent':>10} | "
        f"{'Denial%':>9} | {'Crit Deny%':>11}"
    )
    sep = "-" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)

    for agent_name, agg in results.items():
        print(
            f"{agent_name:<15} | "
            f"{agg['total_reward']['mean']:>12.2f} | "
            f"{agg['avg_wait_time']['mean']:>10.2f} | "
            f"{agg['utilisation_general']['mean']:>10.3f} | "
            f"{agg['utilisation_icu']['mean']:>10.3f} | "
            f"{agg['utilisation_ventilators']['mean']:>10.3f} | "
            f"{agg['denial_rate']['mean']*100:>8.1f}% | "
            f"{agg['critical_denial_rate']['mean']*100:>10.1f}%"
        )
    print(sep)


# ---------------------------------------------------------------------------
# Bar chart plots
# ---------------------------------------------------------------------------

def plot_comparison(results: dict[str, dict], save_path: str):
    agent_names = list(results.keys())
    colours = ["#2196F3", "#4CAF50", "#FF5722"]

    metrics = [
        ("total_reward",            "Avg Episode Reward",          False),
        ("avg_wait_time",           "Avg Patient Wait Time (steps)", False),
        ("avg_utilisation",         "Avg Resource Utilisation",     True),
        ("denial_rate",             "Patient Denial Rate",          True),
        ("critical_denial_rate",    "Critical Care Denial Rate",    True),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Agent Evaluation Comparison (100 greedy episodes)", fontsize=14, fontweight="bold")
    axes_flat = axes.flatten()

    for idx, (metric, title, is_pct) in enumerate(metrics):
        ax = axes_flat[idx]
        means = [results[a][metric]["mean"] for a in agent_names]
        stds = [results[a][metric]["std"] for a in agent_names]

        if is_pct:
            means = [m * 100 for m in means]
            stds = [s * 100 for s in stds]

        bars = ax.bar(agent_names, means, color=colours[: len(agent_names)],
                      yerr=stds, capsize=5, edgecolor="white", linewidth=0.8)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel("%" if is_pct else "")
        ax.grid(axis="y", alpha=0.3)

        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + (max(stds) * 0.1 if stds else 0),
                f"{val:.1f}{'%' if is_pct else ''}",
                ha="center", va="bottom", fontsize=9,
            )

    # Hide empty subplot
    axes_flat[-1].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Comparison chart saved: {save_path}")


# ---------------------------------------------------------------------------
# Radar chart for holistic view
# ---------------------------------------------------------------------------

def plot_radar(results: dict[str, dict], save_path: str):
    from matplotlib.patches import FancyArrowPatch

    agent_names = list(results.keys())
    colours = ["#2196F3", "#4CAF50", "#FF5722"]

    # Normalise metrics to [0, 1] where 1 = best
    reward_vals = np.array([results[a]["total_reward"]["mean"] for a in agent_names])
    wait_vals = np.array([results[a]["avg_wait_time"]["mean"] for a in agent_names])
    util_vals = np.array([results[a]["avg_utilisation"]["mean"] for a in agent_names])
    denial_vals = np.array([results[a]["denial_rate"]["mean"] for a in agent_names])
    crit_vals = np.array([results[a]["critical_denial_rate"]["mean"] for a in agent_names])

    def norm_max(arr):
        rng = arr.max() - arr.min()
        return (arr - arr.min()) / rng if rng > 1e-9 else np.ones_like(arr) * 0.5

    def norm_min(arr):
        return 1.0 - norm_max(arr)

    categories = ["Reward", "Low Wait", "Utilisation", "Low Denial", "Low Crit Denial"]
    data = np.column_stack([
        norm_max(reward_vals),
        norm_min(wait_vals),
        norm_max(util_vals),
        norm_min(denial_vals),
        norm_min(crit_vals),
    ])

    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    ax.set_title("Agent Capability Radar", fontsize=13, fontweight="bold", pad=20)

    for i, (name, row) in enumerate(zip(agent_names, data)):
        vals = row.tolist() + row[:1].tolist()
        ax.plot(angles, vals, "o-", linewidth=2, label=name, color=colours[i])
        ax.fill(angles, vals, alpha=0.1, color=colours[i])

    ax.set_thetagrids(np.degrees(angles[:-1]), categories)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Radar chart saved: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    env = HospitalEnv(HOSPITAL_CONFIG)
    agents = load_agents(env)

    if not agents:
        print("No trained models found. Please run train.py first.")
        env.close()
        return

    all_results: dict[str, dict] = {}
    raw_results: dict[str, list] = {}

    for display_name, (agent_type, agent) in agents.items():
        print(f"\n  Evaluating {display_name} ({EVAL_EPISODES} episodes)...")
        summaries = evaluate_agent(agent, env, EVAL_EPISODES, agent_type=agent_type)
        agg = MetricsTracker.aggregate(summaries)
        all_results[display_name] = agg
        raw_results[display_name] = summaries
        print(f"    Mean reward: {agg['total_reward']['mean']:.2f} ± {agg['total_reward']['std']:.2f}")

    print_report(all_results)

    out_path = os.path.join(RESULTS_DIR, "eval_metrics.json")
    with open(out_path, "w") as f:
        json.dump(raw_results, f, indent=2)
    print(f"\n  Raw eval metrics saved: {out_path}")

    plot_comparison(all_results, os.path.join(RESULTS_DIR, "eval_comparison.png"))
    plot_radar(all_results, os.path.join(RESULTS_DIR, "eval_radar.png"))

    env.close()
    print("\nEvaluation complete! Check results/ for charts.")


if __name__ == "__main__":
    main()
