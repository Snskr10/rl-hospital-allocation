"""
Streamlit Frontend — RL-Based Hospital Resource Allocation System

Pre-built dashboard: ships with trained models (`models/`) and metrics (`results/`).
No in-app training — run `python train.py` / `python evaluate.py` only to regenerate.

Pages
-----
1. Overview            — project description, architecture, MDP
2. Live Simulation     — step through an episode with a loaded agent
3. Training Results    — learning curves & training logs from disk
4. Evaluate & Compare  — evaluation metrics & charts from disk
5. Configuration       — hyperparameters reference
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Ensure local modules are importable when launched from any cwd
sys.path.insert(0, os.path.dirname(__file__))

from config import HOSPITAL_CONFIG, TRAINING_CONFIG, MODELS_DIR, RESULTS_DIR
from hospital_env import HospitalEnv
from agents.q_learning_agent import QLearningAgent
from agents.sarsa_agent import SARSAAgent
from agents.dqn_agent import DQNAgent
from utils.metrics import MetricsTracker

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RL Hospital Allocation",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    /* Main background */
    .main { background-color: #0f1117; }
    /* Metric cards */
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1e2130 0%, #252a3a 100%);
        border: 1px solid #2d3250;
        border-radius: 12px;
        padding: 12px 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.4);
    }
    /* Sidebar */
    section[data-testid="stSidebar"] { background-color: #12151f; }
    /* Header strip */
    .header-strip {
        background: linear-gradient(90deg, #1a237e 0%, #283593 50%, #1565c0 100%);
        padding: 18px 28px;
        border-radius: 12px;
        margin-bottom: 20px;
        box-shadow: 0 4px 15px rgba(26, 35, 126, 0.5);
    }
    .header-strip h1 { color: #e8eaf6; margin: 0; font-size: 1.8rem; }
    .header-strip p  { color: #9fa8da; margin: 4px 0 0; font-size: 0.9rem; }
    /* Status badge */
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-green { background: #1b5e20; color: #a5d6a7; }
    .badge-red   { background: #b71c1c; color: #ffcdd2; }
    .badge-blue  { background: #0d47a1; color: #bbdefb; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

st.sidebar.markdown("## 🏥 Hospital RL System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Overview",
        "🎮 Live Simulation",
        "📈 Training Results",
        "📊 Evaluate & Compare",
        "🧪 Scenario Lab",
        "⚙️ Configuration",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Bundled models")
models_exist = {
    "Q-Learning": os.path.exists(os.path.join(MODELS_DIR, "q_learning.pkl")),
    "SARSA":      os.path.exists(os.path.join(MODELS_DIR, "sarsa.pkl")),
    "DQN":        os.path.exists(os.path.join(MODELS_DIR, "dqn.pt")),
}
for name, exists in models_exist.items():
    badge = "badge-green" if exists else "badge-red"
    txt = "Ready" if exists else "Missing"
    st.sidebar.markdown(
        f'<span class="badge {badge}">{name}: {txt}</span>', unsafe_allow_html=True
    )
st.sidebar.caption("Regenerate: `python train.py`")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

ACTION_NAMES = {
    0: "Admit General",
    1: "Admit ICU",
    2: "Assign Ventilator",
    3: "Hold Patient",
    4: "Refer Away",
}
ACTION_COLOURS = {
    0: "#4CAF50", 1: "#2196F3", 2: "#9C27B0", 3: "#FF9800", 4: "#F44336"
}


def load_agent(agent_name: str, env: HospitalEnv):
    state_dim = env.observation_space.shape[0]
    if agent_name == "Q-Learning":
        a = QLearningAgent()
        a.load(os.path.join(MODELS_DIR, "q_learning.pkl"))
        a.epsilon = 0.0
        return a, "ql"
    elif agent_name == "SARSA":
        a = SARSAAgent()
        a.load(os.path.join(MODELS_DIR, "sarsa.pkl"))
        a.epsilon = 0.0
        return a, "sarsa"
    elif agent_name == "DQN":
        a = DQNAgent(state_dim=state_dim, n_actions=env.action_space.n)
        a.load(os.path.join(MODELS_DIR, "dqn.pt"))
        a.epsilon = 0.0
        return a, "dqn"
    return None, None


def gauge_chart(value: float, title: str, colour: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        title={"text": title, "font": {"size": 13}},
        number={"suffix": "%", "font": {"size": 18}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": colour},
            "bgcolor": "#1e2130",
            "bordercolor": "#2d3250",
            "steps": [
                {"range": [0, 40], "color": "#1a237e"},
                {"range": [40, 70], "color": "#283593"},
                {"range": [70, 100], "color": "#1565c0"},
            ],
        },
    ))
    fig.update_layout(
        height=180,
        margin=dict(t=30, b=10, l=20, r=20),
        paper_bgcolor="#0f1117",
        font_color="#e0e0e0",
    )
    return fig


def render_evaluation_dashboard(raw: dict[str, list]) -> None:
    """Plot evaluation summary from per-episode dict lists (same shape as eval_metrics.json)."""
    agg = {name: MetricsTracker.aggregate(sums) for name, sums in raw.items()}

    st.markdown("### Summary Table")
    rows = []
    for name, a in agg.items():
        rows.append({
            "Agent": name,
            "Avg Reward": f"{a['total_reward']['mean']:.2f} +/- {a['total_reward']['std']:.1f}",
            "Avg Wait (steps)": f"{a['avg_wait_time']['mean']:.2f}",
            "General Util %": f"{a['utilisation_general']['mean']*100:.1f}",
            "ICU Util %": f"{a['utilisation_icu']['mean']*100:.1f}",
            "Vent Util %": f"{a['utilisation_ventilators']['mean']*100:.1f}",
            "Denial Rate %": f"{a['denial_rate']['mean']*100:.1f}",
            "Crit Denial %": f"{a['critical_denial_rate']['mean']*100:.1f}",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    agent_names = list(agg.keys())
    colours = ["#2196F3", "#4CAF50", "#FF5722"][: len(agent_names)]

    chart_tab1, chart_tab2, chart_tab3 = st.tabs(
        ["Reward & Wait", "Resource Utilisation", "Denial Rates"]
    )

    with chart_tab1:
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Avg Episode Reward", "Avg Wait Time"))
        means_r = [agg[a]["total_reward"]["mean"] for a in agent_names]
        stds_r = [agg[a]["total_reward"]["std"] for a in agent_names]
        means_w = [agg[a]["avg_wait_time"]["mean"] for a in agent_names]
        stds_w = [agg[a]["avg_wait_time"]["std"] for a in agent_names]
        fig.add_trace(go.Bar(x=agent_names, y=means_r, error_y=dict(array=stds_r),
                             marker_color=colours, name="Reward"), row=1, col=1)
        fig.add_trace(go.Bar(x=agent_names, y=means_w, error_y=dict(array=stds_w),
                             marker_color=colours, name="Wait", showlegend=False), row=1, col=2)
        fig.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#12151f",
                          font_color="#e0e0e0", height=360, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with chart_tab2:
        fig = make_subplots(rows=1, cols=3,
                            subplot_titles=("General Beds", "ICU Beds", "Ventilators"))
        for i, (key, label) in enumerate([
            ("utilisation_general", "General"),
            ("utilisation_icu", "ICU"),
            ("utilisation_ventilators", "Vent"),
        ], 1):
            vals = [agg[a][key]["mean"] * 100 for a in agent_names]
            stds = [agg[a][key]["std"] * 100 for a in agent_names]
            fig.add_trace(
                go.Bar(x=agent_names, y=vals, error_y=dict(array=stds),
                       marker_color=colours, name=label, showlegend=False),
                row=1, col=i,
            )
        fig.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#12151f",
                          font_color="#e0e0e0", height=360)
        st.plotly_chart(fig, use_container_width=True)

    with chart_tab3:
        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=("Overall Denial Rate", "Critical Care Denial Rate"))
        for i, key in enumerate(["denial_rate", "critical_denial_rate"], 1):
            vals = [agg[a][key]["mean"] * 100 for a in agent_names]
            stds = [agg[a][key]["std"] * 100 for a in agent_names]
            fig.add_trace(
                go.Bar(x=agent_names, y=vals, error_y=dict(array=stds),
                       marker_color=colours, name=key, showlegend=False),
                row=1, col=i,
            )
        fig.update_layout(paper_bgcolor="#0f1117", plot_bgcolor="#12151f",
                          font_color="#e0e0e0", height=360)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Agent Capability Radar")
    reward_arr = np.array([agg[a]["total_reward"]["mean"] for a in agent_names])
    wait_arr = np.array([agg[a]["avg_wait_time"]["mean"] for a in agent_names])
    util_arr = np.array([agg[a]["avg_utilisation"]["mean"] for a in agent_names])
    deny_arr = np.array([agg[a]["denial_rate"]["mean"] for a in agent_names])
    crit_arr = np.array([agg[a]["critical_denial_rate"]["mean"] for a in agent_names])

    def _norm_max(arr):
        r = arr.max() - arr.min()
        return (arr - arr.min()) / r if r > 1e-9 else np.full_like(arr, 0.5)

    categories = ["High Reward", "Low Wait", "High Utilisation",
                  "Low Denial", "Low Crit Denial"]
    fig = go.Figure()
    for i, name in enumerate(agent_names):
        vals = [
            float(_norm_max(reward_arr)[i]),
            float(1 - _norm_max(wait_arr)[i]),
            float(_norm_max(util_arr)[i]),
            float(1 - _norm_max(deny_arr)[i]),
            float(1 - _norm_max(crit_arr)[i]),
        ]
        fig.add_trace(go.Scatterpolar(
            r=vals + vals[:1],
            theta=categories + categories[:1],
            fill="toself",
            name=name,
            opacity=0.7,
        ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1]),
            bgcolor="#12151f",
        ),
        paper_bgcolor="#0f1117",
        font_color="#e0e0e0",
        height=440,
        showlegend=True,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Reward Distribution")
    fig = go.Figure()
    for i, (name, sums) in enumerate(raw.items()):
        rewards = [s["total_reward"] for s in sums]
        fig.add_trace(go.Box(
            y=rewards, name=name,
            marker_color=colours[i],
            boxmean="sd",
        ))
    fig.update_layout(
        paper_bgcolor="#0f1117", plot_bgcolor="#12151f",
        font_color="#e0e0e0", height=350,
        yaxis_title="Episode Reward",
    )
    st.plotly_chart(fig, use_container_width=True)


def heuristic_triage_action(env: HospitalEnv) -> int:
    """
    Rule-based baseline:
    prioritize highest-acuity queue with available resource.
    """
    if env.ventilator_queue and env.ventilators_avail > 0:
        return 2
    if env.icu_queue and env.icu_beds_avail > 0:
        return 1
    if env.general_queue and env.general_beds_avail > 0:
        return 0
    if env.general_queue or env.icu_queue or env.ventilator_queue:
        return 4
    return 3


def run_policy_episode(env: HospitalEnv, policy: str, agent=None) -> dict:
    """Run one full episode and return summary metrics."""
    obs, _ = env.reset()
    total_reward = 0.0
    done = False

    while not done:
        valid_actions = env.get_valid_actions()
        if policy == "Heuristic Triage":
            action = heuristic_triage_action(env)
        elif policy == "Random Valid":
            action = int(np.random.choice(valid_actions))
        else:
            action = agent.select_action(obs, greedy=True, valid_actions=valid_actions)

        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward

    bd = env.get_denial_breakdown()
    util = env.get_resource_utilisation()
    return {
        "total_reward": float(total_reward),
        "avg_wait_time": float(env.get_avg_wait_time()),
        "denial_rate": float(env.get_denial_rate()),
        "overflow_share_of_arrivals": float(bd["overflow_share_of_arrivals"]),
        "referrals": int(bd["referrals"]),
        "avg_utilisation": float(np.mean([util["general"], util["icu"], util["ventilators"]])),
    }


def build_scenario_config(preset: str) -> dict:
    cfg = dict(HOSPITAL_CONFIG)
    if preset == "Baseline":
        return cfg
    if preset == "Mass Casualty Surge":
        cfg["patient_arrival_rate"] = float(HOSPITAL_CONFIG["patient_arrival_rate"]) * 2.2
        cfg["max_queue_size"] = int(HOSPITAL_CONFIG["max_queue_size"] * 1.2)
        return cfg
    if preset == "Resource Failure":
        cfg["total_icu_beds"] = max(5, int(HOSPITAL_CONFIG["total_icu_beds"] * 0.6))
        cfg["total_ventilators"] = max(3, int(HOSPITAL_CONFIG["total_ventilators"] * 0.5))
        cfg["max_allocations_per_step"] = max(2, int(HOSPITAL_CONFIG["max_allocations_per_step"] * 0.8))
        return cfg
    if preset == "Compound Crisis":
        cfg["patient_arrival_rate"] = float(HOSPITAL_CONFIG["patient_arrival_rate"]) * 2.0
        cfg["total_icu_beds"] = max(4, int(HOSPITAL_CONFIG["total_icu_beds"] * 0.5))
        cfg["total_ventilators"] = max(2, int(HOSPITAL_CONFIG["total_ventilators"] * 0.4))
        cfg["max_allocations_per_step"] = max(2, int(HOSPITAL_CONFIG["max_allocations_per_step"] * 0.7))
        cfg["delay_penalty_scale"] = float(HOSPITAL_CONFIG["delay_penalty_scale"]) * 1.4
        return cfg
    return cfg


# ===========================================================================
# PAGE 1 — OVERVIEW
# ===========================================================================

if page == "🏠 Overview":
    st.markdown(
        """
        <div class="header-strip">
            <h1>🏥 RL-Based Hospital Resource Allocation System</h1>
            <p>Optimising bed, ICU, and ventilator allocation using Reinforcement Learning</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total General Beds", HOSPITAL_CONFIG["total_general_beds"])
    col2.metric("Total ICU Beds", HOSPITAL_CONFIG["total_icu_beds"])
    col3.metric("Total Ventilators", HOSPITAL_CONFIG["total_ventilators"])
    col4.metric("Avg Arrivals / Step", HOSPITAL_CONFIG["patient_arrival_rate"])

    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["📋 Problem Description", "🏗 Architecture", "📐 MDP Formulation"])

    with tab1:
        st.markdown("""
        ### Problem Statement
        Hospital resource allocation is a critical real-time decision problem. Beds, ICU units,
        and ventilators are finite resources. Under-utilisation wastes capacity; over-allocation
        causes harm by denying care to critical patients.

        **This system models the allocation problem as a Markov Decision Process (MDP)** and trains
        three RL agents to learn optimal allocation policies through trial-and-error interaction
        with a stochastic simulation environment.

        ### Patient Types
        | Severity | Code | Reward (admit) | Penalty (deny) |
        |---|---|---|---|
        | Emergency | 3 | +10 | -15 |
        | Urgent    | 2 | +5  | -10 |
        | Normal    | 1 | +2  | -5  |

        ### Actions Available
        | ID | Action | Description |
        |---|---|---|
        | 0 | Admit General | Assign the next general-queue patient to a general bed |
        | 1 | Admit ICU     | Assign the next ICU-queue patient to an ICU bed        |
        | 2 | Assign Vent   | Assign ventilator to next critically queued patient    |
        | 3 | Hold          | Keep highest-severity patient in waiting area         |
        | 4 | Refer         | Redirect highest-severity patient to another facility |
        """)

    with tab2:
        st.markdown("""
        ### System Architecture
        ```
        ┌─────────────────────────────────────────────────────────────┐
        │                    HospitalEnv (Gym)                        │
        │  ┌─────────────┐  ┌─────────────┐  ┌──────────────────┐   │
        │  │ Patient Gen  │  │ Resource Mgr│  │  Reward Engine   │   │
        │  │ (Poisson)    │  │ Beds/ICU/Vent│  │ Severity-based  │   │
        │  └──────┬───────┘  └──────┬──────┘  └────────┬─────────┘   │
        │         └─────────────────┼──────────────────┘             │
        │                      State / Reward                         │
        └──────────────────────────┬──────────────────────────────────┘
                                   │
              ┌────────────────────┼─────────────────────┐
              ▼                    ▼                      ▼
        ┌──────────┐        ┌──────────┐          ┌──────────────┐
        │Q-Learning│        │  SARSA   │          │  DQN (PyTorch│
        │(Tabular) │        │(On-policy│          │  + Replay)   │
        └──────────┘        └──────────┘          └──────────────┘
              │                    │                      │
              └────────────────────┼─────────────────────┘
                                   ▼
                          MetricsTracker + Plots
        ```
        """)

    with tab3:
        st.markdown("""
        ### MDP Formulation

        **State Space** — 10-dimensional continuous vector:
        ```
        s = [general_beds_free, icu_beds_free, ventilators_free,
             general_queue_len, icu_queue_len, vent_queue_len,
             avg_sev_general_q, avg_sev_icu_q, avg_sev_vent_q,
             normalised_timestep]
        ```

        **Action Space** — Discrete(5): {0, 1, 2, 3, 4}

        **Reward Function:**
        ```
        R(s, a) = admit_reward(severity)   if resource available and patient admitted
                + delay_penalty × n_waiting  (continuous penalty)
                + denial_penalty(severity)   if patient referred away
        ```

        **Transition Dynamics:** Stochastic — Poisson arrivals, binomial discharges

        **Discount Factor** γ = 0.99 (long-horizon planning)
        """)


# ===========================================================================
# PAGE 2 — LIVE SIMULATION
# ===========================================================================

elif page == "🎮 Live Simulation":
    st.markdown(
        """
        <div class="header-strip">
            <h1>🎮 Live Episode Simulation</h1>
            <p>Watch a trained agent allocate hospital resources in real time</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    available_agents = [k for k, v in models_exist.items() if v]
    if not available_agents:
        st.error("No model files in `models/`. Run `python train.py` once, or restore bundled checkpoints.")
        st.stop()

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        chosen_agent = st.selectbox("Select Agent", available_agents)
    with col_cfg2:
        sim_speed = st.slider("Simulation Speed (steps/s)", 1, 20, 5)
    with col_cfg3:
        run_full = st.checkbox("Run full episode automatically", value=False)

    env = HospitalEnv(HOSPITAL_CONFIG)

    if "sim_state" not in st.session_state or st.button("🔄 Reset Episode"):
        agent, agent_type = load_agent(chosen_agent, env)
        obs, _ = env.reset()
        st.session_state["sim_state"] = {
            "env": env,
            "agent": agent,
            "agent_type": agent_type,
            "obs": obs,
            "done": False,
            "step": 0,
            "history": [],
            "total_reward": 0.0,
        }

    ss = st.session_state["sim_state"]
    env = ss["env"]
    agent = ss["agent"]
    agent_type = ss["agent_type"]

    # Metrics row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Step", f"{ss['step']} / {HOSPITAL_CONFIG['episode_length']}")
    c2.metric("Total Reward", f"{ss['total_reward']:.1f}")
    c3.metric("General Beds Free", f"{env.general_beds_avail}/{env.total_general_beds}")
    c4.metric("ICU Beds Free", f"{env.icu_beds_avail}/{env.total_icu_beds}")
    c5.metric("Ventilators Free", f"{env.ventilators_avail}/{env.total_ventilators}")

    # Gauge charts
    gcol1, gcol2, gcol3 = st.columns(3)
    util = env.get_resource_utilisation()
    with gcol1:
        st.plotly_chart(gauge_chart(util["general"], "General Bed Utilisation", "#2196F3"),
                        use_container_width=True, key="g1")
    with gcol2:
        st.plotly_chart(gauge_chart(util["icu"], "ICU Utilisation", "#9C27B0"),
                        use_container_width=True, key="g2")
    with gcol3:
        st.plotly_chart(gauge_chart(util["ventilators"], "Ventilator Utilisation", "#FF5722"),
                        use_container_width=True, key="g3")

    # Queue status
    q_col1, q_col2, q_col3 = st.columns(3)
    q_col1.metric("General Queue", len(env.general_queue))
    q_col2.metric("ICU Queue", len(env.icu_queue))
    q_col3.metric("Ventilator Queue", len(env.ventilator_queue))

    # Step controls
    btn_col1, btn_col2 = st.columns([1, 4])
    step_pressed = btn_col1.button("▶ Next Step", disabled=ss["done"])

    if step_pressed or (run_full and not ss["done"]):
        n_steps = HOSPITAL_CONFIG["episode_length"] if run_full else 1
        for _ in range(n_steps):
            if ss["done"]:
                break
            obs = ss["obs"]
            action = agent.select_action(
                obs, greedy=True, valid_actions=env.get_valid_actions()
            )
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ss["total_reward"] += reward
            ss["step"] += 1
            ss["history"].append({
                "step": ss["step"],
                "action": ACTION_NAMES[action],
                "reward": reward,
                "gen_free": env.general_beds_avail,
                "icu_free": env.icu_beds_avail,
                "vent_free": env.ventilators_avail,
                "gen_q": len(env.general_queue),
                "icu_q": len(env.icu_queue),
                "vent_q": len(env.ventilator_queue),
            })
            ss["obs"] = next_obs
            ss["done"] = done

        st.rerun()

    # History chart
    if ss["history"]:
        df = pd.DataFrame(ss["history"])

        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=("Reward per Step", "Resource Availability Over Time"),
            vertical_spacing=0.15,
        )
        fig.add_trace(
            go.Scatter(x=df["step"], y=df["reward"].cumsum(),
                       mode="lines", name="Cumulative Reward",
                       line=dict(color="#4CAF50", width=2)),
            row=1, col=1,
        )
        for col_name, colour, label in [
            ("gen_free", "#2196F3", "General Beds"),
            ("icu_free", "#9C27B0", "ICU Beds"),
            ("vent_free", "#FF5722", "Ventilators"),
        ]:
            fig.add_trace(
                go.Scatter(x=df["step"], y=df[col_name], mode="lines",
                           name=label, line=dict(color=colour, width=1.5)),
                row=2, col=1,
            )
        fig.update_layout(
            height=420,
            paper_bgcolor="#0f1117",
            plot_bgcolor="#12151f",
            font_color="#e0e0e0",
            legend=dict(bgcolor="#1e2130"),
            margin=dict(t=50, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Action history table (last 10 steps)
        st.markdown("#### Last 10 Actions")
        recent = df.tail(10)[["step", "action", "reward"]].copy()
        recent["reward"] = recent["reward"].round(2)
        st.dataframe(recent, use_container_width=True, hide_index=True)

    if ss["done"]:
        st.success(
            f"Episode complete! Total Reward: **{ss['total_reward']:.2f}** | "
            f"Avg Wait: **{env.get_avg_wait_time():.2f}** steps | "
            f"Denial Rate: **{env.get_denial_rate()*100:.1f}%**"
        )


# ===========================================================================
# PAGE 3 — TRAINING RESULTS (static artifacts)
# ===========================================================================

elif page == "📈 Training Results":
    st.markdown(
        """
        <div class="header-strip">
            <h1>📈 Training Results</h1>
            <p>Learning curves and per-episode logs from the last training run</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.success(
        "This project is **complete out of the box**: trained weights live in `models/`, "
        "and plots/metrics in `results/`. The UI only **displays** them."
    )
    with st.expander("How to regenerate training outputs (optional)"):
        st.markdown(
            "From the project root, run:\n\n"
            "```bash\npython train.py\n```\n\n"
            "This overwrites `models/*.pkl`, `models/dqn.pt`, "
            "`results/training_metrics.json`, and `results/learning_curves.png`."
        )

    lc_path = os.path.join(RESULTS_DIR, "learning_curves.png")
    if os.path.isfile(lc_path):
        st.subheader("Learning curves (matplotlib export)")
        st.image(lc_path, use_column_width=True)
    else:
        st.warning("Missing `results/learning_curves.png`. Run `python train.py`.")

    metrics_path = os.path.join(RESULTS_DIR, "training_metrics.json")
    if os.path.isfile(metrics_path):
        st.subheader("Reward vs episode (interactive)")
        with open(metrics_path, encoding="utf-8") as f:
            data = json.load(f)
        colours_map = {"Q-Learning": "#2196F3", "SARSA": "#4CAF50", "DQN": "#FF5722",
                       "q_learning": "#2196F3", "sarsa": "#4CAF50", "dqn": "#FF5722"}
        label_map = {"q_learning": "Q-Learning", "sarsa": "SARSA", "dqn": "DQN"}
        fig = go.Figure()
        for name, sums in data.items():
            display = label_map.get(name, name)
            rewards = [s["total_reward"] for s in sums]
            window = max(1, len(rewards) // 20)
            smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
            fig.add_trace(go.Scatter(
                y=smoothed, mode="lines", name=display,
                line=dict(color=colours_map.get(name, "#fff"), width=2),
            ))
        fig.update_layout(
            title="Training reward (smoothed)",
            xaxis_title="Episode",
            yaxis_title="Total reward",
            paper_bgcolor="#0f1117",
            plot_bgcolor="#12151f",
            font_color="#e0e0e0",
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(
            "`results/training_metrics.json` is created when you run **`python train.py`** "
            "(500 episodes). Until then, only the PNG learning curve may be available."
        )


# ===========================================================================
# PAGE 4 — EVALUATE & COMPARE (static eval_metrics.json)
# ===========================================================================

elif page == "📊 Evaluate & Compare":
    st.markdown(
        """
        <div class="header-strip">
            <h1>📊 Evaluate & Compare Agents</h1>
            <p>Greedy policy evaluation (bundled metrics from <code>results/eval_metrics.json</code>)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    available_for_eval = [k for k, v in models_exist.items() if v]
    if not available_for_eval:
        st.error("Missing model files under `models/`. Run `python train.py`.")
        st.stop()

    eval_path = os.path.join(RESULTS_DIR, "eval_metrics.json")
    raw: dict | None = None
    if os.path.isfile(eval_path):
        with open(eval_path, encoding="utf-8") as f:
            raw = json.load(f)

    if raw is None:
        st.error(
            "Missing `results/eval_metrics.json`. Generate it once with:\n\n"
            "`python evaluate.py`"
        )
        st.stop()

    st.caption("Loaded from `results/eval_metrics.json` (100 greedy episodes per agent).")

    cmp_png = os.path.join(RESULTS_DIR, "eval_comparison.png")
    radar_png = os.path.join(RESULTS_DIR, "eval_radar.png")
    c1, c2 = st.columns(2)
    if os.path.isfile(cmp_png):
        with c1:
            st.image(cmp_png, use_column_width=True, caption="Bar comparison (saved figure)")
    if os.path.isfile(radar_png):
        with c2:
            st.image(radar_png, use_column_width=True, caption="Radar chart (saved figure)")

    render_evaluation_dashboard(raw)

    with st.expander("Regenerate evaluation file (CLI)"):
        st.code("python evaluate.py", language="bash")
        st.caption("Overwrites `eval_metrics.json` and the PNG charts in `results/`.")


# ===========================================================================
# PAGE 5 — SCENARIO LAB
# ===========================================================================

elif page == "🧪 Scenario Lab":
    st.markdown(
        """
        <div class="header-strip">
            <h1>🧪 Scenario & Stress-Test Lab</h1>
            <p>Benchmark RL policies under crisis conditions, not just baseline averages</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        "This page is for **hard-case demos**. It can generate negative outcomes in overload/failure scenarios.",
        icon="⚠️",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        scenario = st.selectbox(
            "Scenario preset",
            ["Baseline", "Mass Casualty Surge", "Resource Failure", "Compound Crisis"],
            index=3,
        )
    with c2:
        n_episodes = st.slider("Monte Carlo episodes", 10, 120, 40, step=10)
    with c3:
        include_baselines = st.checkbox("Include non-RL baselines", value=True)

    scenario_cfg = build_scenario_config(scenario)
    st.caption("Scenario config override")
    st.json(scenario_cfg)

    if st.button("Run Stress Test", type="primary"):
        env = HospitalEnv(scenario_cfg)
        available_agents = [name for name, ok in models_exist.items() if ok]
        policy_results: dict[str, list[dict]] = {}

        # Load RL agents once for this scenario.
        loaded_agents = {}
        for name in available_agents:
            a, _ = load_agent(name, env)
            loaded_agents[name] = a

        policies = list(available_agents)
        if include_baselines:
            policies += ["Heuristic Triage", "Random Valid"]

        progress = st.progress(0.0)
        total_runs = len(policies) * n_episodes
        run_idx = 0

        for p in policies:
            runs = []
            for _ in range(n_episodes):
                agent = loaded_agents.get(p)
                ep_summary = run_policy_episode(env, p, agent=agent)
                runs.append(ep_summary)
                run_idx += 1
                progress.progress(run_idx / total_runs)
            policy_results[p] = runs

        env.close()
        st.session_state["scenario_results"] = policy_results
        st.session_state["scenario_name"] = scenario
        st.success("Stress test complete.")

    if "scenario_results" in st.session_state:
        results = st.session_state["scenario_results"]
        scenario_name = st.session_state.get("scenario_name", scenario)

        summary_rows = []
        for policy_name, runs in results.items():
            df = pd.DataFrame(runs)
            summary_rows.append({
                "Policy": policy_name,
                "Avg Reward": round(df["total_reward"].mean(), 2),
                "Avg Wait": round(df["avg_wait_time"].mean(), 2),
                "Denial %": round(df["denial_rate"].mean() * 100, 2),
                "Overflow % of Arrivals": round(df["overflow_share_of_arrivals"].mean() * 100, 2),
                "Avg Util %": round(df["avg_utilisation"].mean() * 100, 2),
            })

        st.markdown(f"### Stress-test summary — {scenario_name}")
        summary_df = pd.DataFrame(summary_rows).sort_values("Avg Reward", ascending=False)
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        # Reward distribution chart
        fig = go.Figure()
        for policy_name, runs in results.items():
            rewards = [r["total_reward"] for r in runs]
            fig.add_trace(go.Box(y=rewards, name=policy_name, boxmean="sd"))
        fig.update_layout(
            title=f"Reward Distribution ({scenario_name})",
            yaxis_title="Episode reward",
            paper_bgcolor="#0f1117",
            plot_bgcolor="#12151f",
            font_color="#e0e0e0",
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Wait/Denial comparison
        policies = list(results.keys())
        waits = [np.mean([r["avg_wait_time"] for r in results[p]]) for p in policies]
        denials = [100 * np.mean([r["denial_rate"] for r in results[p]]) for p in policies]
        overflow = [100 * np.mean([r["overflow_share_of_arrivals"] for r in results[p]]) for p in policies]

        fig2 = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=("Avg Wait Time", "Denial Rate %", "Overflow % of Arrivals"),
        )
        fig2.add_trace(go.Bar(x=policies, y=waits, name="Wait"), row=1, col=1)
        fig2.add_trace(go.Bar(x=policies, y=denials, name="Denial"), row=1, col=2)
        fig2.add_trace(go.Bar(x=policies, y=overflow, name="Overflow"), row=1, col=3)
        fig2.update_layout(
            paper_bgcolor="#0f1117",
            plot_bgcolor="#12151f",
            font_color="#e0e0e0",
            height=380,
            showlegend=False,
        )
        st.plotly_chart(fig2, use_container_width=True)


# ===========================================================================
# PAGE 6 — CONFIGURATION
# ===========================================================================

elif page == "⚙️ Configuration":
    st.markdown(
        """
        <div class="header-strip">
            <h1>⚙️ Configuration</h1>
            <p>View and understand all system hyperparameters</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🏥 Hospital Config")
        st.json(HOSPITAL_CONFIG)

        st.markdown("### 🎯 Reward Structure")
        reward_data = {
            "Admit Emergency": "+16",
            "Admit Urgent": "+8",
            "Admit Normal": "+3",
            "Unnecessary Delay (base)": "-3",
            "Deny Emergency": "-12",
            "Deny Urgent": "-8",
        }
        df_rewards = pd.DataFrame(list(reward_data.items()), columns=["Event", "Reward"])
        st.dataframe(df_rewards, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("### 🧠 Training Config")
        st.json(TRAINING_CONFIG)

        st.markdown("### 📁 File Structure")
        st.code("""
project/
├── config.py
├── hospital_env.py
├── train.py          ← optional: regenerate models + training_metrics.json
├── evaluate.py       ← optional: regenerate eval_metrics.json + PNGs
├── app.py            ← dashboard (reads models/ + results/ only)
├── agents/   q_learning_agent.py, sarsa_agent.py, dqn_agent.py
├── utils/    metrics.py
├── models/   q_learning.pkl, sarsa.pkl, dqn.pt   (bundled)
└── results/  learning_curves.png, training_metrics.json,
              eval_metrics.json, eval_comparison.png, eval_radar.png
        """, language="")

    st.markdown("---")
    st.markdown("### 🔬 Agent Comparison")
    comparison_df = pd.DataFrame([
        {
            "Agent": "Q-Learning",
            "Type": "Off-policy TD",
            "State Repr.": "Discretised table",
            "Update Rule": "Q(s,a) += α[r + γ max Q(s') - Q(s,a)]",
            "Pros": "Simple, interpretable",
            "Cons": "Coarse state resolution",
        },
        {
            "Agent": "SARSA",
            "Type": "On-policy TD",
            "State Repr.": "Discretised table",
            "Update Rule": "Q(s,a) += α[r + γ Q(s',a') - Q(s,a)]",
            "Pros": "Safer exploration",
            "Cons": "Slower convergence",
        },
        {
            "Agent": "DQN",
            "Type": "Off-policy + NN",
            "State Repr.": "Continuous (neural net)",
            "Update Rule": "MSE(Q, r + γ max Q_target(s'))",
            "Pros": "Handles continuous states",
            "Cons": "Higher compute cost",
        },
    ])
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
