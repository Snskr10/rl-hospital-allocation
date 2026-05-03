# RL-Based Hospital Resource Allocation System

**Academic Project — Reinforcement Learning Techniques Course**

Optimises allocation of general beds, ICU beds, and ventilators in a hospital using three RL agents modelled as a Markov Decision Process (MDP).

**The repository is meant to be complete as delivered:** pre-trained weights (`models/`), training logs, and evaluation outputs (`results/`). The Streamlit app is a **dashboard** that visualises those files — it does not require you to train inside the UI.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the dashboard (recommended)

```bash
streamlit run app.py --server.fileWatcherType none
```

(On Windows, `--server.fileWatcherType none` avoids a known file-watcher crash with some Torch installs.)

### 3. (Optional) Re-train or re-evaluate from the command line

Only if you want to **regenerate** artifacts:

```bash
python train.py      # 500 episodes per agent; updates models/ + results/
python evaluate.py     # 100 eval episodes per agent; updates results/eval_*.json/png
```

---

## Project Structure

```
├── config.py               ← All hyperparameters
├── hospital_env.py         ← OpenAI Gym environment
├── train.py                ← CLI training script
├── evaluate.py             ← CLI evaluation & comparison script
├── app.py                  ← Streamlit web application
├── agents/
│   ├── q_learning_agent.py ← Tabular Q-Learning (off-policy TD)
│   ├── sarsa_agent.py      ← SARSA (on-policy TD)
│   └── dqn_agent.py        ← Deep Q-Network (PyTorch)
├── utils/
│   └── metrics.py          ← MetricsTracker utility class
├── models/                 ← Pre-trained checkpoints (ship with project)
└── results/                ← learning_curves.png, training_metrics.json, eval_*.png/json
```

---

## MDP Formulation

| Component | Description |
|---|---|
| **State** | 10-dim vector: free beds/ICU/vents, queue lengths, avg severities, timestep |
| **Actions** | 5 discrete: admit general, admit ICU, assign vent, hold, refer |
| **Reward** | +10/+5/+2 for admitting Emergency/Urgent/Normal; -15/-10/-5 for denying |
| **Transitions** | Poisson arrivals (λ≈2.5, configurable), binomial discharges |
| **Horizon** | 200 timesteps per episode |

---

## Agents

| Agent | Type | State Rep. | Key Feature |
|---|---|---|---|
| Q-Learning | Off-policy TD | Discretised table | Max future Q-value target |
| SARSA | On-policy TD | Discretised table | Uses actual next action |
| DQN | Off-policy + NN | Continuous | Experience replay + target network |

---

## Streamlit App Pages

| Page | Description |
|---|---|
| Overview | Problem description, MDP formulation, architecture |
| Live Simulation | Step through an episode using bundled `models/` |
| Training Results | `learning_curves.png` + `training_metrics.json` from disk |
| Evaluate & Compare | Loads `eval_metrics.json` + saved bar/radar PNGs |
| Configuration | Hyperparameters and project layout |
