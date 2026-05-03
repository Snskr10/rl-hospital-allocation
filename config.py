HOSPITAL_CONFIG = {
    "total_general_beds": 50,
    "total_icu_beds": 15,
    "total_ventilators": 10,
    # Sustainable load: ~lambda * episode_length arrivals vs ~max_alloc * episode_length serves.
    # lambda=5 overflowed the system (queues full -> ~80% "denials"); use ~2–3 instead.
    "patient_arrival_rate": 2.5,
    "max_queue_size": 50,
    "episode_length": 200,
    "max_allocations_per_step": 5,
    # Scales REWARDS["unnecessary_delay"] per waiting patient each step (was 0.1 -> huge negative totals)
    "delay_penalty_scale": 0.03,
}

TRAINING_CONFIG = {
    "episodes": 500,
    "learning_rate": 0.1,
    "gamma": 0.99,
    "epsilon_start": 1.0,
    "epsilon_decay": 0.995,
    "epsilon_min": 0.01,
    "batch_size": 64,
    "replay_buffer_size": 10000,
    "target_update_freq": 100,
}

# Severity levels
SEVERITY = {
    "NORMAL": 1,
    "URGENT": 2,
    "EMERGENCY": 3,
}

# Action indices
ACTIONS = {
    "ADMIT_GENERAL": 0,
    "ADMIT_ICU": 1,
    "ASSIGN_VENTILATOR": 2,
    "HOLD": 3,
    "REFER": 4,
}

# Reward values
REWARDS = {
    "admit_emergency": 16,
    "admit_urgent": 8,
    "admit_normal": 3,
    "unnecessary_delay": -3,
    "deny_emergency": -12,
    "deny_urgent": -8,
}

# Paths
MODELS_DIR = "models"
RESULTS_DIR = "results"
