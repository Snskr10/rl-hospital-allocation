"""
Hospital Resource Allocation Environment (OpenAI Gym-style)

Models the allocation of general beds, ICU beds, and ventilators as an MDP.
"""

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces
import numpy as np
from collections import deque
from config import HOSPITAL_CONFIG, REWARDS, SEVERITY


class Patient:
    """Represents a single patient in the system."""

    def __init__(self, severity: int, arrival_time: int):
        self.severity = severity          # 1=Normal, 2=Urgent, 3=Emergency
        self.arrival_time = arrival_time
        self.wait_time = 0

    def tick(self):
        self.wait_time += 1


class HospitalEnv(gym.Env):
    """
    Hospital Resource Allocation Environment.

    Observation (flat numpy array, length 10):
        [0]  general_beds_available      (0 – total_general_beds)
        [1]  icu_beds_available          (0 – total_icu_beds)
        [2]  ventilators_available       (0 – total_ventilators)
        [3]  general_queue_len           (0 – max_queue_size)
        [4]  icu_queue_len               (0 – max_queue_size)
        [5]  ventilator_queue_len        (0 – max_queue_size)
        [6]  avg_severity_general_q      (0 – 3)
        [7]  avg_severity_icu_q          (0 – 3)
        [8]  avg_severity_vent_q         (0 – 3)
        [9]  timestep (normalised 0–1)

    Actions (Discrete 5):
        0 – Admit next patient in general queue to general ward
        1 – Admit next patient in ICU queue to ICU
        2 – Assign ventilator to next patient in ventilator queue
        3 – Hold the highest-severity waiting patient (no resource allocated)
        4 – Refer the highest-severity waiting patient to another facility
    """

    metadata = {"render.modes": ["human", "ansi"]}

    def __init__(self, config: dict = None):
        super().__init__()

        cfg = config or HOSPITAL_CONFIG
        self.total_general_beds = cfg["total_general_beds"]
        self.total_icu_beds = cfg["total_icu_beds"]
        self.total_ventilators = cfg["total_ventilators"]
        self.arrival_rate = cfg["patient_arrival_rate"]
        self.max_queue_size = cfg["max_queue_size"]
        self.episode_length = cfg["episode_length"]
        self.max_allocations_per_step = cfg.get("max_allocations_per_step", 1)
        self.delay_penalty_scale = cfg.get("delay_penalty_scale", 0.03)

        # Action space: 5 discrete actions
        self.action_space = spaces.Discrete(5)

        # Observation space
        obs_low = np.zeros(10, dtype=np.float32)
        obs_high = np.array([
            self.total_general_beds,
            self.total_icu_beds,
            self.total_ventilators,
            self.max_queue_size,
            self.max_queue_size,
            self.max_queue_size,
            3.0, 3.0, 3.0,  # avg severity per queue
            1.0,             # normalised timestep
        ], dtype=np.float32)
        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)

        # Internal state initialised by reset()
        self.general_beds_avail = 0
        self.icu_beds_avail = 0
        self.ventilators_avail = 0
        self.general_queue: deque[Patient] = deque()
        self.icu_queue: deque[Patient] = deque()
        self.ventilator_queue: deque[Patient] = deque()
        self.timestep = 0

        # Episode-level tracking
        self.total_reward = 0.0
        self.wait_times: list[float] = []
        self.denials: list[int] = []          # severity of denied patients
        self.admitted_counts = {"general": 0, "icu": 0, "vent": 0}
        self.occupied_general = 0
        self.occupied_icu = 0
        self.occupied_ventilators = 0

        # Episode metrics (for reporting — explains high "denial %" when queues overflow)
        self.total_arrival_attempts = 0
        self.overflow_turnaways = 0
        self.referrals_sent = 0

    # ------------------------------------------------------------------
    # Gym interface
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.general_beds_avail = self.total_general_beds
        self.icu_beds_avail = self.total_icu_beds
        self.ventilators_avail = self.total_ventilators
        self.general_queue = deque()
        self.icu_queue = deque()
        self.ventilator_queue = deque()
        self.timestep = 0

        self.total_reward = 0.0
        self.wait_times = []
        self.denials = []
        self.admitted_counts = {"general": 0, "icu": 0, "vent": 0}
        self.occupied_general = 0
        self.occupied_icu = 0
        self.occupied_ventilators = 0

        self.total_arrival_attempts = 0
        self.overflow_turnaways = 0
        self.referrals_sent = 0

        self._generate_arrivals()
        return self._get_obs(), {}

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action: {action}"

        reward = 0.0
        info = {"processed_allocations": 0}

        # Age all waiting patients by one timestep
        for q in (self.general_queue, self.icu_queue, self.ventilator_queue):
            for p in q:
                p.tick()

        # Apply the chosen action multiple times in the same timestep.
        # This lets the policy process more than one patient per step.
        for _ in range(self.max_allocations_per_step):
            step_reward, processed = self._apply_action(action, info)
            reward += step_reward
            if processed:
                info["processed_allocations"] += 1
            else:
                break

        # Small delay penalty for every patient still waiting
        total_waiting = (len(self.general_queue) +
                         len(self.icu_queue) +
                         len(self.ventilator_queue))
        if total_waiting > 0:
            reward += (
                REWARDS["unnecessary_delay"]
                * self.delay_penalty_scale
                * total_waiting
            )

        # Release some beds (patients discharged stochastically)
        self._discharge_patients()

        # New arrivals for next step
        self.timestep += 1
        if self.timestep < self.episode_length:
            self._generate_arrivals()

        self.total_reward += reward
        terminated = self.timestep >= self.episode_length
        truncated = False

        obs = self._get_obs()
        info["timestep"] = self.timestep
        info["total_waiting"] = total_waiting
        return obs, reward, terminated, truncated, info

    def render(self, mode="human"):
        lines = [
            f"=== Timestep {self.timestep}/{self.episode_length} ===",
            f"  General Beds : {self.general_beds_avail}/{self.total_general_beds} free",
            f"  ICU Beds     : {self.icu_beds_avail}/{self.total_icu_beds} free",
            f"  Ventilators  : {self.ventilators_avail}/{self.total_ventilators} free",
            f"  Queues       : general={len(self.general_queue)}, "
            f"icu={len(self.icu_queue)}, vent={len(self.ventilator_queue)}",
            f"  Episode Reward (so far): {self.total_reward:.2f}",
        ]
        output = "\n".join(lines)
        if mode == "human":
            print(output)
        return output

    def close(self):
        pass

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        def avg_sev(q):
            return np.mean([p.severity for p in q]) if q else 0.0

        obs = np.array([
            self.general_beds_avail,
            self.icu_beds_avail,
            self.ventilators_avail,
            len(self.general_queue),
            len(self.icu_queue),
            len(self.ventilator_queue),
            avg_sev(self.general_queue),
            avg_sev(self.icu_queue),
            avg_sev(self.ventilator_queue),
            self.timestep / self.episode_length,
        ], dtype=np.float32)
        return obs

    def _generate_arrivals(self):
        """Poisson arrivals assigned to queues by severity."""
        n_arrivals = np.random.poisson(self.arrival_rate)
        for _ in range(n_arrivals):
            self.total_arrival_attempts += 1
            severity = np.random.choice(
                [SEVERITY["NORMAL"], SEVERITY["URGENT"], SEVERITY["EMERGENCY"]],
                p=[0.5, 0.35, 0.15],
            )
            patient = Patient(severity=severity, arrival_time=self.timestep)
            # Route patient to appropriate queue based on severity
            if severity == SEVERITY["EMERGENCY"]:
                if len(self.ventilator_queue) < self.max_queue_size:
                    self.ventilator_queue.append(patient)
                elif len(self.icu_queue) < self.max_queue_size:
                    self.icu_queue.append(patient)
                else:
                    self.denials.append(severity)
                    self.overflow_turnaways += 1
            elif severity == SEVERITY["URGENT"]:
                if len(self.icu_queue) < self.max_queue_size:
                    self.icu_queue.append(patient)
                else:
                    self.denials.append(severity)
                    self.overflow_turnaways += 1
            else:
                if len(self.general_queue) < self.max_queue_size:
                    self.general_queue.append(patient)
                else:
                    self.denials.append(severity)
                    self.overflow_turnaways += 1

    def _apply_action(self, action: int, info: dict) -> tuple[float, bool]:
        reward = 0.0

        if action == 0:  # Admit general
            if self.general_queue and self.general_beds_avail > 0:
                patient = self.general_queue.popleft()
                self.general_beds_avail -= 1
                self.occupied_general += 1
                self.admitted_counts["general"] += 1
                self.wait_times.append(patient.wait_time)
                reward += self._admission_reward(patient.severity)
                info["admitted"] = ("general", patient.severity)
                return reward, True
            else:
                reward += REWARDS["unnecessary_delay"]
                return reward, False

        elif action == 1:  # Admit ICU
            if self.icu_queue and self.icu_beds_avail > 0:
                patient = self.icu_queue.popleft()
                self.icu_beds_avail -= 1
                self.occupied_icu += 1
                self.admitted_counts["icu"] += 1
                self.wait_times.append(patient.wait_time)
                reward += self._admission_reward(patient.severity)
                info["admitted"] = ("icu", patient.severity)
                return reward, True
            else:
                reward += REWARDS["unnecessary_delay"]
                return reward, False

        elif action == 2:  # Assign ventilator
            if self.ventilator_queue and self.ventilators_avail > 0:
                patient = self.ventilator_queue.popleft()
                self.ventilators_avail -= 1
                self.occupied_ventilators += 1
                self.admitted_counts["vent"] += 1
                self.wait_times.append(patient.wait_time)
                reward += self._admission_reward(patient.severity)
                info["admitted"] = ("vent", patient.severity)
                return reward, True
            else:
                reward += REWARDS["unnecessary_delay"]
                return reward, False

        elif action == 3:  # Hold
            reward += REWARDS["unnecessary_delay"]
            info["action"] = "hold"
            # Hold is a single decision per step.
            return reward, False

        elif action == 4:  # Refer
            patient = self._pop_highest_severity()
            if patient:
                self.wait_times.append(patient.wait_time)
                if patient.severity == SEVERITY["EMERGENCY"]:
                    reward += REWARDS["deny_emergency"]
                elif patient.severity == SEVERITY["URGENT"]:
                    reward += REWARDS["deny_urgent"]
                else:
                    reward += REWARDS["unnecessary_delay"]
                self.denials.append(patient.severity)
                self.referrals_sent += 1
                info["referred"] = patient.severity
                return reward, True
            else:
                reward += REWARDS["unnecessary_delay"]
                return reward, False

        return reward, False

    def _admission_reward(self, severity: int) -> float:
        if severity == SEVERITY["EMERGENCY"]:
            return REWARDS["admit_emergency"]
        elif severity == SEVERITY["URGENT"]:
            return REWARDS["admit_urgent"]
        return REWARDS["admit_normal"]

    def _pop_highest_severity(self):
        """Remove and return the highest-severity patient across all queues."""
        best_patient = None
        best_queue = None
        best_severity = -1
        for q in (self.ventilator_queue, self.icu_queue, self.general_queue):
            if q and q[0].severity > best_severity:
                best_severity = q[0].severity
                best_patient = q[0]
                best_queue = q
        if best_queue is not None:
            best_queue.popleft()
        return best_patient

    def _discharge_patients(self):
        """Stochastically release occupied resources (avg 20% per step)."""
        discharges = np.random.binomial(max(self.occupied_general, 0), 0.2)
        discharges = min(discharges, self.occupied_general)
        self.occupied_general -= discharges
        self.general_beds_avail = min(
            self.general_beds_avail + discharges, self.total_general_beds
        )

        discharges = np.random.binomial(max(self.occupied_icu, 0), 0.15)
        discharges = min(discharges, self.occupied_icu)
        self.occupied_icu -= discharges
        self.icu_beds_avail = min(
            self.icu_beds_avail + discharges, self.total_icu_beds
        )

        discharges = np.random.binomial(max(self.occupied_ventilators, 0), 0.1)
        discharges = min(discharges, self.occupied_ventilators)
        self.occupied_ventilators -= discharges
        self.ventilators_avail = min(
            self.ventilators_avail + discharges, self.total_ventilators
        )

    # ------------------------------------------------------------------
    # Utility accessors used by agents / metrics
    # ------------------------------------------------------------------

    def get_valid_actions(self) -> list[int]:
        """
        Return currently sensible actions for action masking.

        - Admit actions are allowed only when both queue and resource exist.
        - Hold is always allowed.
        - Refer is allowed only when patients are waiting and no admit action is feasible.
        """
        valid = []
        can_admit_general = bool(self.general_queue) and self.general_beds_avail > 0
        can_admit_icu = bool(self.icu_queue) and self.icu_beds_avail > 0
        can_admit_vent = bool(self.ventilator_queue) and self.ventilators_avail > 0

        if can_admit_general:
            valid.append(0)
        if can_admit_icu:
            valid.append(1)
        if can_admit_vent:
            valid.append(2)

        valid.append(3)  # hold

        waiting = bool(self.general_queue or self.icu_queue or self.ventilator_queue)
        if waiting and not (can_admit_general or can_admit_icu or can_admit_vent):
            valid.append(4)

        return valid

    def get_resource_utilisation(self) -> dict:
        return {
            "general": self.occupied_general / self.total_general_beds,
            "icu": self.occupied_icu / self.total_icu_beds,
            "ventilators": self.occupied_ventilators / self.total_ventilators,
        }

    def get_denial_rate(self) -> float:
        total_patients = (
            sum(self.admitted_counts.values()) + len(self.denials)
        )
        if total_patients == 0:
            return 0.0
        return len(self.denials) / total_patients

    def get_denial_breakdown(self) -> dict:
        """Explains headline denial rate: queue overflow vs elective referral."""
        served = sum(self.admitted_counts.values())
        denied = len(self.denials)
        tot = served + denied
        return {
            "served_in_hospital": served,
            "total_denied_or_referred": denied,
            "overflow_turnaways": self.overflow_turnaways,
            "referrals": self.referrals_sent,
            "overflow_share_of_arrivals": (
                self.overflow_turnaways / self.total_arrival_attempts
                if self.total_arrival_attempts
                else 0.0
            ),
            "overall_denial_rate": denied / tot if tot else 0.0,
        }

    def get_avg_wait_time(self) -> float:
        return float(np.mean(self.wait_times)) if self.wait_times else 0.0
