"""
MetricsTracker — per-episode logging for the Hospital RL system.
"""

from __future__ import annotations

import numpy as np
from config import SEVERITY


class MetricsTracker:
    """
    Tracks step-level events and computes episode-level summaries.

    Usage
    -----
    tracker = MetricsTracker()
    tracker.reset()
    # inside each step:
    tracker.log_step(severity, action, wait_time, resource_used)
    summary = tracker.get_episode_summary()
    """

    def __init__(self, total_general_beds: int, total_icu_beds: int, total_ventilators: int):
        self.total_general_beds = total_general_beds
        self.total_icu_beds = total_icu_beds
        self.total_ventilators = total_ventilators
        self._steps: list[dict] = []
        self._admitted = 0
        self._denied = 0
        self._critical_denied = 0  # Emergency + Urgent denials
        self._occupied_general_samples: list[int] = []
        self._occupied_icu_samples: list[int] = []
        self._occupied_vent_samples: list[int] = []

    def reset(self):
        self._steps = []
        self._admitted = 0
        self._denied = 0
        self._critical_denied = 0
        self._occupied_general_samples = []
        self._occupied_icu_samples = []
        self._occupied_vent_samples = []

    def log_step(
        self,
        patient_severity: int,
        action: int,
        wait_time: float,
        resource_used: str | None,
    ):
        """
        Parameters
        ----------
        patient_severity : SEVERITY constant (1/2/3) or 0 if no patient processed
        action           : integer action taken
        wait_time        : timesteps the patient waited (0 if no patient)
        resource_used    : 'general' | 'icu' | 'vent' | 'hold' | 'refer' | None
        """
        admitted = resource_used in ("general", "icu", "vent")
        denied = resource_used == "refer"

        if admitted:
            self._admitted += 1
        if denied:
            self._denied += 1
            if patient_severity in (SEVERITY["URGENT"], SEVERITY["EMERGENCY"]):
                self._critical_denied += 1

        self._steps.append({
            "severity": patient_severity,
            "action": action,
            "wait_time": wait_time,
            "resource_used": resource_used,
            "admitted": admitted,
            "denied": denied,
        })

    def log_resource_snapshot(
        self,
        occupied_general: int,
        occupied_icu: int,
        occupied_vent: int,
    ):
        """Call once per timestep to track utilisation over time."""
        self._occupied_general_samples.append(occupied_general)
        self._occupied_icu_samples.append(occupied_icu)
        self._occupied_vent_samples.append(occupied_vent)

    def get_episode_summary(self) -> dict:
        wait_times = [s["wait_time"] for s in self._steps if s["wait_time"] > 0]
        total_patients = self._admitted + self._denied

        util_general = (
            np.mean(self._occupied_general_samples) / self.total_general_beds
            if self._occupied_general_samples else 0.0
        )
        util_icu = (
            np.mean(self._occupied_icu_samples) / self.total_icu_beds
            if self._occupied_icu_samples else 0.0
        )
        util_vent = (
            np.mean(self._occupied_vent_samples) / self.total_ventilators
            if self._occupied_vent_samples else 0.0
        )

        return {
            "avg_wait_time": float(np.mean(wait_times)) if wait_times else 0.0,
            "max_wait_time": float(np.max(wait_times)) if wait_times else 0.0,
            "total_admitted": self._admitted,
            "total_denied": self._denied,
            "denial_rate": self._denied / total_patients if total_patients > 0 else 0.0,
            "critical_denial_rate": (
                self._critical_denied / total_patients if total_patients > 0 else 0.0
            ),
            "utilisation_general": float(util_general),
            "utilisation_icu": float(util_icu),
            "utilisation_ventilators": float(util_vent),
            "avg_utilisation": float(np.mean([util_general, util_icu, util_vent])),
        }

    # ------------------------------------------------------------------
    # Aggregate across multiple episodes
    # ------------------------------------------------------------------

    @staticmethod
    def aggregate(summaries: list[dict]) -> dict:
        """Return mean ± std for each metric across a list of episode summaries."""
        if not summaries:
            return {}
        keys = summaries[0].keys()
        result = {}
        for k in keys:
            vals = [s[k] for s in summaries]
            result[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        return result
