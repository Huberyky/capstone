"""Configs for scenarios and model controls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass
class ScenarioConfig:
    name: str
    ai_level: Literal["low", "medium", "high"]
    task_restructuring_multiplier: float
    entry_barrier_multiplier: float
    employment_stability_multiplier: float
    reskilling_multiplier: float
    monitoring_multiplier: float
    remote_collaboration_multiplier: float
    work_life_blurring_multiplier: float
    positive_productivity_effect: float
    description: str


@dataclass
class ModelConfig:
    population_size: int = 500
    years: int = 30
    ticks_per_year: int = 4
    seed: int = 42
    replications: int = 3
    delta_school_meeting: float = 0.6
    beta_commitment: float = 0.7
    sigma_age_pressure_male: float = 32.0
    sigma_age_pressure_female: float = 30.0
    use_llm: bool = False
    llm_sample_rate: float = 0.05
    llm_refresh_interval: int = 4
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.2
    llm_timeout: int = 30
    llm_weight: float = 0.35
    output_dir: Path | str = Path("outputs")


def default_scenarios() -> list[ScenarioConfig]:
    return [
        ScenarioConfig("low_ai", "low", 0.85, 0.9, 0.95, 0.85, 0.8, 0.85, 0.8, 0.2, "AI impact remains limited; labor/time structure shifts are modest."),
        ScenarioConfig("medium_ai", "medium", 1.0, 1.05, 1.0, 1.1, 1.05, 1.1, 1.1, 0.35, "AI improves productivity while increasing skill churn and planning uncertainty."),
        ScenarioConfig("high_ai", "high", 1.2, 1.2, 1.15, 1.25, 1.25, 1.25, 1.3, 0.45, "Deep AI embedding strongly reshapes tasks, entry barriers, and time boundaries."),
    ]
