"""Configs for scenarios and model controls."""

from __future__ import annotations

from dataclasses import dataclass, field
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
    llm_api_key: str | None = None
    llm_temperature: float = 0.2
    llm_timeout: int = 30
    llm_weight: float = 0.35
    output_dir: Path | str = Path("outputs")

    empirical_data_dir: Path | str = Path("inputs/empirical")
    use_empirical_init: bool = False
    use_synthetic_empirical_data: bool = True
    calibrate: bool = False
    calibration_years: list[int] = field(default_factory=lambda: [2010, 2015])
    validation_years: list[int] = field(default_factory=lambda: [2020])
    calibration_method: str = "random_search"
    calibration_trials: int = 50
    calibration_replications: int = 2
    target_tfr: float | None = None
    target_mean_first_marriage_age: float | None = None
    target_mean_first_birth_age: float | None = None
    entry_age: int = 18
    use_bongaarts: bool = False
    use_lee_carter: bool = False
    use_gompertz_makeham: bool = False
    tolerance: float = 0.2

    mechanism_weights_employment: dict[str, float] = field(default_factory=lambda: {
        "youth_unemployment_rate": 0.25,
        "temporary_contract_share": 0.20,
        "employment_entry_delay": 0.20,
        "job_tenure_inverse": 0.15,
        "income_volatility": 0.10,
        "entry_barrier_level": 0.10,
    })
    mechanism_weights_career: dict[str, float] = field(default_factory=lambda: {
        "ai_exposure": 0.20,
        "reskilling_need": 0.25,
        "occupation_transition_rate": 0.15,
        "perceived_job_insecurity": 0.20,
        "career_predictability_inverse": 0.10,
        "skill_obsolescence_risk": 0.10,
    })
    mechanism_weights_time: dict[str, float] = field(default_factory=lambda: {
        "weekly_work_hours": 0.20,
        "overtime_share": 0.15,
        "remote_work_share": 0.10,
        "platform_management_intensity": 0.15,
        "monitoring_intensity": 0.15,
        "after_hours_contact_frequency": 0.15,
        "commute_time": 0.05,
        "available_leisure_time_inverse": 0.05,
    })


def default_scenarios() -> list[ScenarioConfig]:
    return [
        ScenarioConfig("low_ai", "low", 0.85, 0.9, 0.95, 0.85, 0.8, 0.85, 0.8, 0.2, "AI impact remains limited; labor/time structure shifts are modest."),
        ScenarioConfig("medium_ai", "medium", 1.0, 1.05, 1.0, 1.1, 1.05, 1.1, 1.1, 0.35, "AI improves productivity while increasing skill churn and planning uncertainty."),
        ScenarioConfig("high_ai", "high", 1.2, 1.2, 1.15, 1.25, 1.25, 1.25, 1.3, 0.45, "Deep AI embedding strongly reshapes tasks, entry barriers, and time boundaries."),
    ]
