"""Labor context update functions."""

from __future__ import annotations

from .agent import YouthAgent
from .config import ModelConfig, ScenarioConfig
from .enums import Education, RelationshipStatus
from .utils import clamp01

EDU_NUM = {Education.LOW: 0.2, Education.MID: 0.5, Education.HIGH: 0.8}


def _weighted(items: dict[str, float], weights: dict[str, float]) -> float:
    den = sum(weights.values()) or 1.0
    return sum(items.get(k, 0.0) * w for k, w in weights.items()) / den


def update_labor_context(agent: YouthAgent, scenario: ScenarioConfig, ticks_per_year: int, model_config: ModelConfig | None = None) -> None:
    """Update labor variables and three mechanism variables each tick."""
    cfg = model_config or ModelConfig()
    edu = EDU_NUM[agent.education]
    age = agent.age_years(ticks_per_year)
    agent.task_restructuring_exposure = clamp01(max(agent.task_restructuring_exposure, agent.ai_exposure * scenario.task_restructuring_multiplier))
    agent.entry_barrier_level = clamp01(max(agent.entry_barrier_level, 0.5 * agent.ai_exposure * scenario.entry_barrier_multiplier + 0.3 * (1 - edu)))
    age_entry_penalty = clamp01((26 - age) / 10) if age < 26 else 0.05
    agent.employment_entry_delay = clamp01(0.4 * agent.task_restructuring_exposure + 0.4 * agent.entry_barrier_level + 0.2 * age_entry_penalty)
    agent.employment_stability = clamp01(0.35 * clamp01(agent.income / 120_000) + 0.35 * (1 - agent.employment_entry_delay) + 0.3 * (1 / scenario.employment_stability_multiplier))
    agent.reskilling_need = clamp01(max(agent.reskilling_need, 0.6 * agent.ai_exposure * scenario.reskilling_multiplier + 0.2 * (1 - edu)))
    agent.career_predictability = clamp01(1 - (0.45 * agent.reskilling_need + 0.3 * agent.task_restructuring_exposure + 0.25 * (1 - agent.employment_stability)))
    agent.monitoring_intensity = clamp01(max(agent.monitoring_intensity, agent.ai_exposure * scenario.monitoring_multiplier))
    agent.remote_collaboration_intensity = clamp01(max(agent.remote_collaboration_intensity, agent.ai_exposure * scenario.remote_collaboration_multiplier))
    agent.work_life_boundary_blurring = clamp01((0.5 * agent.monitoring_intensity + 0.5 * agent.remote_collaboration_intensity) * scenario.work_life_blurring_multiplier)
    relation_bonus = 0.1 if agent.relationship_status != RelationshipStatus.SINGLE else 0.0
    agent.available_relationship_time = clamp01(1 - 0.55 * agent.work_life_boundary_blurring - 0.2 * agent.monitoring_intensity + relation_bonus)

    emp_inputs = {
        "youth_unemployment_rate": clamp01(1 - agent.employment_stability),
        "temporary_contract_share": clamp01(0.6 * (1 - agent.employment_stability)),
        "employment_entry_delay": agent.employment_entry_delay,
        "job_tenure_inverse": clamp01(1 - agent.employment_stability),
        "income_volatility": clamp01(1 - agent.income_percentile),
        "entry_barrier_level": agent.entry_barrier_level,
    }
    career_inputs = {
        "ai_exposure": agent.ai_exposure,
        "reskilling_need": agent.reskilling_need,
        "occupation_transition_rate": clamp01(agent.task_restructuring_exposure),
        "perceived_job_insecurity": clamp01(1 - agent.employment_stability),
        "career_predictability_inverse": clamp01(1 - agent.career_predictability),
        "skill_obsolescence_risk": clamp01(agent.reskilling_need * agent.ai_exposure),
    }
    time_inputs = {
        "weekly_work_hours": clamp01((35 + 15 * agent.work_life_boundary_blurring - 30) / 25),
        "overtime_share": clamp01(agent.work_life_boundary_blurring),
        "remote_work_share": clamp01(agent.remote_collaboration_intensity),
        "platform_management_intensity": clamp01(agent.monitoring_intensity),
        "monitoring_intensity": agent.monitoring_intensity,
        "after_hours_contact_frequency": clamp01(agent.work_life_boundary_blurring),
        "commute_time": clamp01(0.4),
        "available_leisure_time_inverse": clamp01(1 - agent.available_relationship_time),
    }

    agent.employment_stability_pressure = clamp01(_weighted(emp_inputs, cfg.mechanism_weights_employment))
    agent.career_expectation_uncertainty = clamp01(_weighted(career_inputs, cfg.mechanism_weights_career))
    agent.relationship_time_compression = clamp01(_weighted(time_inputs, cfg.mechanism_weights_time))
