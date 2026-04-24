"""Labor context update functions."""

from __future__ import annotations

from .agent import YouthAgent
from .config import ScenarioConfig
from .enums import Education, RelationshipStatus
from .utils import clamp01


EDU_NUM = {Education.LOW: 0.2, Education.MID: 0.5, Education.HIGH: 0.8}


def update_labor_context(agent: YouthAgent, scenario: ScenarioConfig, ticks_per_year: int) -> None:
    """Update labor variables and three mechanism variables each tick."""
    edu = EDU_NUM[agent.education]
    age = agent.age_years(ticks_per_year)
    agent.task_restructuring_exposure = clamp01(agent.ai_exposure * scenario.task_restructuring_multiplier)
    agent.entry_barrier_level = clamp01(0.5 * agent.ai_exposure * scenario.entry_barrier_multiplier + 0.3 * (1 - edu))
    age_entry_penalty = clamp01((26 - age) / 10) if age < 26 else 0.05
    agent.employment_entry_delay = clamp01(0.4 * agent.task_restructuring_exposure + 0.4 * agent.entry_barrier_level + 0.2 * age_entry_penalty)
    agent.employment_stability = clamp01(0.35 * clamp01(agent.income / 120_000) + 0.35 * (1 - agent.employment_entry_delay) + 0.3 * (1 / scenario.employment_stability_multiplier))
    agent.reskilling_need = clamp01(0.6 * agent.ai_exposure * scenario.reskilling_multiplier + 0.2 * (1 - edu))
    agent.career_predictability = clamp01(1 - (0.45 * agent.reskilling_need + 0.3 * agent.task_restructuring_exposure + 0.25 * (1 - agent.employment_stability)))
    agent.monitoring_intensity = clamp01(agent.ai_exposure * scenario.monitoring_multiplier)
    agent.remote_collaboration_intensity = clamp01(agent.ai_exposure * scenario.remote_collaboration_multiplier)
    agent.work_life_boundary_blurring = clamp01((0.5 * agent.monitoring_intensity + 0.5 * agent.remote_collaboration_intensity) * scenario.work_life_blurring_multiplier)
    relation_bonus = 0.1 if agent.relationship_status != RelationshipStatus.SINGLE else 0.0
    agent.available_relationship_time = clamp01(1 - 0.55 * agent.work_life_boundary_blurring - 0.2 * agent.monitoring_intensity + relation_bonus)

    agent.employment_stability_pressure = clamp01(
        0.35 * agent.employment_entry_delay + 0.3 * (1 - agent.employment_stability) + 0.2 * agent.task_restructuring_exposure + 0.15 * agent.entry_barrier_level
    )
    agent.career_expectation_uncertainty = clamp01(0.45 * agent.reskilling_need + 0.35 * (1 - agent.career_predictability) + 0.2 * agent.ai_exposure)
    agent.relationship_time_compression = clamp01(
        0.35 * agent.work_life_boundary_blurring + 0.25 * agent.monitoring_intensity + 0.2 * agent.remote_collaboration_intensity + 0.2 * (1 - agent.available_relationship_time)
    )
