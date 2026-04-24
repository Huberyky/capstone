"""Matching market mechanics."""

from __future__ import annotations

import random

from .agent import YouthAgent
from .bdi import BDIEngine
from .enums import Education, RelationshipStatus, Sex
from .utils import clamp01

EDU_NUM = {Education.LOW: 0, Education.MID: 1, Education.HIGH: 2}


def mate_value(agent_i: YouthAgent, agent_j: YouthAgent) -> float:
    """Compute mechanism-adjusted mate value."""
    edu_match = 1 - abs(EDU_NUM[agent_i.education] - EDU_NUM[agent_j.education]) / 2
    income_val = clamp01(agent_j.income / 150_000)
    age_diff = abs(agent_i.age_ticks - agent_j.age_ticks) / 4
    age_match = clamp01(1 - age_diff / 15)
    time_compat = 1 - abs(agent_i.available_relationship_time - agent_j.available_relationship_time)

    base_income_weight = 0.4
    base_education_weight = 0.35
    base_time_weight = 0.25

    effective_income_weight = base_income_weight * (1 + 0.8 * agent_i.employment_stability_pressure)
    effective_education_weight = base_education_weight * (1 + 0.7 * agent_i.career_expectation_uncertainty)
    effective_time_weight = base_time_weight * (1 + 0.9 * agent_i.relationship_time_compression)
    norm = effective_income_weight + effective_education_weight + effective_time_weight
    score = (
        effective_income_weight * income_val + effective_education_weight * edu_match + effective_time_weight * (time_compat * age_match)
    ) / norm
    return clamp01(score)


def seek_probability(agent: YouthAgent, bdi: BDIEngine) -> float:
    """Probability of entering market search."""
    base = 0.5 if agent.relationship_status == RelationshipStatus.SINGLE else 0.2
    duration_penalty = clamp01(agent.relationship_duration / 30)
    p = base * (1 - 0.5 * duration_penalty)
    p *= 1 - 0.5 * agent.relationship_time_compression
    if agent.current_intention in {"stabilize_career_entry", "reduce_career_uncertainty"}:
        p *= 0.65
    p *= bdi.intention_factor(agent, "search")
    return clamp01(p)


def encounter(agent: YouthAgent, candidates: list[YouthAgent], delta_school_meeting: float, rng: random.Random) -> YouthAgent | None:
    """Encounter candidate with school-structured preference."""
    if not candidates:
        return None
    same_school = [c for c in candidates if c.school_status == agent.school_status]
    pool = same_school if (rng.random() < delta_school_meeting and same_school) else candidates
    return rng.choice(pool) if pool else None


def date_probability(agent_i: YouthAgent, agent_j: YouthAgent, bdi: BDIEngine) -> float:
    """Dating formation probability."""
    mv = mate_value(agent_i, agent_j)
    base = 0.15 + 0.5 * mv
    mechanism_penalty = (agent_i.employment_stability_pressure + agent_i.career_expectation_uncertainty + agent_i.relationship_time_compression) / 3
    p = base * (1 - 0.55 * mechanism_penalty) * (0.8 + 0.4 * agent_i.marriage_value_score)
    p *= bdi.intention_factor(agent_i, "date")
    return clamp01(p)


def marry_probability(agent_i: YouthAgent, agent_j: YouthAgent, bdi: BDIEngine) -> float:
    """Relationship-to-marriage conversion probability."""
    duration_boost = clamp01(agent_i.relationship_duration / 12)
    mv = mate_value(agent_i, agent_j)
    base = 0.08 + 0.4 * mv + 0.35 * duration_boost
    mechanism_penalty = (agent_i.employment_stability_pressure + agent_i.career_expectation_uncertainty + agent_i.relationship_time_compression) / 3
    p = base * (1 - 0.6 * mechanism_penalty) * (0.7 + 0.5 * agent_i.marry_willingness)
    p *= bdi.intention_factor(agent_i, "marry")
    return clamp01(p)


def eligible_opposite_sex(agent: YouthAgent, all_agents: list[YouthAgent]) -> list[YouthAgent]:
    """Filter eligible opposite-sex peers for heterosexual matching."""
    target = Sex.MALE if agent.sex == Sex.FEMALE else Sex.FEMALE
    return [
        a
        for a in all_agents
        if a.id != agent.id and a.alive and a.sex == target and 18 <= a.age_ticks / 4 <= 45
    ]
