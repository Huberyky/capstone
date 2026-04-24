"""Fertility transition module."""

from __future__ import annotations

from .agent import YouthAgent
from .bdi import BDIEngine
from .demography import FertilitySchedule
from .utils import clamp01, sigmoid


def birth_probability(female: YouthAgent, male: YouthAgent, bdi: BDIEngine, ticks_per_year: int, fertility_schedule: FertilitySchedule | None = None) -> float:
    """Compute birth probability for a married couple.

    If fertility_schedule is provided, the baseline hazard comes from ASFR.
    """
    if fertility_schedule is not None:
        return fertility_schedule.birth_probability(
            female,
            male,
            {"ticks_per_year": ticks_per_year, "bdi": bdi},
        )

    relationship_duration = female.relationship_duration
    couple_affordability = clamp01((female.income + male.income) / 220_000 * 0.5 + (female.employment_stability + male.employment_stability) / 2 * 0.5)
    fertility_value_score = 0.6 * female.fertility_value_score + 0.4 * male.fertility_value_score
    birth_willingness = 0.65 * female.birth_willingness + 0.35 * male.birth_willingness
    available_time = (female.available_relationship_time + male.available_relationship_time) / 2
    couple_emp_pressure = (female.employment_stability_pressure + male.employment_stability_pressure) / 2
    couple_career_unc = (female.career_expectation_uncertainty + male.career_expectation_uncertainty) / 2
    couple_time_cmp = (female.relationship_time_compression + male.relationship_time_compression) / 2
    age_years = female.age_years(ticks_per_year)
    age_penalty = clamp01(max(0.0, age_years - 32) / 15)
    existing_children = (female.num_children + male.num_children) / 2

    z = (
        -1.8
        + 0.06 * relationship_duration
        + 1.0 * couple_affordability
        + 0.8 * fertility_value_score
        + 0.8 * birth_willingness
        + 0.7 * available_time
        - 1.0 * couple_emp_pressure
        - 1.0 * couple_career_unc
        - 1.0 * couple_time_cmp
        - 1.1 * age_penalty
        - 0.6 * existing_children
    )
    p = sigmoid(z)
    p *= bdi.intention_factor(female, "birth")
    return clamp01(p)
