"""Labor context update functions."""

from __future__ import annotations

import numpy as np

from .agent import YouthAgent
from .config import ScenarioConfig
from .enums import Education, RelationshipStatus
from .utils import clamp01

EDU_NUM = {Education.LOW: 0.2, Education.MID: 0.5, Education.HIGH: 0.8}

_SINGLE = RelationshipStatus.SINGLE


def update_labor_context(agent: YouthAgent, scenario: ScenarioConfig, ticks_per_year: int) -> None:
    """Update labor variables and three mechanism variables each tick (scalar path)."""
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
    relation_bonus = 0.1 if agent.relationship_status != _SINGLE else 0.0
    agent.available_relationship_time = clamp01(1 - 0.55 * agent.work_life_boundary_blurring - 0.2 * agent.monitoring_intensity + relation_bonus)

    agent.employment_stability_pressure = clamp01(
        0.35 * agent.employment_entry_delay + 0.3 * (1 - agent.employment_stability) + 0.2 * agent.task_restructuring_exposure + 0.15 * agent.entry_barrier_level
    )
    agent.career_expectation_uncertainty = clamp01(0.45 * agent.reskilling_need + 0.35 * (1 - agent.career_predictability) + 0.2 * agent.ai_exposure)
    agent.relationship_time_compression = clamp01(
        0.35 * agent.work_life_boundary_blurring + 0.25 * agent.monitoring_intensity + 0.2 * agent.remote_collaboration_intensity + 0.2 * (1 - agent.available_relationship_time)
    )


def update_labor_context_batch(agents: list[YouthAgent], scenario: ScenarioConfig, ticks_per_year: int) -> None:
    """Vectorised numpy version of update_labor_context — processes all agents in one pass."""
    n = len(agents)
    if n == 0:
        return

    inv_tpy = 1.0 / ticks_per_year

    # --- Extract inputs (one Python loop, no attribute lookup inside numpy) ---
    ai_exp = np.empty(n)
    income = np.empty(n)
    edu_num = np.empty(n)
    age = np.empty(n)
    not_single = np.empty(n)

    for i, a in enumerate(agents):
        ai_exp[i] = a.ai_exposure
        income[i] = a.income
        edu_num[i] = EDU_NUM[a.education]
        age[i] = a.age_ticks * inv_tpy
        not_single[i] = 0.0 if a.relationship_status is _SINGLE else 1.0

    # --- Vectorised computation (numpy SIMD, no Python per-element calls) ---
    sc = scenario
    task_rst = np.clip(ai_exp * sc.task_restructuring_multiplier, 0.0, 1.0)
    entry_barrier = np.clip(0.5 * ai_exp * sc.entry_barrier_multiplier + 0.3 * (1.0 - edu_num), 0.0, 1.0)

    age_entry_penalty = np.where(
        age < 26.0,
        np.clip((26.0 - age) * 0.1, 0.0, 1.0),
        0.05,
    )
    emp_entry_delay = np.clip(0.4 * task_rst + 0.4 * entry_barrier + 0.2 * age_entry_penalty, 0.0, 1.0)
    emp_stab = np.clip(
        0.35 * np.clip(income * (1.0 / 120_000.0), 0.0, 1.0)
        + 0.35 * (1.0 - emp_entry_delay)
        + 0.3 * (1.0 / sc.employment_stability_multiplier),
        0.0, 1.0,
    )
    reskilling = np.clip(0.6 * ai_exp * sc.reskilling_multiplier + 0.2 * (1.0 - edu_num), 0.0, 1.0)
    career_pred = np.clip(1.0 - (0.45 * reskilling + 0.3 * task_rst + 0.25 * (1.0 - emp_stab)), 0.0, 1.0)
    monitoring = np.clip(ai_exp * sc.monitoring_multiplier, 0.0, 1.0)
    remote_collab = np.clip(ai_exp * sc.remote_collaboration_multiplier, 0.0, 1.0)
    wlb = np.clip((0.5 * monitoring + 0.5 * remote_collab) * sc.work_life_blurring_multiplier, 0.0, 1.0)
    relation_bonus = not_single * 0.1
    art = np.clip(1.0 - 0.55 * wlb - 0.2 * monitoring + relation_bonus, 0.0, 1.0)
    esp = np.clip(0.35 * emp_entry_delay + 0.3 * (1.0 - emp_stab) + 0.2 * task_rst + 0.15 * entry_barrier, 0.0, 1.0)
    ceu = np.clip(0.45 * reskilling + 0.35 * (1.0 - career_pred) + 0.2 * ai_exp, 0.0, 1.0)
    rtc = np.clip(0.35 * wlb + 0.25 * monitoring + 0.2 * remote_collab + 0.2 * (1.0 - art), 0.0, 1.0)

    # --- Write back (one Python loop) ---
    for i, a in enumerate(agents):
        a.task_restructuring_exposure = task_rst[i]
        a.entry_barrier_level = entry_barrier[i]
        a.employment_entry_delay = emp_entry_delay[i]
        a.employment_stability = emp_stab[i]
        a.reskilling_need = reskilling[i]
        a.career_predictability = career_pred[i]
        a.monitoring_intensity = monitoring[i]
        a.remote_collaboration_intensity = remote_collab[i]
        a.work_life_boundary_blurring = wlb[i]
        a.available_relationship_time = art[i]
        a.employment_stability_pressure = esp[i]
        a.career_expectation_uncertainty = ceu[i]
        a.relationship_time_compression = rtc[i]
