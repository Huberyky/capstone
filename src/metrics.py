"""Metrics calculation."""

from __future__ import annotations

from collections import Counter

from .agent import YouthAgent
from .enums import Education, Sex

EDU_NUM = {Education.LOW: 0, Education.MID: 1, Education.HIGH: 2}


def _mean(vals: list[float]) -> float:
    return float(sum(vals)/len(vals)) if vals else 0.0


def compute_metrics(agents: list[YouthAgent], llm_stats: dict[str, float]) -> dict[str, float]:
    """Compute requested model-level indicators."""
    adults = [a for a in agents if 18 <= a.age_ticks / 4 <= 45 and a.alive]
    women = [a for a in adults if a.sex == Sex.FEMALE]

    first_married = [a for a in adults if a.first_marriage_age is not None]
    first_birth = [a for a in adults if a.first_birth_age is not None]
    female_first_birth = [a for a in women if a.first_birth_age is not None]

    married_women = [a for a in women if a.partner_id is not None]
    homogamy = hyper = hypo = 0
    for f in married_women:
        # pairing inferred via partner_id only
        m = next((x for x in adults if x.id == f.partner_id), None)
        if not m:
            continue
        fd, md = EDU_NUM[f.education], EDU_NUM[m.education]
        if fd == md:
            homogamy += 1
        elif fd < md:
            hyper += 1
        else:
            hypo += 1
    denom = max(1, homogamy + hyper + hypo)

    intention_counts = Counter([a.current_intention for a in adults])
    out = {
        "first_marriage_rate_18_45": len(first_married) / max(1, len(adults)),
        "first_birth_rate_18_45": len(first_birth) / max(1, len(adults)),
        "female_first_birth_rate_18_45": len(female_first_birth) / max(1, len(women)),
        "avg_children_adults": _mean([a.num_children for a in adults]),
        "avg_children_women_18_45": _mean([a.num_children for a in women]),
        "mean_first_marriage_age": _mean([a.first_marriage_age for a in first_married]),
        "mean_first_birth_age": _mean([a.first_birth_age for a in first_birth]),
        "education_homogamy_share": homogamy / denom,
        "female_hypergamy_share": hyper / denom,
        "female_hypogamy_share": hypo / denom,
        "mean_ai_exposure": _mean([a.ai_exposure for a in adults]),
        "mean_task_restructuring_exposure": _mean([a.task_restructuring_exposure for a in adults]),
        "mean_entry_barrier_level": _mean([a.entry_barrier_level for a in adults]),
        "mean_employment_entry_delay": _mean([a.employment_entry_delay for a in adults]),
        "mean_employment_stability": _mean([a.employment_stability for a in adults]),
        "mean_reskilling_need": _mean([a.reskilling_need for a in adults]),
        "mean_career_predictability": _mean([a.career_predictability for a in adults]),
        "mean_work_life_boundary_blurring": _mean([a.work_life_boundary_blurring for a in adults]),
        "mean_available_relationship_time": _mean([a.available_relationship_time for a in adults]),
        "mean_employment_stability_pressure": _mean([a.employment_stability_pressure for a in adults]),
        "mean_career_expectation_uncertainty": _mean([a.career_expectation_uncertainty for a in adults]),
        "mean_relationship_time_compression": _mean([a.relationship_time_compression for a in adults]),
        "mean_marriage_value_score": _mean([a.marriage_value_score for a in adults]),
        "mean_fertility_value_score": _mean([a.fertility_value_score for a in adults]),
        "mean_marry_willingness": _mean([a.marry_willingness for a in adults]),
        "mean_birth_willingness": _mean([a.birth_willingness for a in adults]),
        "mean_fertility_intention": _mean([a.fertility_intention for a in adults]),
    }
    for key in [
        "search_partner",
        "marry_partner",
        "postpone_marriage",
        "have_child",
        "postpone_childbearing",
        "stabilize_career_entry",
        "reduce_career_uncertainty",
        "protect_personal_time",
    ]:
        out[f"share_intention_{key}"] = intention_counts.get(key, 0) / max(1, len(adults))
    out.update(llm_stats)
    return out
