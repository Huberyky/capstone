"""Metrics calculation."""

from __future__ import annotations

from .agent import YouthAgent
from .enums import Education, Sex

EDU_NUM = {Education.LOW: 0, Education.MID: 1, Education.HIGH: 2}


def compute_metrics(
    agents: list[YouthAgent],
    llm_stats: dict[str, float],
    agent_index: dict[int, YouthAgent] | None = None,
) -> dict[str, float]:
    """Compute requested model-level indicators in a single pass over adults."""
    adults = [a for a in agents if 18 <= a.age_ticks / 4 <= 45 and a.alive]

    # --- Single-pass accumulation (replaces 20+ separate list comprehensions) ---
    n_women = 0
    n_first_married = 0
    sum_fma = 0.0   # first_marriage_age sum
    n_first_birth = 0
    sum_fba = 0.0   # first_birth_age sum
    n_female_first_birth = 0
    sum_children_adults = 0.0
    sum_children_women = 0.0
    sum_ai = sum_task_rst = sum_entry = sum_emp_delay = sum_emp_stab = 0.0
    sum_reskill = sum_career_pred = sum_wlb = sum_art = 0.0
    sum_esp = sum_ceu = sum_rtc = 0.0
    sum_mvs = sum_fvs = sum_mw = sum_bw = sum_fi = 0.0
    homogamy = hyper = hypo = 0
    intention_counts: dict[str | None, int] = {}

    for a in adults:
        is_female = a.sex == Sex.FEMALE

        if is_female:
            n_women += 1
            sum_children_women += a.num_children
            if a.first_birth_age is not None:
                n_female_first_birth += 1

        if a.first_marriage_age is not None:
            n_first_married += 1
            sum_fma += a.first_marriage_age

        if a.first_birth_age is not None:
            n_first_birth += 1
            sum_fba += a.first_birth_age

        sum_children_adults += a.num_children
        sum_ai += a.ai_exposure
        sum_task_rst += a.task_restructuring_exposure
        sum_entry += a.entry_barrier_level
        sum_emp_delay += a.employment_entry_delay
        sum_emp_stab += a.employment_stability
        sum_reskill += a.reskilling_need
        sum_career_pred += a.career_predictability
        sum_wlb += a.work_life_boundary_blurring
        sum_art += a.available_relationship_time
        sum_esp += a.employment_stability_pressure
        sum_ceu += a.career_expectation_uncertainty
        sum_rtc += a.relationship_time_compression
        sum_mvs += a.marriage_value_score
        sum_fvs += a.fertility_value_score
        sum_mw += a.marry_willingness
        sum_bw += a.birth_willingness
        sum_fi += a.fertility_intention

        # Education homogamy — O(1) partner lookup via index when available
        if is_female and a.partner_id is not None:
            m = (
                agent_index.get(a.partner_id)
                if agent_index is not None
                else next((x for x in adults if x.id == a.partner_id), None)
            )
            if m:
                fd, md = EDU_NUM[a.education], EDU_NUM[m.education]
                if fd == md:
                    homogamy += 1
                elif fd < md:
                    hyper += 1
                else:
                    hypo += 1

        intention_counts[a.current_intention] = intention_counts.get(a.current_intention, 0) + 1

    n_a = max(1, len(adults))
    n_w = max(1, n_women)
    n_fm = max(1, n_first_married)
    n_fb = max(1, n_first_birth)
    denom = max(1, homogamy + hyper + hypo)

    out: dict[str, float] = {
        "first_marriage_rate_18_45": n_first_married / n_a,
        "first_birth_rate_18_45": n_first_birth / n_a,
        "female_first_birth_rate_18_45": n_female_first_birth / n_w,
        "avg_children_adults": sum_children_adults / n_a,
        "avg_children_women_18_45": sum_children_women / n_w,
        "mean_first_marriage_age": sum_fma / n_fm,
        "mean_first_birth_age": sum_fba / n_fb,
        "education_homogamy_share": homogamy / denom,
        "female_hypergamy_share": hyper / denom,
        "female_hypogamy_share": hypo / denom,
        "mean_ai_exposure": sum_ai / n_a,
        "mean_task_restructuring_exposure": sum_task_rst / n_a,
        "mean_entry_barrier_level": sum_entry / n_a,
        "mean_employment_entry_delay": sum_emp_delay / n_a,
        "mean_employment_stability": sum_emp_stab / n_a,
        "mean_reskilling_need": sum_reskill / n_a,
        "mean_career_predictability": sum_career_pred / n_a,
        "mean_work_life_boundary_blurring": sum_wlb / n_a,
        "mean_available_relationship_time": sum_art / n_a,
        "mean_employment_stability_pressure": sum_esp / n_a,
        "mean_career_expectation_uncertainty": sum_ceu / n_a,
        "mean_relationship_time_compression": sum_rtc / n_a,
        "mean_marriage_value_score": sum_mvs / n_a,
        "mean_fertility_value_score": sum_fvs / n_a,
        "mean_marry_willingness": sum_mw / n_a,
        "mean_birth_willingness": sum_bw / n_a,
        "mean_fertility_intention": sum_fi / n_a,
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
        out[f"share_intention_{key}"] = intention_counts.get(key, 0) / n_a

    out.update(llm_stats)
    return out
