"""Metrics calculation."""

from __future__ import annotations

from collections import Counter, defaultdict

from .agent import YouthAgent
from .demography import (
    compute_asfr,
    compute_first_birth_rate,
    compute_first_marriage_rate,
    compute_person_years,
    compute_tfr_from_asfr,
)
from .enums import Education, Sex

EDU_NUM = {Education.LOW: 0, Education.MID: 1, Education.HIGH: 2}


def _mean(vals: list[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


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


def compute_period_and_cohort_metrics(event_log: list[dict], exposure_log: list[dict], ticks_per_year: int) -> tuple[list[dict], list[dict]]:
    """Compute demographically valid period and cohort indicators from event/exposure logs."""
    births_by_age = defaultdict(float)
    first_births_by_age = defaultdict(float)
    first_marriages_by_age = defaultdict(float)
    deaths_by_age = defaultdict(float)

    women_py_by_age = defaultdict(float)
    childless_women_py_by_age = defaultdict(float)
    never_married_py_by_age = defaultdict(float)
    at_risk_death_py_by_age = defaultdict(float)

    for ex in exposure_log:
        age = int(ex["age"])
        if ex["sex"] == "female" and int(ex["alive"]) == 1 and 15 <= age <= 49:
            women_py_by_age[age] += compute_person_years(1, ticks_per_year)
            if int(ex["parity"]) == 0:
                childless_women_py_by_age[age] += compute_person_years(1, ticks_per_year)
        if int(ex["at_risk_first_marriage"]) == 1:
            never_married_py_by_age[age] += compute_person_years(1, ticks_per_year)
        if int(ex["at_risk_death"]) == 1:
            at_risk_death_py_by_age[age] += compute_person_years(1, ticks_per_year)

    for ev in event_log:
        age = int(float(ev["age"]))
        if ev["event_type"] == "birth" and ev["sex"] == "female":
            births_by_age[age] += 1
        if ev["event_type"] == "first_birth" and ev["sex"] == "female":
            first_births_by_age[age] += 1
        if ev["event_type"] == "first_marriage":
            first_marriages_by_age[age] += 1
        if ev["event_type"] == "death":
            deaths_by_age[age] += 1

    asfr = compute_asfr(births_by_age, women_py_by_age)
    tfr = compute_tfr_from_asfr(asfr, age_width=1)
    first_birth_rate = compute_first_birth_rate(first_births_by_age, childless_women_py_by_age)
    first_marriage_rate = compute_first_marriage_rate(first_marriages_by_age, never_married_py_by_age)
    mortality_mx = {a: (deaths_by_age[a] / at_risk_death_py_by_age[a] if at_risk_death_py_by_age[a] > 0 else 0.0) for a in at_risk_death_py_by_age}

    period_rows = []
    for age in sorted(set(list(women_py_by_age.keys()) + list(never_married_py_by_age.keys()) + list(at_risk_death_py_by_age.keys()))):
        period_rows.append(
            {
                "age": age,
                "period_asfr_by_age": asfr.get(age, 0.0),
                "period_first_birth_rate_by_age": first_birth_rate.get(age, 0.0),
                "period_first_marriage_rate_by_age": first_marriage_rate.get(age, 0.0),
                "period_mortality_rate_by_age": mortality_mx.get(age, 0.0),
                "period_tfr": tfr,
                "denominator_women_person_years": women_py_by_age.get(age, 0.0),
                "denominator_childless_women_person_years": childless_women_py_by_age.get(age, 0.0),
                "denominator_never_married_person_years": never_married_py_by_age.get(age, 0.0),
            }
        )

    # Cohort metrics approximated from event log identities
    female_ids = {e["agent_id"] for e in exposure_log if e["sex"] == "female"}
    first_married_ids = {e["agent_id"] for e in event_log if e["event_type"] == "first_marriage" and e["sex"] == "female"}
    first_birth_ids = {e["agent_id"] for e in event_log if e["event_type"] == "first_birth" and e["sex"] == "female"}
    age_first_marriage = [float(e["age"]) for e in event_log if e["event_type"] == "first_marriage" and e["sex"] == "female"]
    age_first_birth = [float(e["age"]) for e in event_log if e["event_type"] == "first_birth" and e["sex"] == "female"]
    births_by_agent = defaultdict(int)
    for e in event_log:
        if e["event_type"] == "birth" and e["sex"] == "female":
            births_by_agent[e["agent_id"]] += 1

    cohort_row = {
        "cohort_ever_married_share": len(first_married_ids) / max(1, len(female_ids)),
        "cohort_mean_age_at_first_marriage": _mean(age_first_marriage),
        "cohort_ever_had_child_share": len(first_birth_ids) / max(1, len(female_ids)),
        "cohort_mean_age_at_first_birth": _mean(age_first_birth),
        "cohort_completed_fertility": _mean(list(births_by_agent.values())),
        "cohort_childlessness_rate": 1 - len(first_birth_ids) / max(1, len(female_ids)),
        "mean_age_at_first_birth": _mean(age_first_birth),
    }
    return period_rows, [cohort_row]
