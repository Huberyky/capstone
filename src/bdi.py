"""BDI engine."""

from __future__ import annotations

from .agent import YouthAgent
from .utils import clamp01


class BDIEngine:
    """Belief-Desire-Intention updates and action modulation."""

    def update_beliefs(self, agent: YouthAgent, model_context: dict) -> None:
        """Update subjective beliefs with memory inertia."""
        rho = agent.belief_sensitivity
        age = model_context["age"]
        age_norm = clamp01((age - 18) / 20)
        signals = {
            "employment_security": 1 - agent.employment_stability_pressure,
            "career_predictability": 1 - agent.career_expectation_uncertainty,
            "time_availability": 1 - agent.relationship_time_compression,
            "marriage_affordability": clamp01(0.6 * agent.employment_stability + 0.4 * clamp01(agent.income / 100_000)),
            "childbearing_affordability": clamp01(0.5 * agent.employment_stability + 0.5 * clamp01(agent.income / 120_000)),
            "partner_quality": model_context.get("partner_quality", 0.5),
            "relationship_stability": model_context.get("relationship_stability", 0.5),
            "age_pressure": age_norm,
            "social_norm_pressure": 0.5,
            "career_entry_confidence": 1 - agent.employment_entry_delay,
            "long_term_life_planning_confidence": 1 - agent.career_expectation_uncertainty,
        }
        for k, v in signals.items():
            old = agent.beliefs.get(k, 0.5)
            agent.beliefs[k] = clamp01((1 - rho) * old + rho * clamp01(v))

    def generate_desires(self, agent: YouthAgent) -> None:
        """Generate potentially conflicting desires from beliefs/mechanisms."""
        b = agent.beliefs
        d = agent.desires
        d["seek_partner"] = clamp01(0.4 + 0.3 * b["age_pressure"] + 0.3 * b["social_norm_pressure"] - 0.3 * agent.relationship_time_compression)
        d["maintain_relationship"] = clamp01(0.2 + 0.7 * b["relationship_stability"])
        d["marry"] = clamp01(
            0.2 + 0.2 * b["relationship_stability"] + 0.2 * b["marriage_affordability"] + 0.2 * b["partner_quality"] + 0.2 * b["long_term_life_planning_confidence"]
            - 0.2 * agent.career_expectation_uncertainty - 0.2 * agent.relationship_time_compression
        )
        d["have_child"] = clamp01(
            0.1 + 0.2 * agent.fertility_value_score + 0.2 * b["childbearing_affordability"] + 0.2 * b["relationship_stability"]
            + 0.15 * b["age_pressure"] + 0.15 * b["time_availability"]
            - 0.2 * agent.employment_stability_pressure - 0.2 * agent.career_expectation_uncertainty - 0.2 * agent.relationship_time_compression
            - 0.1 * clamp01(agent.num_children / 3)
        )
        d["delay_marriage"] = clamp01((agent.employment_stability_pressure + agent.career_expectation_uncertainty + agent.relationship_time_compression) / 3)
        d["delay_childbearing"] = clamp01((agent.employment_stability_pressure + agent.career_expectation_uncertainty + agent.relationship_time_compression + clamp01(agent.num_children / 3)) / 4)
        d["stabilize_career_entry"] = clamp01(0.6 * agent.employment_stability_pressure + 0.4 * agent.employment_entry_delay)
        d["reduce_career_uncertainty"] = clamp01(0.6 * agent.career_expectation_uncertainty + 0.4 * agent.reskilling_need)
        d["protect_personal_time"] = clamp01(0.6 * agent.relationship_time_compression + 0.4 * agent.work_life_boundary_blurring)
        d["personal_autonomy"] = clamp01(0.5 + 0.3 * agent.relationship_time_compression)

    def should_reconsider_intention(self, agent: YouthAgent) -> bool:
        """Decide if intention should be reselected."""
        context_signature = round(
            agent.employment_stability_pressure + agent.career_expectation_uncertainty + agent.relationship_time_compression,
            2,
        )
        changed = abs(context_signature - agent.last_context_signature) > 0.15
        too_long = agent.intention_duration > 8
        low_score = agent.intention_score < 0.25
        no_intention = agent.current_intention is None
        relation_shift = agent.current_intention == "marry_partner" and agent.relationship_status.value == "single"
        significant_employment_shift = agent.employment_stability < 0.2 or agent.career_predictability < 0.2
        if changed:
            agent.last_context_signature = context_signature
        return any([no_intention, too_long, low_score, changed, relation_shift, significant_employment_shift])

    def select_intention(self, agent: YouthAgent) -> None:
        """Select intention from desires with feasibility and constraints."""
        d = agent.desires
        scores = {
            "search_partner": d["seek_partner"] * (1.0 if agent.relationship_status.value == "single" else 0.4),
            "maintain_relationship": d["maintain_relationship"] * (1.0 if agent.relationship_status.value != "single" else 0.2),
            "start_dating": d["seek_partner"] * (1 - agent.relationship_time_compression),
            "switch_partner": d["seek_partner"] * 0.4,
            "marry_partner": d["marry"] * clamp01(agent.beliefs["relationship_stability"] + agent.beliefs["marriage_affordability"] + agent.beliefs["partner_quality"] + agent.beliefs["long_term_life_planning_confidence"]) / 2
            - 0.35 * (agent.employment_stability_pressure + agent.career_expectation_uncertainty + agent.relationship_time_compression) / 3,
            "postpone_marriage": d["delay_marriage"],
            "have_child": d["have_child"] * clamp01(agent.beliefs["childbearing_affordability"] + agent.beliefs["relationship_stability"] + agent.beliefs["time_availability"]) / 2
            - 0.4 * (agent.employment_stability_pressure + agent.career_expectation_uncertainty + agent.relationship_time_compression) / 3,
            "postpone_childbearing": d["delay_childbearing"],
            "stabilize_career_entry": d["stabilize_career_entry"] * clamp01((agent.employment_stability_pressure + agent.employment_entry_delay) / 2),
            "reduce_career_uncertainty": d["reduce_career_uncertainty"] * clamp01((agent.career_expectation_uncertainty + agent.reskilling_need) / 2),
            "protect_personal_time": d["protect_personal_time"] * clamp01((agent.relationship_time_compression + agent.work_life_boundary_blurring) / 2),
            "exit_relationship": clamp01(agent.relationship_time_compression - agent.beliefs["relationship_stability"]),
        }
        best_action, best_score = max(scores.items(), key=lambda kv: kv[1])
        agent.current_intention = best_action
        agent.intention_score = clamp01(best_score)
        agent.intention_duration = 0

    def intention_factor(self, agent: YouthAgent, action: str) -> float:
        """Map intention to ABM behavior multiplier."""
        i = agent.current_intention
        if action == "search":
            if i == "search_partner":
                return 1.3
            if i in {"protect_personal_time", "stabilize_career_entry", "reduce_career_uncertainty"}:
                return 0.6
        if action == "date":
            if i in {"start_dating", "search_partner"}:
                return 1.2
            if i in {"protect_personal_time", "stabilize_career_entry"}:
                return 0.75
        if action == "marry":
            if i == "marry_partner":
                return 1.4
            if i in {"postpone_marriage", "stabilize_career_entry", "reduce_career_uncertainty"}:
                return 0.5
        if action == "birth":
            if i == "have_child":
                return 1.5
            if i in {"postpone_childbearing", "protect_personal_time", "reduce_career_uncertainty"}:
                return 0.55
        return 1.0
