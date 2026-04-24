"""BDI engine."""

from __future__ import annotations

import numpy as np

from .agent import YouthAgent
from .utils import clamp01

# Belief keys in fixed order for vectorised operations
_BELIEF_KEYS = [
    "employment_security",
    "career_predictability",
    "time_availability",
    "marriage_affordability",
    "childbearing_affordability",
    "partner_quality",
    "relationship_stability",
    "age_pressure",
    "social_norm_pressure",
    "career_entry_confidence",
    "long_term_life_planning_confidence",
]
_N_BELIEFS = len(_BELIEF_KEYS)
_BELIEF_IDX = {k: i for i, k in enumerate(_BELIEF_KEYS)}


class BDIEngine:
    """Belief-Desire-Intention updates and action modulation."""

    def update_beliefs(self, agent: YouthAgent, model_context: dict) -> None:
        """Update subjective beliefs with memory inertia (scalar path)."""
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
        """Generate potentially conflicting desires from beliefs/mechanisms (scalar path)."""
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
        raw = agent.employment_stability_pressure + agent.career_expectation_uncertainty + agent.relationship_time_compression
        context_signature = int(raw * 100) * 0.01  # fast 2-decimal rounding without round()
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

    # ── Optimised batch methods (called from model.step for all alive agents) ──
    # Pure-Python inlined: avoids numpy overhead (for N≤1000, array construction +
    # write-back costs more than the vectorised gain) and clamp01 call overhead.

    def update_beliefs_batch(self, agents: list[YouthAgent], partner_quality: float, ticks_per_year: int) -> None:
        """Inlined EMA belief update for all agents; skips clamping where result is provably in [0,1]."""
        inv_tpy = 1.0 / ticks_per_year
        for a in agents:
            rho = a.belief_sensitivity
            w = 1.0 - rho
            b = a.beliefs
            esp = a.employment_stability_pressure
            ceu = a.career_expectation_uncertainty
            rtc = a.relationship_time_compression
            emp_stab = a.employment_stability
            inc = a.income
            eed = a.employment_entry_delay
            # age_norm can be negative for agents < 18 — clamp inline
            age_raw = (a.age_ticks * inv_tpy - 18.0) * 0.05
            age_norm = 0.0 if age_raw < 0.0 else (1.0 if age_raw > 1.0 else age_raw)
            inc100 = inc * 1e-5
            if inc100 > 1.0:
                inc100 = 1.0
            inc120 = inc / 120_000.0
            if inc120 > 1.0:
                inc120 = 1.0
            # EMA result = w*old + rho*signal; old and signal both ∈ [0,1] → result ∈ [0,1]
            b["employment_security"]             = w * b["employment_security"]             + rho * (1.0 - esp)
            b["career_predictability"]           = w * b["career_predictability"]           + rho * (1.0 - ceu)
            b["time_availability"]               = w * b["time_availability"]               + rho * (1.0 - rtc)
            b["marriage_affordability"]          = w * b["marriage_affordability"]          + rho * (0.6 * emp_stab + 0.4 * inc100)
            b["childbearing_affordability"]      = w * b["childbearing_affordability"]      + rho * (0.5 * emp_stab + 0.5 * inc120)
            b["partner_quality"]                 = w * b["partner_quality"]                 + rho * partner_quality
            b["relationship_stability"]          = w * b["relationship_stability"]          + rho * (0.6 if a.partner_id else 0.4)
            b["age_pressure"]                    = w * b["age_pressure"]                    + rho * age_norm
            b["social_norm_pressure"]            = w * b["social_norm_pressure"]            + rho * 0.5
            b["career_entry_confidence"]         = w * b["career_entry_confidence"]         + rho * (1.0 - eed)
            b["long_term_life_planning_confidence"] = w * b["long_term_life_planning_confidence"] + rho * (1.0 - ceu)

    def generate_desires_batch(self, agents: list[YouthAgent]) -> None:
        """Inlined desire generation for all agents; avoids clamp01 call overhead."""
        for a in agents:
            b = a.beliefs
            esp = a.employment_stability_pressure
            ceu = a.career_expectation_uncertainty
            rtc = a.relationship_time_compression
            eed = a.employment_entry_delay
            rsk = a.reskilling_need
            wlb = a.work_life_boundary_blurring
            cf = a.num_children / 3.0
            if cf > 1.0: cf = 1.0
            d = a.desires

            v = 0.4 + 0.3 * b["age_pressure"] + 0.3 * b["social_norm_pressure"] - 0.3 * rtc
            d["seek_partner"] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)

            v = 0.2 + 0.7 * b["relationship_stability"]
            d["maintain_relationship"] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)

            v = (0.2 + 0.2 * b["relationship_stability"] + 0.2 * b["marriage_affordability"]
                 + 0.2 * b["partner_quality"] + 0.2 * b["long_term_life_planning_confidence"]
                 - 0.2 * ceu - 0.2 * rtc)
            d["marry"] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)

            v = (0.1 + 0.2 * a.fertility_value_score + 0.2 * b["childbearing_affordability"]
                 + 0.2 * b["relationship_stability"] + 0.15 * b["age_pressure"]
                 + 0.15 * b["time_availability"]
                 - 0.2 * esp - 0.2 * ceu - 0.2 * rtc - 0.1 * cf)
            d["have_child"] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)

            # Sum of three [0,1] values / 3 is always in [0,1]
            d["delay_marriage"] = (esp + ceu + rtc) / 3.0
            d["delay_childbearing"] = (esp + ceu + rtc + cf) * 0.25

            v = 0.6 * esp + 0.4 * eed
            d["stabilize_career_entry"] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)

            v = 0.6 * ceu + 0.4 * rsk
            d["reduce_career_uncertainty"] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)

            v = 0.6 * rtc + 0.4 * wlb
            d["protect_personal_time"] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)

            v = 0.5 + 0.3 * rtc
            d["personal_autonomy"] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)

    def apply_fallback_batch(
        self,
        agents: list[YouthAgent],
        weight: float,
        tick: int,
        llm_client,
    ) -> None:
        """Apply fallback decisions for all agents; avoids creating one dict per agent."""
        if not agents:
            return
        w1 = 1.0 - weight
        for a in agents:
            ceu = a.career_expectation_uncertainty
            rtc = a.relationship_time_compression
            esp = a.employment_stability_pressure
            # Inline clamp: 0.55-0.25*ceu ∈ [0.3, 0.55] → always in [0,1]; no clamp needed
            a.marriage_value_score  = w1 * a.marriage_value_score  + weight * (0.55 - 0.25 * ceu)
            a.fertility_value_score = w1 * a.fertility_value_score + weight * (0.50 - 0.20 * rtc)
            a.marry_willingness     = w1 * a.marry_willingness     + weight * (0.50 - 0.25 * esp)
            a.birth_willingness     = w1 * a.birth_willingness     + weight * (0.45 - 0.20 * rtc)
            a.fertility_intention   = w1 * a.fertility_intention   + weight * (0.45 - 0.20 * ceu)
            a.llm_reason = "fallback rule used"
            a.last_llm_tick = tick
        # Update LLM stats counter once for the entire batch
        with llm_client._lock:
            llm_client.fallback_count += len(agents)
