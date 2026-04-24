"""Agent definition."""

from __future__ import annotations

from dataclasses import dataclass, field

from .enums import Education, RelationshipStatus, Sex


def default_beliefs() -> dict[str, float]:
    return {
        "employment_security": 0.5,
        "career_predictability": 0.5,
        "time_availability": 0.5,
        "marriage_affordability": 0.5,
        "childbearing_affordability": 0.5,
        "partner_quality": 0.5,
        "relationship_stability": 0.5,
        "age_pressure": 0.3,
        "social_norm_pressure": 0.5,
        "career_entry_confidence": 0.5,
        "long_term_life_planning_confidence": 0.5,
    }


def default_desires() -> dict[str, float]:
    return {
        "seek_partner": 0.5,
        "maintain_relationship": 0.5,
        "marry": 0.4,
        "have_child": 0.3,
        "delay_marriage": 0.4,
        "delay_childbearing": 0.4,
        "stabilize_career_entry": 0.5,
        "reduce_career_uncertainty": 0.5,
        "protect_personal_time": 0.5,
        "personal_autonomy": 0.5,
    }


@dataclass
class YouthAgent:
    """Youth agent carrying socio-economic, BDI, and LLM states."""

    id: int
    sex: Sex
    age_ticks: int
    education: Education
    income: float
    income_absolute: float = 0.0
    income_percentile: float = 0.5
    income_category: int = 3
    occupation: str = "service"
    ai_exposure: float = 0.5
    school_status: str = "completed"
    relationship_status: RelationshipStatus = RelationshipStatus.SINGLE
    partner_id: int | None = None
    relationship_duration: int = 0
    num_children: int = 0
    first_marriage_age: float | None = None
    first_birth_age: float | None = None
    alive: bool = True

    task_restructuring_exposure: float = 0.0
    entry_barrier_level: float = 0.0
    employment_entry_delay: float = 0.0
    employment_stability: float = 0.5
    reskilling_need: float = 0.0
    career_predictability: float = 0.5
    monitoring_intensity: float = 0.0
    remote_collaboration_intensity: float = 0.0
    work_life_boundary_blurring: float = 0.0
    available_relationship_time: float = 0.5

    employment_stability_pressure: float = 0.0
    career_expectation_uncertainty: float = 0.0
    relationship_time_compression: float = 0.0

    beliefs: dict[str, float] = field(default_factory=default_beliefs)
    desires: dict[str, float] = field(default_factory=default_desires)
    current_intention: str | None = None
    intention_duration: int = 0
    commitment_strength: float = 0.5
    intention_score: float = 0.0
    belief_sensitivity: float = 0.35
    last_context_signature: float = 0.0

    marriage_value_score: float = 0.5
    fertility_value_score: float = 0.5
    marry_willingness: float = 0.5
    birth_willingness: float = 0.5
    fertility_intention: float = 0.5
    llm_reason: str = ""
    last_llm_tick: int = -999999

    def __post_init__(self) -> None:
        if self.income_absolute == 0.0:
            self.income_absolute = self.income

    def age_years(self, ticks_per_year: int) -> float:
        """Convert ticks to age in years."""
        return self.age_ticks / ticks_per_year
