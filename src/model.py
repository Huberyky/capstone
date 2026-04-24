"""Main ABM model loop."""

from __future__ import annotations

import random
from dataclasses import asdict

from .agent import YouthAgent
from .bdi import BDIEngine
from .config import ModelConfig, ScenarioConfig
from .enums import Education, RelationshipStatus, Sex
from .environment import update_labor_context
from .fertility import birth_probability
from .llm_client import DeepSeekClient
from .matching import date_probability, eligible_opposite_sex, encounter, marry_probability, mate_value, seek_probability
from .metrics import compute_metrics
from .utils import clamp01


class MarriageFertilityABM:
    """ABM + BDI + optional LLM social simulation."""

    def __init__(self, config: ModelConfig, scenario: ScenarioConfig, seed_offset: int = 0) -> None:
        self.config = config
        self.scenario = scenario
        self.seed = config.seed + seed_offset
        self.rng = random.Random(self.seed)
        self.bdi = BDIEngine()
        self.agents = self._init_population(config.population_size)
        self.tick = 0
        self.tick_metrics: list[dict] = []
        self.llm = DeepSeekClient(
            model=config.llm_model,
            temperature=config.llm_temperature,
            timeout=config.llm_timeout,
            refresh_interval=config.llm_refresh_interval,
            llm_weight=config.llm_weight,
        )

    def _init_population(self, n: int) -> list[YouthAgent]:
        agents: list[YouthAgent] = []
        for i in range(n):
            sex = Sex.FEMALE if self.rng.random() < 0.5 else Sex.MALE
            age = self.rng.randint(18 * self.config.ticks_per_year, 35 * self.config.ticks_per_year)
            edu = self.rng.choices([Education.LOW, Education.MID, Education.HIGH], weights=[0.3, 0.45, 0.25])[0]
            income = float(max(10_000, self.rng.gauss(55_000, 20_000)))
            agents.append(
                YouthAgent(
                    id=i,
                    sex=sex,
                    age_ticks=age,
                    education=edu,
                    income=income,
                    occupation=self.rng.choice(["service", "tech", "finance", "education", "platform_gig"]),
                    ai_exposure=clamp01(self.rng.random()),
                    school_status=self.rng.choice(["college", "vocational", "working"]),
                )
            )
        return agents

    def _apply_llm_or_fallback(self, agent: YouthAgent) -> None:
        if not self.config.use_llm or self.rng.random() > self.config.llm_sample_rate:
            decision = self.llm.fallback_decision(agent)
        else:
            context = {"age": agent.age_years(self.config.ticks_per_year), "scenario_description": self.scenario.description}
            decision = self.llm.call(agent, context, self.tick)
        weight = self.config.llm_weight
        agent.marriage_value_score = clamp01((1 - weight) * agent.marriage_value_score + weight * decision["marriage_value_score"])
        agent.fertility_value_score = clamp01((1 - weight) * agent.fertility_value_score + weight * decision["fertility_value_score"])
        agent.marry_willingness = clamp01((1 - weight) * agent.marry_willingness + weight * decision["marry_willingness"])
        agent.birth_willingness = clamp01((1 - weight) * agent.birth_willingness + weight * decision["birth_willingness"])
        agent.fertility_intention = clamp01((1 - weight) * agent.fertility_intention + weight * decision["fertility_intention"])
        agent.llm_reason = decision.get("reason", "")
        agent.last_llm_tick = self.tick

    def _step_matching(self) -> None:
        for a in self.agents:
            if not a.alive or not (18 <= a.age_years(self.config.ticks_per_year) <= 45):
                continue
            if self.rng.random() > seek_probability(a, self.bdi):
                continue
            candidates = eligible_opposite_sex(a, self.agents)
            c = encounter(a, candidates, self.config.delta_school_meeting, self.rng)
            if c is None:
                continue
            if a.partner_id is not None:
                old = next((x for x in self.agents if x.id == a.partner_id), None)
                if old and mate_value(a, c) <= mate_value(a, old):
                    continue
            p1 = date_probability(a, c, self.bdi)
            p2 = date_probability(c, a, self.bdi)
            if self.rng.random() < p1 and self.rng.random() < p2:
                a.relationship_status = c.relationship_status = RelationshipStatus.DATING
                a.partner_id = c.id
                c.partner_id = a.id
                a.relationship_duration = c.relationship_duration = 0

    def _step_marriage(self) -> None:
        for a in self.agents:
            if a.relationship_status != RelationshipStatus.DATING or a.partner_id is None:
                continue
            b = next((x for x in self.agents if x.id == a.partner_id), None)
            if not b:
                continue
            if self.rng.random() < marry_probability(a, b, self.bdi) and self.rng.random() < marry_probability(b, a, self.bdi):
                a.relationship_status = b.relationship_status = RelationshipStatus.MARRIED
                if a.first_marriage_age is None:
                    a.first_marriage_age = a.age_years(self.config.ticks_per_year)
                if b.first_marriage_age is None:
                    b.first_marriage_age = b.age_years(self.config.ticks_per_year)

    def _step_fertility(self) -> None:
        for female in [x for x in self.agents if x.sex == Sex.FEMALE and x.relationship_status == RelationshipStatus.MARRIED]:
            if female.partner_id is None:
                continue
            male = next((x for x in self.agents if x.id == female.partner_id), None)
            if not male:
                continue
            p = birth_probability(female, male, self.bdi, self.config.ticks_per_year)
            if self.rng.random() < p:
                female.num_children += 1
                male.num_children += 1
                if female.first_birth_age is None:
                    female.first_birth_age = female.age_years(self.config.ticks_per_year)
                if male.first_birth_age is None:
                    male.first_birth_age = male.age_years(self.config.ticks_per_year)

    def step(self) -> None:
        """Execute one tick of the simulation loop."""
        self.tick += 1
        for a in self.agents:
            if not a.alive:
                continue
            a.age_ticks += 1
            a.school_status = "student" if a.age_years(self.config.ticks_per_year) < 24 else "working"
            update_labor_context(a, self.scenario, self.config.ticks_per_year)
            ctx = {"age": a.age_years(self.config.ticks_per_year), "partner_quality": 0.5, "relationship_stability": 0.6 if a.partner_id else 0.4}
            self.bdi.update_beliefs(a, ctx)
            self.bdi.generate_desires(a)
            if self.bdi.should_reconsider_intention(a):
                self.bdi.select_intention(a)
            else:
                a.intention_duration += 1
            self._apply_llm_or_fallback(a)

        self._step_matching()
        self._step_marriage()
        self._step_fertility()

        for a in self.agents:
            if a.partner_id is not None:
                a.relationship_duration += 1
            if a.age_years(self.config.ticks_per_year) > 45 and self.rng.random() < 0.005:
                a.alive = False

        # Replenish
        while len([x for x in self.agents if x.alive]) < self.config.population_size:
            new_id = max(x.id for x in self.agents) + 1
            newcomer = self._init_population(1)[0]
            newcomer.id = new_id
            self.agents.append(newcomer)

        llm_stats = {
            "llm_call_count": float(self.llm.call_count),
            "llm_cache_hit_count": float(self.llm.cache_hit_count),
            "llm_fallback_count": float(self.llm.fallback_count),
            "llm_success_rate": float(self.llm.success_rate),
        }
        m = compute_metrics([a for a in self.agents if a.alive], llm_stats)
        m["tick"] = self.tick
        self.tick_metrics.append(m)

    def run(self) -> dict[str, float]:
        """Run full horizon and return final metrics."""
        total_ticks = self.config.years * self.config.ticks_per_year
        for _ in range(total_ticks):
            self.step()
        llm_stats = {
            "llm_call_count": float(self.llm.call_count),
            "llm_cache_hit_count": float(self.llm.cache_hit_count),
            "llm_fallback_count": float(self.llm.fallback_count),
            "llm_success_rate": float(self.llm.success_rate),
        }
        return compute_metrics([a for a in self.agents if a.alive], llm_stats)

    def snapshot_agents(self) -> list[dict]:
        """Return final agent snapshot as serializable records."""
        rows = []
        for a in self.agents:
            if a.alive:
                r = asdict(a)
                r["sex"] = a.sex.value
                r["education"] = a.education.value
                r["relationship_status"] = a.relationship_status.value
                rows.append(r)
        return rows
