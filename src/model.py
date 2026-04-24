"""Main ABM model loop."""

from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path

from .agent import YouthAgent
from .bdi import BDIEngine
from .calibration import DemographicCalibrator
from .config import ModelConfig, ScenarioConfig
from .demography import (
    BongaartsFertilityCalibrator,
    CoaleMcNeilMarriageModel,
    FertilitySchedule,
    LeeCarterMortalityModel,
    MarriageSchedule,
    MortalitySchedule,
    PopulationInitializer,
    age_to_age_group,
)
from .empirical_loader import EmpiricalDataLoader
from .enums import Education, RelationshipStatus, Sex
from .environment import update_labor_context
from .fertility import birth_probability
from .llm_client import DeepSeekClient
from .matching import date_probability, eligible_opposite_sex, encounter, marry_probability, mate_value, seek_probability
from .metrics import compute_metrics, compute_period_and_cohort_metrics
from .utils import clamp01


class MarriageFertilityABM:
    """ABM + BDI + optional LLM social simulation."""

    def __init__(self, config: ModelConfig, scenario: ScenarioConfig, seed_offset: int = 0, replication: int = 0) -> None:
        self.config = config
        self.scenario = scenario
        self.replication = replication
        self.seed = config.seed + seed_offset
        self.rng = random.Random(self.seed)
        self.bdi = BDIEngine()
        self.tick = 0
        self.tick_metrics: list[dict] = []
        self.event_log: list[dict] = []
        self.exposure_log: list[dict] = []

        self.loader = EmpiricalDataLoader(config.empirical_data_dir, use_synthetic_if_missing=config.use_synthetic_empirical_data)
        if config.use_empirical_init:
            initializer = PopulationInitializer(self.loader, config.ticks_per_year, seed=self.seed)
            self.agents = initializer.initialize_population(config.population_size, entry_age=config.entry_age)
        else:
            self.agents = self._init_population(config.population_size)

        self.fertility_schedule = FertilitySchedule(self.loader.load_fertility_schedule(), config.ticks_per_year)
        self.marriage_schedule = MarriageSchedule(self.loader.load_first_marriage_rates(), config.ticks_per_year)
        self.mortality_schedule = MortalitySchedule(self.loader.load_life_table(), config.ticks_per_year)
        self.coale_mcneil = CoaleMcNeilMarriageModel()
        fm_dist = self.loader.load_first_marriage_age_distribution()
        if fm_dist:
            self.coale_mcneil.fit_from_distribution(fm_dist)

        self.lee_carter = LeeCarterMortalityModel()
        if config.use_lee_carter:
            self.lee_carter.fit(self.loader.load_mortality_rates())

        self.bongaarts = BongaartsFertilityCalibrator()
        self.birth_hazard_shift = 0.0
        if config.use_bongaarts:
            prox = self.loader.load_proximate_determinants()
            if prox:
                target = self.bongaarts.compute_bongaarts_tfr(prox[0])
                self.birth_hazard_shift = self.bongaarts.calibrate_birth_hazard_to_tfr(target)

        self.llm = DeepSeekClient(
            model=config.llm_model,
            temperature=config.llm_temperature,
            timeout=config.llm_timeout,
            refresh_interval=config.llm_refresh_interval,
            llm_weight=config.llm_weight,
            api_key=config.llm_api_key,
        )

        if config.calibrate:
            self._run_calibration()

    def _run_calibration(self) -> None:
        parameter_space = {
            "delta_school_meeting": (0.3, 0.95),
            "llm_weight": (0.1, 0.6),
            "birth_penalty": (0.0, 2.0),
        }
        calibrator = DemographicCalibrator(self.config, self.config.output_dir, seed=self.seed)

        target_tfr = self.config.target_tfr if self.config.target_tfr is not None else 1.6

        def evaluate(candidate):
            simulated = {"tfr": self._quick_tfr_proxy(candidate)}
            empirical = {"tfr": target_tfr}
            loss = calibrator.objective_function(simulated, empirical)
            return {"loss": loss, **simulated}

        if self.config.calibration_method == "grid_search":
            calibrator.grid_search(evaluate, {"delta_school_meeting": [0.3, 0.5, 0.7, 0.9]})
        elif self.config.calibration_method == "bayesian_like_search_placeholder":
            calibrator.bayesian_like_search_placeholder(evaluate, parameter_space, trials=self.config.calibration_trials)
        else:
            calibrator.random_search(evaluate, parameter_space, trials=self.config.calibration_trials)

    def _quick_tfr_proxy(self, candidate: dict[str, float]) -> float:
        return 1.2 + 0.6 * candidate.get("delta_school_meeting", self.config.delta_school_meeting)

    def _init_population(self, n: int) -> list[YouthAgent]:
        agents: list[YouthAgent] = []
        for i in range(n):
            sex = Sex.FEMALE if self.rng.random() < 0.5 else Sex.MALE
            age = self.rng.randint(self.config.entry_age * self.config.ticks_per_year, 40 * self.config.ticks_per_year)
            edu = self.rng.choices([Education.LOW, Education.MID, Education.HIGH], weights=[0.3, 0.45, 0.25])[0]
            income = float(max(10_000, self.rng.gauss(55_000, 20_000)))
            agents.append(
                YouthAgent(
                    id=i,
                    sex=sex,
                    age_ticks=age,
                    education=edu,
                    income=income,
                    income_absolute=income,
                    income_percentile=clamp01((income - 10000) / 120000),
                    income_category=min(5, max(1, int(clamp01((income - 10000) / 120000) * 5) + 1)),
                    occupation=self.rng.choice(["service", "tech", "finance", "education", "platform_gig"]),
                    ai_exposure=clamp01(self.rng.random()),
                    school_status=self.rng.choice(["college", "vocational", "working"]),
                )
            )
        return agents

    def _log_event(self, a: YouthAgent, event_type: str, before_status: str, after_status: str, before_children: int, after_children: int, partner_id: int | None = None) -> None:
        self.event_log.append(
            {
                "tick": self.tick,
                "year": self.tick / self.config.ticks_per_year,
                "agent_id": a.id,
                "partner_id": partner_id,
                "event_type": event_type,
                "age": a.age_years(self.config.ticks_per_year),
                "sex": a.sex.value,
                "education": a.education.value,
                "relationship_status_before": before_status,
                "relationship_status_after": after_status,
                "num_children_before": before_children,
                "num_children_after": after_children,
                "scenario": self.scenario.name,
                "replication": self.replication,
            }
        )

    def _log_exposure(self, a: YouthAgent) -> None:
        age = int(a.age_years(self.config.ticks_per_year))
        self.exposure_log.append(
            {
                "tick": self.tick,
                "year": self.tick / self.config.ticks_per_year,
                "agent_id": a.id,
                "age": age,
                "age_group": age_to_age_group(age, width=5),
                "sex": a.sex.value,
                "education": a.education.value,
                "marital_status": a.relationship_status.value,
                "parity": a.num_children,
                "alive": int(a.alive),
                "at_risk_first_marriage": int(a.first_marriage_age is None and a.relationship_status != RelationshipStatus.MARRIED and age >= self.config.entry_age),
                "at_risk_first_birth": int(a.sex == Sex.FEMALE and a.first_birth_age is None and 15 <= age <= 49),
                "at_risk_birth": int(a.sex == Sex.FEMALE and a.relationship_status == RelationshipStatus.MARRIED and 15 <= age <= 49),
                "at_risk_death": int(a.alive),
                "scenario": self.scenario.name,
                "replication": self.replication,
            }
        )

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
            if not a.alive or not (self.config.entry_age <= a.age_years(self.config.ticks_per_year) <= 45):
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
                b1, b2 = a.relationship_status.value, c.relationship_status.value
                a.relationship_status = c.relationship_status = RelationshipStatus.DATING
                a.partner_id = c.id
                c.partner_id = a.id
                a.relationship_duration = c.relationship_duration = 0
                self._log_event(a, "dating", b1, a.relationship_status.value, a.num_children, a.num_children, c.id)
                self._log_event(c, "dating", b2, c.relationship_status.value, c.num_children, c.num_children, a.id)

    def _step_marriage(self) -> None:
        for a in self.agents:
            if a.relationship_status != RelationshipStatus.DATING or a.partner_id is None:
                continue
            b = next((x for x in self.agents if x.id == a.partner_id), None)
            if not b:
                continue
            age = int(a.age_years(self.config.ticks_per_year))
            sched_p = self.marriage_schedule.first_marriage_tick_probability(age, a.sex.value, a.education.value) if a.first_marriage_age is None else 0.1
            p_a = clamp01(marry_probability(a, b, self.bdi) * (0.5 + sched_p))
            p_b = clamp01(marry_probability(b, a, self.bdi) * (0.5 + sched_p))
            if self.rng.random() < p_a and self.rng.random() < p_b:
                b1, b2 = a.relationship_status.value, b.relationship_status.value
                a.relationship_status = b.relationship_status = RelationshipStatus.MARRIED
                if a.first_marriage_age is None:
                    a.first_marriage_age = a.age_years(self.config.ticks_per_year)
                    self._log_event(a, "first_marriage", b1, a.relationship_status.value, a.num_children, a.num_children, b.id)
                if b.first_marriage_age is None:
                    b.first_marriage_age = b.age_years(self.config.ticks_per_year)
                    self._log_event(b, "first_marriage", b2, b.relationship_status.value, b.num_children, b.num_children, a.id)
                self._log_event(a, "marriage", b1, a.relationship_status.value, a.num_children, a.num_children, b.id)
                self._log_event(b, "marriage", b2, b.relationship_status.value, b.num_children, b.num_children, a.id)

    def _step_fertility(self) -> None:
        for female in [x for x in self.agents if x.sex == Sex.FEMALE and x.relationship_status == RelationshipStatus.MARRIED and x.alive]:
            if female.partner_id is None:
                continue
            male = next((x for x in self.agents if x.id == female.partner_id), None)
            if not male or not male.alive:
                continue
            p = birth_probability(female, male, self.bdi, self.config.ticks_per_year, fertility_schedule=self.fertility_schedule)
            p = clamp01(p * (1 + self.birth_hazard_shift))
            if self.rng.random() < p:
                before_f, before_m = female.num_children, male.num_children
                female.num_children += 1
                male.num_children += 1
                if female.first_birth_age is None:
                    female.first_birth_age = female.age_years(self.config.ticks_per_year)
                    self._log_event(female, "first_birth", female.relationship_status.value, female.relationship_status.value, before_f, female.num_children, male.id)
                if male.first_birth_age is None:
                    male.first_birth_age = male.age_years(self.config.ticks_per_year)
                self._log_event(female, "birth", female.relationship_status.value, female.relationship_status.value, before_f, female.num_children, male.id)
                self._log_event(male, "birth", male.relationship_status.value, male.relationship_status.value, before_m, male.num_children, female.id)

    def _step_death(self) -> None:
        for a in self.agents:
            if not a.alive:
                continue
            age = int(a.age_years(self.config.ticks_per_year))
            p_death = self.mortality_schedule.death_probability_tick(age, a.sex.value)
            if self.config.use_lee_carter:
                p_death = max(p_death, self.mortality_schedule.death_probability_tick(age, a.sex.value))
            if self.rng.random() < p_death:
                before = a.relationship_status.value
                a.alive = False
                self._log_event(a, "death", before, before, a.num_children, a.num_children, a.partner_id)

    def step(self) -> None:
        """Execute one tick of the simulation loop."""
        self.tick += 1
        for a in self.agents:
            if not a.alive:
                continue
            a.age_ticks += 1
            a.school_status = "student" if a.age_years(self.config.ticks_per_year) < 24 else "working"
            update_labor_context(a, self.scenario, self.config.ticks_per_year, self.config)
            ctx = {"age": a.age_years(self.config.ticks_per_year), "partner_quality": 0.5, "relationship_stability": 0.6 if a.partner_id else 0.4}
            self.bdi.update_beliefs(a, ctx)
            self.bdi.generate_desires(a)
            if self.bdi.should_reconsider_intention(a):
                self.bdi.select_intention(a)
            else:
                a.intention_duration += 1
            self._apply_llm_or_fallback(a)
            self._log_exposure(a)

        self._step_matching()
        self._step_marriage()
        self._step_fertility()
        self._step_death()

        while len([x for x in self.agents if x.alive]) < self.config.population_size:
            new_id = max(x.id for x in self.agents) + 1
            newcomer = self._init_population(1)[0]
            newcomer.id = new_id
            self.agents.append(newcomer)
            self._log_event(newcomer, "entry", newcomer.relationship_status.value, newcomer.relationship_status.value, newcomer.num_children, newcomer.num_children, None)

        for a in self.agents:
            if a.partner_id is not None and a.alive:
                a.relationship_duration += 1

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
        rows = []
        for a in self.agents:
            if a.alive:
                r = asdict(a)
                r["sex"] = a.sex.value
                r["education"] = a.education.value
                r["relationship_status"] = a.relationship_status.value
                rows.append(r)
        return rows

    def export_logs(self, output_dir: Path | str) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        period, cohort = compute_period_and_cohort_metrics(self.event_log, self.exposure_log, self.config.ticks_per_year)

        def write_csv(name: str, rows: list[dict]) -> None:
            import csv
            if not rows:
                (out / name).write_text("", encoding="utf-8")
                return
            with (out / name).open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        write_csv("event_log.csv", self.event_log)
        write_csv("exposure_log.csv", self.exposure_log)
        write_csv("period_metrics.csv", period)
        write_csv("cohort_metrics.csv", cohort)
