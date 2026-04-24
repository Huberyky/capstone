"""Main ABM model loop."""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict

from .agent import YouthAgent
from .bdi import BDIEngine
from .config import ModelConfig, ScenarioConfig
from .enums import Education, RelationshipStatus, Sex
from .environment import update_labor_context_batch
from .fertility import birth_probability
from .llm_client import DeepSeekClient
from .matching import date_probability, encounter, marry_probability, mate_value, seek_probability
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

        # O(1) agent lookup index: id -> agent
        self.agent_index: dict[int, YouthAgent] = {a.id: a for a in self.agents}
        # Sex-partitioned pools to halve matching scan cost
        self._male_pool: list[YouthAgent] = [a for a in self.agents if a.sex == Sex.MALE]
        self._female_pool: list[YouthAgent] = [a for a in self.agents if a.sex == Sex.FEMALE]
        # Running counters so replenishment is O(1) instead of O(N) list rebuild
        self._alive_count: int = len(self.agents)
        self._max_id: int = len(self.agents) - 1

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

    def _apply_decision(self, agent: YouthAgent, decision: dict) -> None:
        weight = self.config.llm_weight
        agent.marriage_value_score = clamp01((1 - weight) * agent.marriage_value_score + weight * decision["marriage_value_score"])
        agent.fertility_value_score = clamp01((1 - weight) * agent.fertility_value_score + weight * decision["fertility_value_score"])
        agent.marry_willingness = clamp01((1 - weight) * agent.marry_willingness + weight * decision["marry_willingness"])
        agent.birth_willingness = clamp01((1 - weight) * agent.birth_willingness + weight * decision["birth_willingness"])
        agent.fertility_intention = clamp01((1 - weight) * agent.fertility_intention + weight * decision["fertility_intention"])
        agent.llm_reason = decision.get("reason", "")
        agent.last_llm_tick = self.tick

    def _step_matching(self) -> None:
        tpy = self.config.ticks_per_year
        min_t = 18 * tpy
        max_t = 45 * tpy
        delta = self.config.delta_school_meeting

        # Pre-filter eligible adults once per tick (replaces per-agent O(N/2) rebuild)
        elig_f = [a for a in self._female_pool if a.alive and min_t <= a.age_ticks <= max_t]
        elig_m = [a for a in self._male_pool   if a.alive and min_t <= a.age_ticks <= max_t]

        # Pre-partition by school status so encounter needs no inner listcomp
        fem_sch = {"student": [a for a in elig_f if a.school_status == "student"],
                   "working":  [a for a in elig_f if a.school_status == "working"]}
        mal_sch = {"student": [a for a in elig_m if a.school_status == "student"],
                   "working":  [a for a in elig_m if a.school_status == "working"]}

        for a in self.agents:
            if not a.alive or not (min_t <= a.age_ticks <= max_t):
                continue
            if self.rng.random() > seek_probability(a, self.bdi):
                continue

            # IDs are globally unique so opposite-sex pool never contains 'a' itself
            all_cands = elig_f if a.sex == Sex.MALE else elig_m
            if not all_cands:
                continue

            # Inline encounter: prefer same school; no per-candidate listcomp
            by_sch = fem_sch if a.sex == Sex.MALE else mal_sch
            same = by_sch.get(a.school_status, [])
            pool = same if (self.rng.random() < delta and same) else all_cands
            c = self.rng.choice(pool)

            if a.partner_id is not None:
                old = self.agent_index.get(a.partner_id)  # O(1) lookup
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
            b = self.agent_index.get(a.partner_id)  # O(1) lookup
            if not b:
                continue
            if self.rng.random() < marry_probability(a, b, self.bdi) and self.rng.random() < marry_probability(b, a, self.bdi):
                a.relationship_status = b.relationship_status = RelationshipStatus.MARRIED
                if a.first_marriage_age is None:
                    a.first_marriage_age = a.age_years(self.config.ticks_per_year)
                if b.first_marriage_age is None:
                    b.first_marriage_age = b.age_years(self.config.ticks_per_year)

    def _step_fertility(self) -> None:
        # Iterate female pool directly — avoids rebuilding a filtered list each tick
        for female in self._female_pool:
            if not female.alive or female.relationship_status != RelationshipStatus.MARRIED or female.partner_id is None:
                continue
            male = self.agent_index.get(female.partner_id)  # O(1) lookup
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
        alive_agents = [a for a in self.agents if a.alive]

        # Phase 1a: Tick counters and school status (scalar, fast)
        inv_tpy = 1.0 / self.config.ticks_per_year
        for a in alive_agents:
            a.age_ticks += 1
            a.school_status = "student" if a.age_ticks * inv_tpy < 24 else "working"

        # Phase 1b: Labour context — vectorised numpy batch (replaces 500 scalar calls)
        update_labor_context_batch(alive_agents, self.scenario, self.config.ticks_per_year)

        # Phase 1c: BDI beliefs — vectorised batch
        self.bdi.update_beliefs_batch(alive_agents, 0.5, self.config.ticks_per_year)

        # Phase 1d: Desires — vectorised batch
        self.bdi.generate_desires_batch(alive_agents)

        # Phase 1e: Intention update (individual decisions, stays scalar — needs agent state)
        for a in alive_agents:
            if self.bdi.should_reconsider_intention(a):
                self.bdi.select_intention(a)
            else:
                a.intention_duration += 1

        # Phase 2: LLM decisions — split into fallback (vectorised) and real API (concurrent)
        if not self.config.use_llm:
            # Fast path: all agents get vectorised fallback
            self.bdi.apply_fallback_batch(alive_agents, self.config.llm_weight, self.tick, self.llm)
        else:
            llm_needed: list[tuple[YouthAgent, dict]] = []
            fallback_agents: list[YouthAgent] = []
            for a in alive_agents:
                if self.rng.random() <= self.config.llm_sample_rate:
                    llm_needed.append((
                        a,
                        {"age": a.age_ticks * inv_tpy, "scenario_description": self.scenario.description},
                    ))
                else:
                    fallback_agents.append(a)

            # Vectorised fallback for the ~95% without LLM
            self.bdi.apply_fallback_batch(fallback_agents, self.config.llm_weight, self.tick, self.llm)

            # Concurrent LLM calls for the sampled ~5%
            if llm_needed:
                with ThreadPoolExecutor(max_workers=min(len(llm_needed), 20)) as executor:
                    future_to_agent = {
                        executor.submit(self.llm.call, a, ctx, self.tick): a
                        for a, ctx in llm_needed
                    }
                    for future in as_completed(future_to_agent):
                        a = future_to_agent[future]
                        try:
                            decision = future.result()
                        except Exception:  # noqa: BLE001
                            decision = self.llm.fallback_decision(a)
                        self._apply_decision(a, decision)

        # Phase 3: Social dynamics
        self._step_matching()
        self._step_marriage()
        self._step_fertility()

        # Phase 4: Aging and death — decrement counter instead of rebuilding list
        for a in self.agents:
            if a.partner_id is not None:
                a.relationship_duration += 1
            if a.alive and a.age_ticks * inv_tpy > 45 and self.rng.random() < 0.005:
                a.alive = False
                self._alive_count -= 1

        # Phase 5: Replenish population — O(k) counter check instead of O(N) list rebuild
        while self._alive_count < self.config.population_size:
            self._max_id += 1
            newcomer = self._init_population(1)[0]
            newcomer.id = self._max_id
            self.agents.append(newcomer)
            self.agent_index[self._max_id] = newcomer
            if newcomer.sex == Sex.MALE:
                self._male_pool.append(newcomer)
            else:
                self._female_pool.append(newcomer)
            self._alive_count += 1

        # Phase 6: Metrics — pass index for O(1) partner lookups inside compute_metrics
        llm_stats = {
            "llm_call_count": float(self.llm.call_count),
            "llm_cache_hit_count": float(self.llm.cache_hit_count),
            "llm_fallback_count": float(self.llm.fallback_count),
            "llm_success_rate": float(self.llm.success_rate),
        }
        m = compute_metrics([a for a in self.agents if a.alive], llm_stats, self.agent_index)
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
        return compute_metrics([a for a in self.agents if a.alive], llm_stats, self.agent_index)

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
