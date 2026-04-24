"""Demography tools, schedules and empirical initializer."""

from __future__ import annotations

import math
import random
from collections import defaultdict

from .agent import YouthAgent
from .enums import Education, RelationshipStatus, Sex


def clamp(x: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(x)))


def age_to_age_group(age: int, width: int = 5, start: int = 0) -> str:
    lo = ((age - start) // width) * width + start
    hi = lo + width - 1
    return f"{lo}-{hi}"


def annual_rate_to_tick_probability(rate: float, ticks_per_year: int) -> float:
    return clamp(1 - math.exp(-max(0.0, rate) / max(1, ticks_per_year)))


def annual_probability_to_tick_probability(prob: float, ticks_per_year: int) -> float:
    prob = clamp(prob)
    return clamp(1 - (1 - prob) ** (1 / max(1, ticks_per_year)))


def mx_to_qx(mx: float, ax: float = 0.5) -> float:
    mx = max(0.0, mx)
    return clamp(mx / (1 + (1 - ax) * mx))


def qx_to_tick_probability(qx: float, ticks_per_year: int) -> float:
    return annual_probability_to_tick_probability(qx, ticks_per_year)


def compute_person_years(exposed_ticks: int, ticks_per_year: int) -> float:
    return exposed_ticks / max(1, ticks_per_year)


def compute_asfr(births_by_age: dict[int, float], women_person_years_by_age: dict[int, float]) -> dict[int, float]:
    return {a: (births_by_age.get(a, 0.0) / women_person_years_by_age[a] if women_person_years_by_age.get(a, 0) > 0 else 0.0) for a in women_person_years_by_age}


def compute_tfr_from_asfr(asfr_by_age: dict[int, float], age_width: int = 1) -> float:
    return age_width * sum(asfr_by_age.values())


def compute_first_marriage_rate(first_marriages_by_age: dict[int, float], never_married_person_years_by_age: dict[int, float]) -> dict[int, float]:
    return {a: (first_marriages_by_age.get(a, 0.0) / never_married_person_years_by_age[a] if never_married_person_years_by_age.get(a, 0) > 0 else 0.0) for a in never_married_person_years_by_age}


def compute_first_birth_rate(first_births_by_age: dict[int, float], childless_women_person_years_by_age: dict[int, float]) -> dict[int, float]:
    return {a: (first_births_by_age.get(a, 0.0) / childless_women_person_years_by_age[a] if childless_women_person_years_by_age.get(a, 0) > 0 else 0.0) for a in childless_women_person_years_by_age}


def normalize_to_unit_interval(value: float, empirical_min: float, empirical_max: float) -> float:
    if empirical_max <= empirical_min:
        return 0.5
    return clamp((value - empirical_min) / (empirical_max - empirical_min))


def weighted_mean(values: list[float], weights: list[float]) -> float:
    den = sum(weights)
    return sum(v * w for v, w in zip(values, weights)) / den if den else 0.0


class FertilitySchedule:
    def __init__(self, asfr_rows: list[dict], ticks_per_year: int, fertility_age_window: tuple[int, int] = (15, 49)) -> None:
        self.rows = asfr_rows
        self.ticks_per_year = ticks_per_year
        self.fertility_age_window = fertility_age_window

    def get_asfr(self, age: int, education: str | None = None, marital_status: str | None = None, birth_order: int | None = None) -> float:
        candidates = [r for r in self.rows if int(r.get("age", -1)) == age]
        for key in [(education, marital_status, birth_order), (education, marital_status, None), (education, None, None), (None, None, None)]:
            e, m, b = key
            sub = [r for r in candidates if (e is None or r.get("education") == e) and (m is None or r.get("marital_status") == m) and (b is None or int(r.get("birth_order", 0)) == b)]
            if sub:
                return float(sub[0].get("asfr", 0.0))
        return 0.0

    def annual_rate_to_tick_probability(self, rate: float) -> float:
        return annual_rate_to_tick_probability(rate, self.ticks_per_year)

    def birth_probability(self, agent: YouthAgent, partner: YouthAgent, model_context: dict) -> float:
        age = int(agent.age_years(model_context["ticks_per_year"]))
        if age < self.fertility_age_window[0] or age > self.fertility_age_window[1]:
            return 0.0
        base_rate = self.get_asfr(age=age, education=agent.education.value, marital_status=agent.relationship_status.value, birth_order=agent.num_children + 1)
        base_p = self.annual_rate_to_tick_probability(base_rate)
        affordability = clamp((agent.beliefs["childbearing_affordability"] + partner.beliefs["childbearing_affordability"]) / 2)
        fertility_value = clamp((agent.fertility_value_score + partner.fertility_value_score) / 2)
        bdi_factor = model_context["bdi"].intention_factor(agent, "birth")
        cmp_esp = (agent.employment_stability_pressure + partner.employment_stability_pressure) / 2
        cmp_ceu = (agent.career_expectation_uncertainty + partner.career_expectation_uncertainty) / 2
        cmp_rtc = (agent.relationship_time_compression + partner.relationship_time_compression) / 2
        mechanism_penalty = math.exp(-1.0 * cmp_esp - 1.0 * cmp_ceu - 1.0 * cmp_rtc)
        return clamp(base_p * affordability * (0.6 + 0.4 * fertility_value) * bdi_factor * mechanism_penalty)


class MarriageSchedule:
    def __init__(self, first_marriage_rows: list[dict], ticks_per_year: int) -> None:
        self.rows = first_marriage_rows
        self.ticks_per_year = ticks_per_year

    def get_first_marriage_rate(self, age: int, sex: str, education: str) -> float:
        for r in self.rows:
            if int(r["age"]) == age and r["sex"] == sex and r["education"] == education:
                return float(r["first_marriage_rate"])
        for r in self.rows:
            if int(r["age"]) == age:
                return float(r["first_marriage_rate"])
        return 0.0

    def first_marriage_tick_probability(self, age: int, sex: str, education: str) -> float:
        return annual_rate_to_tick_probability(self.get_first_marriage_rate(age, sex, education), self.ticks_per_year)


class CoaleMcNeilMarriageModel:
    def __init__(self, mean_age_at_first_marriage: float = 28.0, spread: float = 5.0, eventual_marriage_share: float = 0.85) -> None:
        self.mean = mean_age_at_first_marriage
        self.spread = spread
        self.eventual_share = eventual_marriage_share

    def fit_from_distribution(self, data: list[dict]) -> None:
        ages = [float(r["age"]) for r in data]
        dens = [float(r["density"]) for r in data]
        s = sum(dens) or 1.0
        self.mean = sum(a * d for a, d in zip(ages, dens)) / s

    def sample_first_marriage_age(self, sex: str, education: str, cohort: str, rng: random.Random) -> float:
        return max(15.0, rng.gauss(self.mean, self.spread))

    def age_specific_first_marriage_hazard(self, age: float, sex: str, education: str) -> float:
        density = math.exp(-((age - self.mean) ** 2) / (2 * self.spread**2))
        return clamp(self.eventual_share * density)


class MortalitySchedule:
    def __init__(self, life_table_rows: list[dict], ticks_per_year: int) -> None:
        self.rows = life_table_rows
        self.ticks_per_year = ticks_per_year

    def get_qx(self, age: int, sex: str) -> float:
        for r in self.rows:
            if int(r["age"]) == age and r["sex"] == sex and r.get("qx", "") != "":
                return clamp(float(r["qx"]))
        for r in self.rows:
            if int(r["age"]) == age and r["sex"] == sex and r.get("mx", "") != "":
                return mx_to_qx(float(r["mx"]))
        return clamp(0.0005 + 0.00003 * age)

    def death_probability_tick(self, age: int, sex: str) -> float:
        return qx_to_tick_probability(self.get_qx(age, sex), self.ticks_per_year)


class LeeCarterMortalityModel:
    def __init__(self) -> None:
        self.ax: dict[tuple[str, int], float] = {}
        self.drift = -0.01

    def fit(self, mortality_matrix: list[dict]) -> None:
        bucket: dict[tuple[str, int], list[float]] = defaultdict(list)
        for r in mortality_matrix:
            bucket[(r["sex"], int(r["age"]))].append(math.log(max(1e-9, float(r["mx"]))))
        self.ax = {k: sum(v) / len(v) for k, v in bucket.items()}

    def forecast(self, years_ahead: int) -> list[float]:
        return [self.drift * i for i in range(1, years_ahead + 1)]

    def get_mx(self, age: int, sex: str, year_offset: int = 0) -> float:
        ax = self.ax.get((sex, age), math.log(0.0005 + age * 0.00003))
        return math.exp(ax + self.drift * year_offset)

    def get_qx(self, age: int, sex: str, year_offset: int = 0) -> float:
        return mx_to_qx(self.get_mx(age, sex, year_offset))


class GompertzMakehamMortalityModel:
    def __init__(self, lam: float = 0.0003, alpha: float = 0.00001, beta: float = 0.09) -> None:
        self.lam = lam
        self.alpha = alpha
        self.beta = beta

    def qx(self, age: int) -> float:
        mu = self.lam + self.alpha * math.exp(self.beta * (age + 0.5))
        return clamp(1 - math.exp(-mu))


class BongaartsFertilityCalibrator:
    def __init__(self, tf: float = 15.3) -> None:
        self.tf = tf

    def compute_cm(self, age_specific_married_share: list[float], marital_fertility_schedule: list[float]) -> float:
        tfr = sum(m * f for m, f in zip(age_specific_married_share, marital_fertility_schedule))
        tmfr = sum(marital_fertility_schedule) or 1e-9
        return clamp(tfr / tmfr)

    def compute_cc(self, contraceptive_prevalence: float, contraceptive_effectiveness: float) -> float:
        return clamp(1 - contraceptive_prevalence * contraceptive_effectiveness)

    def compute_ca(self, total_abortion_rate: float | None, contraceptive_prevalence: float, tfr: float) -> float:
        if total_abortion_rate is None:
            return 1.0
        a = 0.4 * (1 + contraceptive_prevalence) * total_abortion_rate
        return clamp(tfr / (tfr + a)) if (tfr + a) > 0 else 1.0

    def compute_ci(self, postpartum_insusceptibility_months: float | None) -> float:
        i = postpartum_insusceptibility_months if postpartum_insusceptibility_months is not None else 4.0
        return clamp(20 / (18.5 + i))

    def compute_cp(self, infecundity_share: float | None) -> float:
        return clamp(1 - infecundity_share) if infecundity_share is not None else 1.0

    def compute_bongaarts_tfr(self, row: dict) -> float:
        cm = clamp(float(row.get("married_share", 0.6)))
        cc = self.compute_cc(float(row.get("contraceptive_prevalence", 0.7)), float(row.get("contraceptive_effectiveness", 0.9)))
        ca = self.compute_ca(float(row["total_abortion_rate"]) if row.get("total_abortion_rate") not in [None, ""] else None, float(row.get("contraceptive_prevalence", 0.7)), float(row.get("observed_tfr", 1.6)))
        ci = self.compute_ci(float(row["postpartum_insusceptibility_months"]) if row.get("postpartum_insusceptibility_months") not in [None, ""] else None)
        cp = self.compute_cp(float(row["infecundity_share"]) if row.get("infecundity_share") not in [None, ""] else None)
        return cm * cc * ca * ci * cp * self.tf

    def calibrate_birth_hazard_to_tfr(self, target_tfr: float) -> float:
        return math.log(max(1e-6, target_tfr / 2.1))


class PopulationInitializer:
    """Initialize agents from empirical distributions (or synthetic equivalents)."""

    def __init__(self, loader, ticks_per_year: int, seed: int = 42, legal_marriage_age: int = 18) -> None:
        self.loader = loader
        self.ticks_per_year = ticks_per_year
        self.legal_marriage_age = legal_marriage_age
        self.rng = random.Random(seed)

        self.population = loader.load_population_distribution()
        self.marital = loader.load_marital_status_distribution()
        self.parity = loader.load_parity_distribution()
        self.labor = loader.load_labor_market_data()
        self.ai_exp = loader.load_ai_exposure_data()
        self.income_dist = loader.load_income_distribution()

    def _sample_population_joint(self) -> tuple[int, str, str]:
        weights, vals = [], []
        for r in self.population:
            weights.append(float(r["count"]))
            vals.append((int(r["age"]), r["sex"], r["education"]))
        return self.rng.choices(vals, weights=weights, k=1)[0]

    def _school_status(self, age: int, education: str) -> str:
        if age < 6:
            return "pre_school"
        if age < 12:
            return "primary"
        if age < 15:
            return "junior_secondary"
        if age < 18:
            return "senior_secondary"
        if age < 23 and education == "high":
            return "college"
        return "completed"

    def _sample_occupation(self, age: int, sex: str, education: str) -> str:
        sub = [r for r in self.labor if int(r["age"]) == age and r["sex"] == sex and r["education"] == education]
        if not sub:
            sub = [r for r in self.labor if r["education"] == education]
        if not sub:
            return "service"
        vals = [r["occupation"] for r in sub]
        return self.rng.choice(vals)

    def _ai_for_occ(self, occ: str) -> dict[str, float]:
        row = next((r for r in self.ai_exp if r["occupation"] == occ), None)
        if not row:
            return {"ai_exposure": 0.5, "task_restructuring_exposure": 0.5, "entry_barrier_level": 0.5, "reskilling_need": 0.5, "remote_collaboration_intensity": 0.5, "monitoring_intensity": 0.5}
        out = {k: float(v) if k != "occupation" else v for k, v in row.items()}
        out["ai_exposure"] = clamp(self.rng.gauss(out["ai_exposure"], 0.05))
        return out

    def _sample_income(self, age: int, sex: str, education: str, occupation: str) -> tuple[float, float, int]:
        row = next((r for r in self.income_dist if int(r["age"]) == age and r["sex"] == sex and r["education"] == education and r["occupation"] == occupation), None)
        if not row:
            row = next((r for r in self.income_dist if r["education"] == education and r["occupation"] == occupation), None)
        if not row:
            income = 30000.0
        else:
            mean = float(row.get("mean", 30000))
            sd = float(row.get("sd", 0.35))
            if row.get("distribution_type") == "lognormal":
                income = self.rng.lognormvariate(math.log(max(1.0, mean)) - 0.5 * sd**2, sd)
            else:
                income = max(1000.0, self.rng.gauss(mean, mean * 0.3))
        percentile = clamp((income - 10000) / 120000)
        category = min(5, max(1, int(percentile * 5) + 1))
        return income, percentile, category

    def _sample_relationship_status(self, age: int, sex: str, education: str) -> RelationshipStatus:
        sub = [r for r in self.marital if int(r["age"]) == age and r["sex"] == sex and r["education"] == education]
        if not sub:
            return RelationshipStatus.SINGLE
        r = sub[0]
        options = [
            (RelationshipStatus.SINGLE, float(r.get("never_married_share", 1.0))),
            (RelationshipStatus.DATING, float(r.get("dating_share", 0.0))),
            (RelationshipStatus.MARRIED, float(r.get("married_share", 0.0))),
            (RelationshipStatus.DIVORCED, float(r.get("divorced_share", 0.0))),
            (RelationshipStatus.WIDOWED, float(r.get("widowed_share", 0.0))),
        ]
        if age < self.legal_marriage_age:
            options = [(st, w if st != RelationshipStatus.MARRIED else 0.0) for st, w in options]
        sts, ws = zip(*options)
        return self.rng.choices(sts, weights=ws, k=1)[0]

    def _sample_parity(self, age: int, education: str, marital_status: str) -> int:
        if age < 15:
            return 0
        sub = [r for r in self.parity if int(r["age"]) == age and r["education"] == education and r["marital_status"] == marital_status]
        if not sub:
            return 0
        ps = [int(r["parity"]) for r in sub]
        ws = [float(r["share"]) for r in sub]
        return min(6, max(0, self.rng.choices(ps, weights=ws, k=1)[0]))

    def initialize_population(self, n: int, entry_age: int = 18) -> list[YouthAgent]:
        agents: list[YouthAgent] = []
        for i in range(n):
            age, sex_s, edu_s = self._sample_population_joint()
            age = max(entry_age, age)
            age_ticks = age * self.ticks_per_year + self.rng.randrange(self.ticks_per_year)
            occ = self._sample_occupation(age, sex_s, edu_s)
            ai = self._ai_for_occ(occ)
            income, pct, cat = self._sample_income(age, sex_s, edu_s, occ)
            st = self._sample_relationship_status(age, sex_s, edu_s)
            parity = self._sample_parity(age, edu_s, st.value)

            a = YouthAgent(
                id=i,
                sex=Sex.FEMALE if sex_s == "female" else Sex.MALE,
                age_ticks=age_ticks,
                education=Education(edu_s),
                income=income,
                income_absolute=income,
                income_percentile=pct,
                income_category=cat,
                occupation=occ,
                ai_exposure=ai["ai_exposure"],
                school_status=self._school_status(age, edu_s),
                relationship_status=st,
                num_children=parity,
                task_restructuring_exposure=ai["task_restructuring_exposure"],
                entry_barrier_level=ai["entry_barrier_level"],
                reskilling_need=ai["reskilling_need"],
                remote_collaboration_intensity=ai["remote_collaboration_intensity"],
                monitoring_intensity=ai["monitoring_intensity"],
            )
            agents.append(a)

        singles_m = [a for a in agents if a.sex == Sex.MALE and a.relationship_status == RelationshipStatus.MARRIED and a.partner_id is None]
        singles_f = [a for a in agents if a.sex == Sex.FEMALE and a.relationship_status == RelationshipStatus.MARRIED and a.partner_id is None]
        while singles_m and singles_f:
            m, f = singles_m.pop(), singles_f.pop()
            m.partner_id, f.partner_id = f.id, m.id
            m.num_children = f.num_children = max(m.num_children, f.num_children)
        return agents
