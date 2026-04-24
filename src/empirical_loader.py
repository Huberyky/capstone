"""Empirical data loading and synthetic calibration data generation."""

from __future__ import annotations

import csv
import math
import warnings
from pathlib import Path

from .data_schema import (
    AI_EXPOSURE_COLS,
    ASSORTATIVE_COLS,
    FERTILITY_ASFR_COLS,
    FIRST_MARRIAGE_AGE_DIST_COLS,
    FIRST_MARRIAGE_RATE_COLS,
    INCOME_DIST_COLS,
    LABOR_COLS,
    LIFE_TABLE_COLS,
    MARITAL_COLS,
    MORTALITY_COLS,
    PARITY_COLS,
    POPULATION_COLS,
    PROXIMATE_COLS,
)


class EmpiricalDataLoader:
    """Load empirical files, generating demographically plausible synthetic data if missing."""

    def __init__(self, data_dir: Path | str, use_synthetic_if_missing: bool = True, base_year: int = 2020) -> None:
        self.data_dir = Path(data_dir)
        self.use_synthetic_if_missing = use_synthetic_if_missing
        self.base_year = base_year

    def _read_csv(self, name: str) -> list[dict]:
        path = self.data_dir / name
        if not path.exists():
            if self.use_synthetic_if_missing:
                warnings.warn(f"Missing empirical file {name}; generating synthetic calibration data.")
                self.generate_synthetic_data_if_missing()
            else:
                warnings.warn(f"Missing empirical file {name}; returning empty table.")
                return []
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _write_csv(self, name: str, cols: list[str], rows: list[dict]) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        path = self.data_dir / name
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    def load_population_distribution(self) -> list[dict]:
        return self._read_csv("population_age_sex_edu.csv")

    def load_marital_status_distribution(self) -> list[dict]:
        return self._read_csv("marital_status_by_age_sex_edu.csv")

    def load_fertility_schedule(self) -> list[dict]:
        return self._read_csv("fertility_asfr.csv")

    def load_parity_distribution(self) -> list[dict]:
        return self._read_csv("parity_distribution.csv")

    def load_life_table(self) -> list[dict]:
        return self._read_csv("life_table.csv")

    def load_mortality_rates(self) -> list[dict]:
        return self._read_csv("mortality_rates_age_sex_year.csv")

    def load_labor_market_data(self) -> list[dict]:
        return self._read_csv("labor_market_by_age_edu_occ.csv")

    def load_ai_exposure_data(self) -> list[dict]:
        return self._read_csv("occupation_ai_exposure.csv")

    def load_income_distribution(self) -> list[dict]:
        return self._read_csv("income_distribution.csv")

    def load_assortative_mating_matrix(self) -> list[dict]:
        return self._read_csv("assortative_mating_matrix.csv")

    def load_first_marriage_rates(self) -> list[dict]:
        return self._read_csv("first_marriage_rates.csv")

    def load_first_marriage_age_distribution(self) -> list[dict]:
        return self._read_csv("first_marriage_age_distribution.csv")

    def load_proximate_determinants(self) -> list[dict]:
        return self._read_csv("proximate_determinants_fertility.csv")

    def generate_synthetic_data_if_missing(self) -> None:
        """Generate synthetic data for demonstration only; not a real estimate.

        The generated data obeys broad demographic regularities:
        non-uniform age structure, reproductive ages concentrated 15-49,
        unimodal ASFR, age-rising mortality, and occupation-linked AI exposure.
        """
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if not (self.data_dir / "population_age_sex_edu.csv").exists():
            rows = []
            for age in range(0, 86):
                age_mass = math.exp(-((age - 30) ** 2) / (2 * 17**2)) + 0.5 * math.exp(-((age - 8) ** 2) / (2 * 5**2))
                for sex in ["male", "female"]:
                    for edu, edu_w in [("low", 0.35), ("mid", 0.45), ("high", 0.20)]:
                        count = max(1, int(1500 * age_mass * edu_w))
                        rows.append({"year": self.base_year, "age": age, "sex": sex, "education": edu, "count": count})
            self._write_csv("population_age_sex_edu.csv", POPULATION_COLS, rows)

        if not (self.data_dir / "marital_status_by_age_sex_edu.csv").exists():
            rows = []
            for age in range(0, 86):
                for sex in ["male", "female"]:
                    for edu in ["low", "mid", "high"]:
                        married = 0.0 if age < 18 else min(0.75, max(0.0, (age - 20) / 25))
                        dating = 0.0 if age < 15 else max(0.0, 0.2 - abs(age - 25) * 0.008)
                        widowed = 0.0 if age < 45 else min(0.25, (age - 45) * 0.007)
                        divorced = 0.0 if age < 25 else min(0.2, (age - 25) * 0.005)
                        never = max(0.0, 1 - married - dating - widowed - divorced)
                        rows.append({
                            "year": self.base_year,
                            "age": age,
                            "sex": sex,
                            "education": edu,
                            "never_married_share": round(never, 5),
                            "dating_share": round(dating, 5),
                            "married_share": round(married, 5),
                            "divorced_share": round(divorced, 5),
                            "widowed_share": round(widowed, 5),
                        })
            self._write_csv("marital_status_by_age_sex_edu.csv", MARITAL_COLS, rows)

        if not (self.data_dir / "fertility_asfr.csv").exists():
            rows = []
            for age in range(15, 50):
                base = 0.12 * math.exp(-((age - 28) ** 2) / (2 * 6**2))
                for edu, m in [("low", 0.9), ("mid", 1.0), ("high", 0.85)]:
                    rows.append({"year": self.base_year, "age": age, "education": edu, "marital_status": "married", "birth_order": 1, "asfr": round(base * m, 5)})
                    rows.append({"year": self.base_year, "age": age, "education": edu, "marital_status": "married", "birth_order": 2, "asfr": round(base * m * 0.65, 5)})
            self._write_csv("fertility_asfr.csv", FERTILITY_ASFR_COLS, rows)

        if not (self.data_dir / "parity_distribution.csv").exists():
            rows = []
            for age in range(15, 50):
                for edu in ["low", "mid", "high"]:
                    for m in ["single", "dating", "married"]:
                        p0 = max(0.1, 1 - (age - 15) * 0.03)
                        p1 = min(0.5, 0.2 + (age - 20) * 0.02)
                        p2 = min(0.4, max(0.05, (age - 25) * 0.02))
                        p3 = max(0.0, 1 - p0 - p1 - p2)
                        for parity, share in enumerate([p0, p1, p2, p3]):
                            rows.append({"year": self.base_year, "age": age, "education": edu, "marital_status": m, "parity": parity, "share": round(max(0.0, share), 5)})
            self._write_csv("parity_distribution.csv", PARITY_COLS, rows)

        if not (self.data_dir / "first_marriage_rates.csv").exists():
            rows = []
            for age in range(15, 60):
                hz = 0.0 if age < 18 else 0.09 * math.exp(-((age - 28) ** 2) / (2 * 7**2))
                for sex in ["male", "female"]:
                    for edu in ["low", "mid", "high"]:
                        rows.append({"year": self.base_year, "age": age, "sex": sex, "education": edu, "first_marriage_rate": round(hz, 5)})
            self._write_csv("first_marriage_rates.csv", FIRST_MARRIAGE_RATE_COLS, rows)

        if not (self.data_dir / "first_marriage_age_distribution.csv").exists():
            rows = []
            for age in range(15, 60):
                d = math.exp(-((age - 28) ** 2) / (2 * 6**2))
                for sex in ["male", "female"]:
                    for edu in ["low", "mid", "high"]:
                        rows.append({"cohort": "1990-1995", "sex": sex, "education": edu, "age": age, "density": round(d, 8)})
            self._write_csv("first_marriage_age_distribution.csv", FIRST_MARRIAGE_AGE_DIST_COLS, rows)

        if not (self.data_dir / "life_table.csv").exists():
            rows = []
            lx = 100000
            for age in range(0, 101):
                for sex in ["male", "female"]:
                    mx = 0.0005 + 0.00003 * age + (0.00002 * (age**2) / 100)
                    qx = 1 - math.exp(-mx)
                    rows.append({"year": self.base_year, "age": age, "sex": sex, "mx": round(mx, 7), "qx": round(qx, 7), "lx": int(lx), "ex": round(max(0, 82 - age), 2)})
                lx *= (1 - qx)
            self._write_csv("life_table.csv", LIFE_TABLE_COLS, rows)

        if not (self.data_dir / "mortality_rates_age_sex_year.csv").exists():
            rows = []
            for year in [2010, 2015, 2020]:
                for age in range(0, 101):
                    for sex in ["male", "female"]:
                        mx = (0.0006 + 0.00003 * age + 0.00002 * (age**2) / 100) * (1 - (year - 2010) * 0.01)
                        rows.append({"year": year, "age": age, "sex": sex, "mx": round(mx, 8)})
            self._write_csv("mortality_rates_age_sex_year.csv", MORTALITY_COLS, rows)

        occupations = ["service", "manufacturing", "logistics", "tech", "finance", "education", "platform_gig"]
        if not (self.data_dir / "labor_market_by_age_edu_occ.csv").exists():
            rows = []
            for age in range(18, 61):
                for sex in ["male", "female"]:
                    for edu in ["low", "mid", "high"]:
                        for occ in occupations:
                            base_income = 22000 + age * 1200 + {"low": 0, "mid": 8000, "high": 18000}[edu] + {"tech": 15000, "finance": 12000, "education": 6000}.get(occ, 0)
                            rows.append({
                                "year": self.base_year,
                                "age": age,
                                "sex": sex,
                                "education": edu,
                                "occupation": occ,
                                "income_mean": round(base_income, 2),
                                "income_sd": 12000,
                                "unemployment_rate": round(max(0.02, 0.2 - age * 0.002), 3),
                                "temporary_contract_share": 0.35 if age < 28 else 0.18,
                                "job_tenure_mean": round(max(1.0, (age - 20) * 0.6), 2),
                                "weekly_work_hours": 42 if occ != "education" else 39,
                                "overtime_share": 0.25 if occ in {"tech", "platform_gig", "finance"} else 0.12,
                                "remote_work_share": 0.5 if occ in {"tech", "finance", "education"} else 0.15,
                                "platform_management_intensity": 0.8 if occ == "platform_gig" else 0.35,
                                "monitoring_intensity": 0.7 if occ in {"platform_gig", "logistics"} else 0.45,
                            })
            self._write_csv("labor_market_by_age_edu_occ.csv", LABOR_COLS, rows)

        if not (self.data_dir / "occupation_ai_exposure.csv").exists():
            rows = [
                {"occupation": "service", "ai_exposure": 0.35, "task_restructuring_exposure": 0.45, "entry_barrier_level": 0.35, "reskilling_need": 0.45, "remote_collaboration_intensity": 0.25, "monitoring_intensity": 0.4},
                {"occupation": "manufacturing", "ai_exposure": 0.4, "task_restructuring_exposure": 0.5, "entry_barrier_level": 0.45, "reskilling_need": 0.5, "remote_collaboration_intensity": 0.2, "monitoring_intensity": 0.55},
                {"occupation": "logistics", "ai_exposure": 0.45, "task_restructuring_exposure": 0.55, "entry_barrier_level": 0.45, "reskilling_need": 0.5, "remote_collaboration_intensity": 0.25, "monitoring_intensity": 0.7},
                {"occupation": "tech", "ai_exposure": 0.85, "task_restructuring_exposure": 0.8, "entry_barrier_level": 0.7, "reskilling_need": 0.85, "remote_collaboration_intensity": 0.8, "monitoring_intensity": 0.55},
                {"occupation": "finance", "ai_exposure": 0.75, "task_restructuring_exposure": 0.7, "entry_barrier_level": 0.68, "reskilling_need": 0.75, "remote_collaboration_intensity": 0.7, "monitoring_intensity": 0.65},
                {"occupation": "education", "ai_exposure": 0.5, "task_restructuring_exposure": 0.45, "entry_barrier_level": 0.5, "reskilling_need": 0.6, "remote_collaboration_intensity": 0.5, "monitoring_intensity": 0.4},
                {"occupation": "platform_gig", "ai_exposure": 0.65, "task_restructuring_exposure": 0.6, "entry_barrier_level": 0.3, "reskilling_need": 0.55, "remote_collaboration_intensity": 0.6, "monitoring_intensity": 0.85},
            ]
            self._write_csv("occupation_ai_exposure.csv", AI_EXPOSURE_COLS, rows)

        if not (self.data_dir / "income_distribution.csv").exists():
            rows = []
            for age in range(18, 61):
                for sex in ["male", "female"]:
                    for edu in ["low", "mid", "high"]:
                        for occ in occupations:
                            mean = 22000 + age * 1300 + {"low": 0, "mid": 9000, "high": 20000}[edu] + {"tech": 15000, "finance": 12000}.get(occ, 0)
                            rows.append({"year": self.base_year, "age": age, "sex": sex, "education": edu, "occupation": occ, "distribution_type": "lognormal", "mean": round(mean, 2), "sd": 0.35, "p10": round(mean * 0.5, 2), "p25": round(mean * 0.7, 2), "p50": round(mean, 2), "p75": round(mean * 1.3, 2), "p90": round(mean * 1.8, 2)})
            self._write_csv("income_distribution.csv", INCOME_DIST_COLS, rows)

        if not (self.data_dir / "assortative_mating_matrix.csv").exists():
            rows = []
            combos = [("low", "low", 0.18), ("low", "mid", 0.08), ("low", "high", 0.02), ("mid", "low", 0.07), ("mid", "mid", 0.35), ("mid", "high", 0.08), ("high", "low", 0.02), ("high", "mid", 0.08), ("high", "high", 0.12)]
            for f, m, share in combos:
                rows.append({"year": self.base_year, "female_education": f, "male_education": m, "share": share})
            self._write_csv("assortative_mating_matrix.csv", ASSORTATIVE_COLS, rows)

        if not (self.data_dir / "proximate_determinants_fertility.csv").exists():
            rows = [{"year": self.base_year, "age_group": "15-49", "married_share": 0.58, "contraceptive_prevalence": 0.72, "contraceptive_effectiveness": 0.9, "postpartum_insusceptibility_months": 4.5, "total_abortion_rate": 0.35, "infecundity_share": 0.05, "observed_tfr": 1.6}]
            self._write_csv("proximate_determinants_fertility.csv", PROXIMATE_COLS, rows)
