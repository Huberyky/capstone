"""Simple schema constants for empirical CSV templates."""

POPULATION_COLS = ["year", "age", "sex", "education", "count"]
MARITAL_COLS = [
    "year", "age", "sex", "education", "never_married_share", "dating_share", "married_share", "divorced_share", "widowed_share",
]
FIRST_MARRIAGE_RATE_COLS = ["year", "age", "sex", "education", "first_marriage_rate"]
FIRST_MARRIAGE_AGE_DIST_COLS = ["cohort", "sex", "education", "age", "density"]
FERTILITY_ASFR_COLS = ["year", "age", "education", "marital_status", "birth_order", "asfr"]
PARITY_COLS = ["year", "age", "education", "marital_status", "parity", "share"]
PROXIMATE_COLS = [
    "year", "age_group", "married_share", "contraceptive_prevalence", "contraceptive_effectiveness", "postpartum_insusceptibility_months", "total_abortion_rate", "infecundity_share", "observed_tfr",
]
LIFE_TABLE_COLS = ["year", "age", "sex", "mx", "qx", "lx", "ex"]
MORTALITY_COLS = ["year", "age", "sex", "mx"]
LABOR_COLS = [
    "year", "age", "sex", "education", "occupation", "income_mean", "income_sd", "unemployment_rate", "temporary_contract_share", "job_tenure_mean", "weekly_work_hours", "overtime_share", "remote_work_share", "platform_management_intensity", "monitoring_intensity",
]
AI_EXPOSURE_COLS = [
    "occupation", "ai_exposure", "task_restructuring_exposure", "entry_barrier_level", "reskilling_need", "remote_collaboration_intensity", "monitoring_intensity",
]
INCOME_DIST_COLS = ["year", "age", "sex", "education", "occupation", "distribution_type", "mean", "sd", "p10", "p25", "p50", "p75", "p90"]
ASSORTATIVE_COLS = ["year", "female_education", "male_education", "share"]
