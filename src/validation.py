"""Validation checks against empirical targets."""

from __future__ import annotations


def _record(empirical_value, simulated_value, tolerance: float) -> dict:
    abs_err = abs(simulated_value - empirical_value)
    rel_err = abs_err / abs(empirical_value) if empirical_value not in [0, 0.0] else abs_err
    return {
        "empirical_value": empirical_value,
        "simulated_value": simulated_value,
        "absolute_error": abs_err,
        "relative_error": rel_err,
        "pass_or_fail": rel_err <= tolerance,
    }


def check_age_distribution_match(empirical_share: float, simulated_share: float, tolerance: float = 0.1) -> dict:
    return _record(empirical_share, simulated_share, tolerance)


def check_marital_status_distribution_match(empirical_share: float, simulated_share: float, tolerance: float = 0.1) -> dict:
    return _record(empirical_share, simulated_share, tolerance)


def check_parity_distribution_match(empirical_share: float, simulated_share: float, tolerance: float = 0.1) -> dict:
    return _record(empirical_share, simulated_share, tolerance)


def check_asfr_match(empirical_asfr: float, simulated_asfr: float, tolerance: float = 0.2) -> dict:
    return _record(empirical_asfr, simulated_asfr, tolerance)


def check_tfr_match(empirical_tfr: float, simulated_tfr: float, tolerance: float = 0.2) -> dict:
    return _record(empirical_tfr, simulated_tfr, tolerance)


def check_first_marriage_rate_match(empirical_rate: float, simulated_rate: float, tolerance: float = 0.2) -> dict:
    return _record(empirical_rate, simulated_rate, tolerance)


def check_mortality_rate_match(empirical_rate: float, simulated_rate: float, tolerance: float = 0.2) -> dict:
    return _record(empirical_rate, simulated_rate, tolerance)


def check_assortative_mating_match(empirical_value: float, simulated_value: float, tolerance: float = 0.2) -> dict:
    return _record(empirical_value, simulated_value, tolerance)
