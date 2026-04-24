from src.demography import (
    annual_rate_to_tick_probability,
    compute_asfr,
    compute_first_marriage_rate,
    compute_tfr_from_asfr,
    qx_to_tick_probability,
)


def test_rate_probability_conversions_and_tfr():
    p = annual_rate_to_tick_probability(0.2, 4)
    assert 0 < p < 1
    q = qx_to_tick_probability(0.1, 4)
    assert 0 < q < 1

    asfr = compute_asfr({20: 10, 21: 8}, {20: 100.0, 21: 80.0})
    assert abs(asfr[20] - 0.1) < 1e-9
    tfr = compute_tfr_from_asfr(asfr, age_width=1)
    assert abs(tfr - 0.2) < 1e-9


def test_first_marriage_denominator_risk_set():
    rate = compute_first_marriage_rate({25: 10}, {25: 200.0})
    assert abs(rate[25] - 0.05) < 1e-9
