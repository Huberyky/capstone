from src.empirical_loader import EmpiricalDataLoader


def test_loader_generates_synthetic_if_missing(tmp_path):
    d = tmp_path / "empirical"
    loader = EmpiricalDataLoader(d, use_synthetic_if_missing=True)
    pop = loader.load_population_distribution()
    assert pop
    assert (d / "population_age_sex_edu.csv").exists()
