from src.calibration import DemographicCalibrator
from src.config import ModelConfig


def test_objective_function_scalar_vector_matrix(tmp_path):
    c = DemographicCalibrator(ModelConfig(), output_dir=tmp_path, seed=1)
    sim = {
        "asfr": [0.1, 0.2],
        "tfr": 1.6,
        "first_marriage_rate": [0.05, 0.04],
        "mean_first_marriage_age": 28,
        "mean_first_birth_age": 29,
        "education_mating_matrix": [[0.4, 0.1], [0.1, 0.4]],
        "mortality": [0.001, 0.002],
        "mechanism_distribution": [0.2, 0.3, 0.4],
    }
    emp = {
        "asfr": [0.1, 0.19],
        "tfr": 1.7,
        "first_marriage_rate": [0.05, 0.05],
        "mean_first_marriage_age": 27.5,
        "mean_first_birth_age": 28.5,
        "education_mating_matrix": [[0.41, 0.09], [0.1, 0.4]],
        "mortality": [0.0011, 0.0022],
        "mechanism_distribution": [0.2, 0.35, 0.45],
    }
    loss = c.objective_function(sim, emp)
    assert loss >= 0
