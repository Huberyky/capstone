from src.agent import YouthAgent
from src.bdi import BDIEngine
from src.enums import Education, Sex


def _agent():
    return YouthAgent(id=1, sex=Sex.MALE, age_ticks=100, education=Education.MID, income=60000, occupation="service", ai_exposure=0.5, school_status="working")


def test_belief_update_and_desire_and_intention():
    a = _agent()
    a.employment_stability_pressure = 0.8
    a.career_expectation_uncertainty = 0.7
    a.relationship_time_compression = 0.6
    bdi = BDIEngine()
    bdi.update_beliefs(a, {"age": 25, "partner_quality": 0.4, "relationship_stability": 0.5})
    assert 0 <= a.beliefs["employment_security"] <= 1
    bdi.generate_desires(a)
    assert a.desires["delay_marriage"] > 0
    bdi.select_intention(a)
    assert a.current_intention is not None
