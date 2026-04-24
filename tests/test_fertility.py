from src.agent import YouthAgent
from src.bdi import BDIEngine
from src.enums import Education, Sex
from src.fertility import birth_probability


def test_birth_probability_range():
    f = YouthAgent(id=1, sex=Sex.FEMALE, age_ticks=110, education=Education.HIGH, income=70000, occupation="tech", ai_exposure=0.5, school_status="working")
    m = YouthAgent(id=2, sex=Sex.MALE, age_ticks=114, education=Education.HIGH, income=80000, occupation="finance", ai_exposure=0.6, school_status="working")
    f.relationship_duration = 8
    p = birth_probability(f, m, BDIEngine(), ticks_per_year=4)
    assert 0 <= p <= 1
