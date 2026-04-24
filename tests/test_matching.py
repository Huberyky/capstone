from src.agent import YouthAgent
from src.enums import Education, Sex
from src.matching import mate_value


def test_mate_value_range():
    a = YouthAgent(id=1, sex=Sex.FEMALE, age_ticks=96, education=Education.HIGH, income=80000, occupation="tech", ai_exposure=0.5, school_status="working")
    b = YouthAgent(id=2, sex=Sex.MALE, age_ticks=100, education=Education.MID, income=70000, occupation="tech", ai_exposure=0.4, school_status="working")
    v = mate_value(a, b)
    assert 0 <= v <= 1
