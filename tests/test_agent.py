from src.agent import YouthAgent
from src.enums import Education, Sex


def test_agent_init():
    a = YouthAgent(id=1, sex=Sex.FEMALE, age_ticks=80, education=Education.HIGH, income=50000, occupation="tech", ai_exposure=0.7, school_status="college")
    assert a.id == 1
    assert 0 <= a.beliefs["employment_security"] <= 1
