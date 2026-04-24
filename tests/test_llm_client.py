from src.agent import YouthAgent
from src.enums import Education, Sex
from src.llm_client import DeepSeekClient


def _agent() -> YouthAgent:
    return YouthAgent(
        id=1,
        sex=Sex.FEMALE,
        age_ticks=100,
        education=Education.HIGH,
        income=50000,
        occupation="tech",
        ai_exposure=0.7,
        school_status="completed",
    )


def test_parse_response_normalizes_partial_payload():
    client = DeepSeekClient(
        model="deepseek-chat",
        temperature=0.2,
        timeout=10,
        refresh_interval=4,
        llm_weight=0.3,
        api_key=None,
    )
    agent = _agent()
    content = '{"marriage_value_score": 0.8, "suggested_intention": "unknown"}'
    parsed = client.parse_response(content, agent)
    assert 0 <= parsed["marriage_value_score"] <= 1
    assert parsed["suggested_intention"] in {
        "search_partner",
        "maintain_relationship",
        "start_dating",
        "switch_partner",
        "marry_partner",
        "postpone_marriage",
        "have_child",
        "postpone_childbearing",
        "stabilize_career_entry",
        "reduce_career_uncertainty",
        "protect_personal_time",
        "exit_relationship",
    }
    assert "belief_adjustments" in parsed

