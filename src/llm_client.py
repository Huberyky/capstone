"""DeepSeek OpenAI-compatible client wrapper with cache/fallback."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .agent import YouthAgent
from .enums import INTENTIONS
from .utils import clamp01, stable_hash

logger = logging.getLogger(__name__)

from openai import OpenAI


@dataclass
class DeepSeekClient:
    model: str
    temperature: float
    timeout: int
    refresh_interval: int
    llm_weight: float
    base_url: str = "https://api.deepseek.com"
    api_key: str | None = None
    call_count: int = 0
    cache_hit_count: int = 0
    fallback_count: int = 0
    success_count: int = 0
    cache: dict[str, tuple[int, dict[str, Any]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.api_key = self.api_key or os.getenv("DEEPSEEK_API_KEY")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout) if self.api_key else None

    def _fallback_payload(self, agent: YouthAgent) -> dict[str, Any]:
        """Build heuristic payload without mutating counters."""
        return {
            "belief_adjustments": {
                "employment_security": clamp01(1 - agent.employment_stability_pressure),
                "career_predictability": clamp01(1 - agent.career_expectation_uncertainty),
                "time_availability": clamp01(1 - agent.relationship_time_compression),
                "marriage_affordability": clamp01(agent.beliefs["marriage_affordability"]),
                "childbearing_affordability": clamp01(agent.beliefs["childbearing_affordability"]),
                "career_entry_confidence": clamp01(1 - agent.employment_entry_delay),
                "long_term_life_planning_confidence": clamp01(1 - agent.career_expectation_uncertainty),
            },
            "marriage_value_score": clamp01(0.55 - 0.25 * agent.career_expectation_uncertainty),
            "fertility_value_score": clamp01(0.5 - 0.2 * agent.relationship_time_compression),
            "marry_willingness": clamp01(0.5 - 0.25 * agent.employment_stability_pressure),
            "birth_willingness": clamp01(0.45 - 0.2 * agent.relationship_time_compression),
            "fertility_intention": clamp01(0.45 - 0.2 * agent.career_expectation_uncertainty),
            "suggested_intention": agent.current_intention or "stabilize_career_entry",
            "confidence": 0.55,
            "reason": "fallback rule used",
        }

    def build_prompt(self, agent: YouthAgent, context: dict[str, Any]) -> str:
        return (
            "你是社会模拟中的青年个体主观评估器。不要直接决定是否结婚/生育，只输出主观评价。\n"
            "你必须返回严格JSON，且包含全部字段：belief_adjustments, marriage_value_score, fertility_value_score, "
            "marry_willingness, birth_willingness, fertility_intention, suggested_intention, confidence, reason。\n"
            "belief_adjustments 必须包含：employment_security, career_predictability, time_availability, "
            "marriage_affordability, childbearing_affordability, career_entry_confidence, long_term_life_planning_confidence。\n"
            f"画像: sex={agent.sex.value}, age={context['age']:.1f}, edu={agent.education.value}, income={agent.income:.0f}, ai_exposure={agent.ai_exposure:.2f}, relation={agent.relationship_status.value}, children={agent.num_children}.\n"
            f"机制: employment_stability_pressure={agent.employment_stability_pressure:.2f}, career_expectation_uncertainty={agent.career_expectation_uncertainty:.2f}, relationship_time_compression={agent.relationship_time_compression:.2f}.\n"
            "所有数值必须在0到1；不要输出markdown、不要输出解释文本、不要省略字段。"
        )

    def _extract_json_object(self, content: str) -> dict[str, Any]:
        """Extract a JSON object even when model wraps it in extra text."""
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", content, flags=re.DOTALL)
            if not match:
                raise ValueError("invalid json") from None
            return json.loads(match.group(0))

    def _normalize_decision(self, data: dict[str, Any], agent: YouthAgent) -> dict[str, Any]:
        """Normalize potentially incomplete LLM output into full schema."""
        fallback = self._fallback_payload(agent)
        belief_defaults = fallback["belief_adjustments"].copy()
        belief_updates = data.get("belief_adjustments")
        if isinstance(belief_updates, dict):
            for k in belief_defaults:
                if k in belief_updates:
                    belief_defaults[k] = clamp01(float(belief_updates[k]))

        suggested_intention = data.get("suggested_intention", fallback["suggested_intention"])
        if suggested_intention not in INTENTIONS:
            suggested_intention = fallback["suggested_intention"]

        def _num(name: str, default: float) -> float:
            value = data.get(name, default)
            try:
                return clamp01(float(value))
            except (TypeError, ValueError):
                return default

        return {
            "belief_adjustments": belief_defaults,
            "marriage_value_score": _num("marriage_value_score", fallback["marriage_value_score"]),
            "fertility_value_score": _num("fertility_value_score", fallback["fertility_value_score"]),
            "marry_willingness": _num("marry_willingness", fallback["marry_willingness"]),
            "birth_willingness": _num("birth_willingness", fallback["birth_willingness"]),
            "fertility_intention": _num("fertility_intention", fallback["fertility_intention"]),
            "suggested_intention": suggested_intention,
            "confidence": _num("confidence", fallback["confidence"]),
            "reason": str(data.get("reason", fallback["reason"])),
        }

    def parse_response(self, content: str, agent: YouthAgent) -> dict[str, Any]:
        """Parse and normalize LLM response to required schema."""
        data = self._extract_json_object(content)
        return self._normalize_decision(data, agent)

    def fallback_decision(self, agent: YouthAgent) -> dict[str, Any]:
        self.fallback_count += 1
        return self._fallback_payload(agent)

    def call(self, agent: YouthAgent, context: dict[str, Any], tick: int) -> dict[str, Any]:
        key_payload = {"a": agent.id, "tbin": tick // max(1, self.refresh_interval), "i": agent.current_intention, "m1": round(agent.employment_stability_pressure, 2), "m2": round(agent.career_expectation_uncertainty, 2), "m3": round(agent.relationship_time_compression, 2)}
        cache_key = stable_hash(key_payload)
        if cache_key in self.cache:
            self.cache_hit_count += 1
            return self.cache[cache_key][1]
        if not self.client:
            decision = self.fallback_decision(agent)
            self.cache[cache_key] = (tick, decision)
            return decision
        prompt = self.build_prompt(agent, context)
        for _ in range(3):
            try:
                self.call_count += 1
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    messages=[{"role": "system", "content": "Output strict JSON only."}, {"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content or "{}"
                parsed = self.parse_response(content, agent)
                self.success_count += 1
                self.cache[cache_key] = (tick, parsed)
                return parsed
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM call failed, retrying: %s", exc)
                time.sleep(0.5)
        decision = self.fallback_decision(agent)
        self.cache[cache_key] = (tick, decision)
        return decision

    @property
    def success_rate(self) -> float:
        return self.success_count / self.call_count if self.call_count else 0.0
