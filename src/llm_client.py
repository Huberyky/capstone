"""DeepSeek OpenAI-compatible client wrapper with cache/fallback."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .agent import YouthAgent
from .enums import INTENTIONS
from .utils import clamp01, stable_hash

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI
except Exception:  # noqa: BLE001
    OpenAI = None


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
    # Thread-safe lock for concurrent LLM calls; excluded from comparison/repr
    _lock: threading.Lock = field(default_factory=threading.Lock, compare=False, repr=False)

    def __post_init__(self) -> None:
        self.api_key = self.api_key or os.getenv("DEEPSEEK_API_KEY")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout) if (self.api_key and OpenAI) else None

    def build_prompt(self, agent: YouthAgent, context: dict[str, Any]) -> str:
        return (
            "你是社会模拟中的青年个体主观评估器。不要直接决定是否结婚/生育，只输出主观评价。仅返回JSON对象。\n"
            f"画像: sex={agent.sex.value}, age={context['age']:.1f}, edu={agent.education.value}, income={agent.income:.0f}, ai_exposure={agent.ai_exposure:.2f}, relation={agent.relationship_status.value}, children={agent.num_children}.\n"
            f"机制: employment_stability_pressure={agent.employment_stability_pressure:.2f}, career_expectation_uncertainty={agent.career_expectation_uncertainty:.2f}, relationship_time_compression={agent.relationship_time_compression:.2f}.\n"
            "返回schema字段，数值都在0到1。"
        )

    def parse_response(self, content: str) -> dict[str, Any]:
        data = json.loads(content)
        required = {
            "belief_adjustments",
            "marriage_value_score",
            "fertility_value_score",
            "marry_willingness",
            "birth_willingness",
            "fertility_intention",
            "suggested_intention",
            "confidence",
            "reason",
        }
        if not required.issubset(data.keys()):
            raise ValueError("missing fields")
        if data["suggested_intention"] not in INTENTIONS:
            raise ValueError("invalid intention")
        for k in ["marriage_value_score", "fertility_value_score", "marry_willingness", "birth_willingness", "fertility_intention", "confidence"]:
            data[k] = clamp01(data[k])
        for bk, bv in data["belief_adjustments"].items():
            data["belief_adjustments"][bk] = clamp01(bv)
        return data

    def fallback_decision(self, agent: YouthAgent) -> dict[str, Any]:
        with self._lock:
            self.fallback_count += 1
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

    def call(self, agent: YouthAgent, context: dict[str, Any], tick: int) -> dict[str, Any]:
        key_payload = {
            "a": agent.id,
            "tbin": tick // max(1, self.refresh_interval),
            "i": agent.current_intention,
            "m1": round(agent.employment_stability_pressure, 2),
            "m2": round(agent.career_expectation_uncertainty, 2),
            "m3": round(agent.relationship_time_compression, 2),
        }
        cache_key = stable_hash(key_payload)

        # Fast cache check — if hit, return immediately without API call
        with self._lock:
            if cache_key in self.cache:
                self.cache_hit_count += 1
                return self.cache[cache_key][1]

        if not self.client:
            decision = self.fallback_decision(agent)
            with self._lock:
                self.cache[cache_key] = (tick, decision)
            return decision

        prompt = self.build_prompt(agent, context)
        for attempt in range(3):
            try:
                with self._lock:
                    self.call_count += 1
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    messages=[{"role": "system", "content": "Output strict JSON only."}, {"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content or "{}"
                parsed = self.parse_response(content)
                with self._lock:
                    self.success_count += 1
                    self.cache[cache_key] = (tick, parsed)
                return parsed
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM call failed, retrying: %s", exc)
                if attempt < 2:
                    time.sleep(0.5)

        decision = self.fallback_decision(agent)
        with self._lock:
            self.cache[cache_key] = (tick, decision)
        return decision

    @property
    def success_rate(self) -> float:
        return self.success_count / self.call_count if self.call_count else 0.0
