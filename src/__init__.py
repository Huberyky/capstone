"""ABM-BDI-LLM marriage/fertility simulation package."""

from .config import ModelConfig, ScenarioConfig, default_scenarios
from .model import MarriageFertilityABM

__all__ = ["ModelConfig", "ScenarioConfig", "default_scenarios", "MarriageFertilityABM"]
