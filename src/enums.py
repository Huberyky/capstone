"""Enums/constants for simulation states."""

from __future__ import annotations

from enum import Enum


class Sex(str, Enum):
    MALE = "male"
    FEMALE = "female"


class Education(str, Enum):
    LOW = "low"
    MID = "mid"
    HIGH = "high"


class RelationshipStatus(str, Enum):
    SINGLE = "single"
    DATING = "dating"
    MARRIED = "married"
    DIVORCED = "divorced"
    WIDOWED = "widowed"


INTENTIONS = {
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
