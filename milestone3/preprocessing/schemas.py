"""Shared data contracts for Milestone 3 input preprocessing.

These objects carry data between the classifiers, entity extractor and
integration layer. They do not perform classification or manage session state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import TypeAlias

from .intents import Intent


class ClassificationMethod(str, Enum):
    RULE_BASED = "RULE_BASED"
    EMBEDDING = "EMBEDDING"


class ClassificationStatus(str, Enum):
    CLASSIFIED = "CLASSIFIED"
    UNCERTAIN = "UNCERTAIN"
    FOLLOW_UP = "FOLLOW_UP"


class ProcessingStatus(str, Enum):
    READY = "READY"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    PREDICTION = "PREDICTION"


class EntityType(str, Enum):
    DRIVER = "driver"
    CONSTRUCTOR = "constructor"
    CIRCUIT = "circuit"
    RACE = "race"


class EntityIssueType(str, Enum):
    MISSING = "MISSING"
    AMBIGUOUS = "AMBIGUOUS"
    UNRECOGNIZED = "UNRECOGNIZED"
    INVALID = "INVALID"


@dataclass(frozen=True)
class EntityRef:
    """Canonical entity linked to its ID in the Milestone 2 data."""

    type: EntityType
    id: int
    name: str


# Keys match the intent registry (driver, second_driver, race, season, etc.).
# Strings can represent an unresolved race name until its year is known.
# None represents an explicitly unbounded temporal endpoint, not a missing key.
EntityValue: TypeAlias = EntityRef | int | str | None
FeatureValue: TypeAlias = int | float


@dataclass(frozen=True)
class EntityIssue:
    slot: str
    type: EntityIssueType
    mention: str | None = None
    candidates: tuple[EntityRef, ...] = ()
    message: str = ""


@dataclass(frozen=True)
class ClassificationResult:
    method: ClassificationMethod
    status: ClassificationStatus
    intent: Intent | None = None
    best_score: float | None = None
    second_best_score: float | None = None
    scores: dict[Intent, float] = field(default_factory=dict)
    reason: str = ""

    @property
    def margin(self) -> float | None:
        if self.best_score is None or self.second_best_score is None:
            return None
        return self.best_score - self.second_best_score

    def to_dict(self) -> dict:
        result = asdict(self)
        result["margin"] = self.margin
        return result


@dataclass(frozen=True)
class EntityExtractionResult:
    """Only information explicitly mentioned in the current message.

    Required-slot validation after cache merging is a separate step.
    """

    entities: dict[str, EntityValue] = field(default_factory=dict)
    issues: tuple[EntityIssue, ...] = ()
    prediction_features: dict[str, FeatureValue] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PreprocessingResult:
    """Final routing contract, after applicable context has been resolved."""

    status: ProcessingStatus
    intent: Intent | None = None
    entities: dict[str, EntityValue] = field(default_factory=dict)
    issues: tuple[EntityIssue, ...] = ()
    clarification: str | None = None
    classification: ClassificationResult | None = None
    prediction_features: dict[str, FeatureValue] = field(default_factory=dict)

    def to_dict(self) -> dict:
        result = asdict(self)
        if self.classification is not None:
            result["classification"] = self.classification.to_dict()
        return result
