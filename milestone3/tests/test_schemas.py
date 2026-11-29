"""Tests for the shared preprocessing contracts."""
import json

import pytest

from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.schemas import (
    ClassificationMethod,
    ClassificationResult,
    ClassificationStatus,
    EntityExtractionResult,
    EntityIssue,
    EntityIssueType,
    EntityRef,
    EntityType,
    PreprocessingResult,
    ProcessingStatus,
)


def test_classification_scores_and_margin():
    result = ClassificationResult(
        method=ClassificationMethod.EMBEDDING,
        status=ClassificationStatus.CLASSIFIED,
        intent=Intent.DRIVER_SEASON_PODIUMS,
        best_score=0.8,
        second_best_score=0.6,
        scores={Intent.DRIVER_SEASON_PODIUMS: 0.8},
    )
    assert result.margin == pytest.approx(0.2)
    assert json.loads(json.dumps(result.to_dict()))["intent"] == "DRIVER_SEASON_PODIUMS"


@pytest.mark.parametrize("status", [ClassificationStatus.UNCERTAIN, ClassificationStatus.FOLLOW_UP])
def test_unclassified_is_not_out_of_scope(status):
    result = ClassificationResult(ClassificationMethod.RULE_BASED, status)
    assert result.intent is None
    assert result.margin is None


def test_entity_extraction_uses_independent_defaults():
    first = EntityExtractionResult()
    second = EntityExtractionResult()
    first.entities["season"] = 2022
    assert second.entities == {}
    assert second.prediction_features == {}


def test_ready_result_serializes_canonical_entity():
    result = PreprocessingResult(
        status=ProcessingStatus.READY,
        intent=Intent.DRIVER_SEASON_PODIUMS,
        entities={"driver": EntityRef(EntityType.DRIVER, 844, "Charles Leclerc"), "season": 2022},
    )
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["status"] == "READY"
    assert payload["entities"]["driver"] == {"type": "driver", "id": 844, "name": "Charles Leclerc"}
    assert payload["entities"]["season"] == 2022


def test_ambiguous_driver_keeps_candidates():
    issue = EntityIssue(
        slot="driver", type=EntityIssueType.AMBIGUOUS, mention="Schumacher",
        candidates=(EntityRef(EntityType.DRIVER, 30, "Michael Schumacher"), EntityRef(EntityType.DRIVER, 23, "Ralf Schumacher")),
    )
    result = PreprocessingResult(
        status=ProcessingStatus.NEEDS_CLARIFICATION,
        intent=Intent.DRIVER_SEASON_PODIUMS,
        entities={"season": 2002}, issues=(issue,), clarification="Which Schumacher do you mean?",
    )
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["issues"][0]["type"] == "AMBIGUOUS"
    assert len(payload["issues"][0]["candidates"]) == 2
    assert "driver" not in payload["entities"]


def test_prediction_features_and_unbounded_year():
    extraction = EntityExtractionResult(entities={"start_year": None, "end_year": 2019}, prediction_features={"grid": 3})
    payload = json.loads(json.dumps(extraction.to_dict()))
    assert payload["entities"]["start_year"] is None
    assert payload["prediction_features"] == {"grid": 3}


def test_nested_classification_contains_margin():
    classification = ClassificationResult(ClassificationMethod.EMBEDDING, ClassificationStatus.CLASSIFIED, Intent.OUT_OF_SCOPE, 0.9, 0.5)
    result = PreprocessingResult(ProcessingStatus.OUT_OF_SCOPE, Intent.OUT_OF_SCOPE, classification=classification)
    assert result.to_dict()["classification"]["margin"] == pytest.approx(0.4)
