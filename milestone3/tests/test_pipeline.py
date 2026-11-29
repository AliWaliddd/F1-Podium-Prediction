"""End-to-end preprocessing regression tests, without Neo4j or external APIs."""
import json
from copy import deepcopy

import pytest

from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.pipeline import PreprocessingPipeline
from milestone3.preprocessing.schemas import (
    ClassificationMethod, ClassificationResult, ClassificationStatus,
    EntityIssueType, ProcessingStatus,
)


@pytest.fixture(scope='module')
def pipeline():
    return PreprocessingPipeline()


def follow(pipeline, message, previous):
    return pipeline.process(message, cached_intent=previous.intent,
                            cached_entities=previous.entities)


@pytest.mark.parametrize('question,intent', [
    ('How many points did Alonso score in 2012?', Intent.DRIVER_SEASON_PERFORMANCE),
    ('How many podiums did Leclerc get in 2022?', Intent.DRIVER_SEASON_PODIUMS),
    ('How many wins did Vettel have at Monza before 2020?', Intent.DRIVER_CIRCUIT_WINS),
    ('How reliable was Mercedes between 2014 and 2021?', Intent.CONSTRUCTOR_RELIABILITY),
    ('Who finished ahead more often, Norris or Ricciardo at McLaren?', Intent.TEAMMATE_COMPARISON),
    ('Who won the 2024 Miami GP?', Intent.RACE_PODIUM),
    ('How many pole positions did Leclerc get in 2022?', Intent.DRIVER_POLE_POSITIONS),
    ('Who gained the most positions from the grid at the 2021 Italian GP?', Intent.GRID_POSITION_GAINS),
    ('What was the fastest pit stop at the 2023 Qatar GP?', Intent.FASTEST_PIT_STOP),
    ('Which drivers competed in 2007?', Intent.SEASON_DRIVERS),
])
def test_all_retrieval_routes(pipeline, question, intent):
    result = pipeline.process(question)
    assert result.status == ProcessingStatus.READY
    assert result.intent == intent
    assert not result.issues and result.clarification is None
    assert result.classification.status == ClassificationStatus.CLASSIFIED
    assert json.loads(json.dumps(result.to_dict()))['intent'] == intent.value


def test_prediction_route_and_explicit_features(pipeline):
    result = pipeline.process('Predict Norris at the 2024 Miami GP with grid 3.')
    assert result.status == ProcessingStatus.PREDICTION
    assert result.entities['driver'].id == 846
    assert result.entities['race'].id == 1126
    assert result.prediction_features == {'grid_position': 3}


def test_refusal_does_not_mutate_context(pipeline):
    first = pipeline.process('How many podiums did Leclerc get in 2022?')
    original = deepcopy(first.entities)
    result = follow(pipeline, 'What is the capital of Egypt?', first)
    assert result.status == ProcessingStatus.OUT_OF_SCOPE
    assert result.intent == Intent.OUT_OF_SCOPE
    assert not result.entities and not result.issues
    assert first.entities == original


@pytest.mark.parametrize('message', ['', 'Tell me something interesting.', 'And in 2020?'])
def test_uncertainty_without_context(pipeline, message):
    result = pipeline.process(message)
    assert result.status == ProcessingStatus.NEEDS_CLARIFICATION
    assert result.intent is None and result.clarification


def test_missing_required_slot(pipeline):
    result = pipeline.process('How many podiums did Leclerc get?')
    assert result.status == ProcessingStatus.NEEDS_CLARIFICATION
    assert [(i.slot, i.type) for i in result.issues] == [('season', EntityIssueType.MISSING)]
    assert result.entities['driver'].id == 844


def test_ambiguity_and_typo_do_not_inherit_driver(pipeline):
    first = pipeline.process('How many podiums did Leclerc get in 2022?')
    for name, kind in [('Schumacher', EntityIssueType.AMBIGUOUS), ('Leclarc', EntityIssueType.UNRECOGNIZED)]:
        result = follow(pipeline, f'How many podiums did {name} get in 2022?', first)
        assert result.status == ProcessingStatus.NEEDS_CLARIFICATION
        assert 'driver' not in result.entities
        assert any(i.type == kind and i.candidates for i in result.issues)
    assert first.entities['driver'].id == 844


def test_followup_sequence(pipeline):
    first = pipeline.process('How many podiums did Leclerc get in 2022?')
    second = follow(pipeline, 'And in 2020?', first)
    third = follow(pipeline, 'What about Norris?', second)
    assert second.status == third.status == ProcessingStatus.READY
    assert second.intent == third.intent == first.intent
    assert second.entities['driver'].id == 844
    assert third.entities['driver'].id == 846
    assert second.entities['season'] == third.entities['season'] == 2020
    assert first.entities['season'] == 2022
    assert first.classification.status == ClassificationStatus.CLASSIFIED
    assert third.classification.status == ClassificationStatus.FOLLOW_UP


def test_new_intent_with_pronoun_reuses_driver(pipeline):
    first = pipeline.process('How many podiums did Leclerc get in 2022?')
    second = follow(pipeline, 'How many points did he score in 2019?', first)
    assert second.status == ProcessingStatus.READY
    assert second.intent == Intent.DRIVER_SEASON_PERFORMANCE
    assert second.entities['driver'].id == 844 and second.entities['season'] == 2019


def test_unrelated_new_intent_does_not_inherit_year(pipeline):
    first = pipeline.process('How many podiums did Leclerc get in 2022?')
    second = follow(pipeline, 'Who won the Miami GP?', first)
    assert second.status == ProcessingStatus.NEEDS_CLARIFICATION
    assert second.intent == Intent.RACE_PODIUM
    assert 'driver' not in second.entities and 'season' not in second.entities


def test_race_year_followup_resolves_new_id(pipeline):
    first = pipeline.process('Who won the 2024 Miami GP?')
    second = follow(pipeline, '2023?', first)
    assert second.status == ProcessingStatus.READY
    assert second.entities['season'] == 2023
    assert second.entities['race'].id == 1102
    assert first.entities['race'].id == 1126


def test_race_year_followup_without_matching_edition(pipeline):
    first = pipeline.process('Who won the 2024 Miami GP?')
    second = follow(pipeline, '2019?', first)
    assert second.status == ProcessingStatus.NEEDS_CLARIFICATION
    assert 'race' not in second.entities


def test_pending_missing_year_can_be_supplied(pipeline):
    first = pipeline.process('Who won the Miami GP?')
    second = follow(pipeline, '2024?', first)
    assert second.status == ProcessingStatus.READY
    assert second.entities['race'].id == 1126


def test_pending_ambiguous_driver_can_be_resolved(pipeline):
    first = pipeline.process('How many podiums did Schumacher get in 2002?')
    second = follow(pipeline, 'Michael Schumacher', first)
    assert second.status == ProcessingStatus.READY
    assert second.entities['driver'].id == 30 and second.entities['season'] == 2002


def test_single_driver_update_in_teammate_comparison_requires_clarification(pipeline):
    first = pipeline.process('Who finished ahead more often, Norris or Ricciardo at McLaren?')
    second = follow(pipeline, 'What about Leclerc?', first)
    assert second.status == ProcessingStatus.NEEDS_CLARIFICATION
    assert 'Which two drivers' in second.clarification


def test_incompatible_slot_only_followup(pipeline):
    first = pipeline.process('How many podiums did Leclerc get in 2022?')
    second = follow(pipeline, 'And at Silverstone?', first)
    assert second.status == ProcessingStatus.NEEDS_CLARIFICATION


def test_uncertain_classifier_never_defaults_to_cache(pipeline):
    first = pipeline.process('How many podiums did Leclerc get in 2022?')
    second = follow(pipeline, 'Tell me something interesting.', first)
    assert second.status == ProcessingStatus.NEEDS_CLARIFICATION
    assert second.intent is None


def test_open_ended_range_is_preserved(pipeline):
    first = pipeline.process('How reliable was Mercedes before 2020?')
    second = follow(pipeline, 'What about Ferrari?', first)
    assert second.status == ProcessingStatus.READY
    assert second.entities['start_year'] is None and second.entities['end_year'] == 2019
    assert second.entities['constructor'].id == 6


def test_classifier_injection_preserves_neural_scores(pipeline):
    class Stub:
        def classify(self, message):
            return ClassificationResult(ClassificationMethod.EMBEDDING,
                ClassificationStatus.CLASSIFIED, Intent.DRIVER_SEASON_PODIUMS,
                best_score=0.9, second_best_score=0.6)
    p = PreprocessingPipeline(pipeline.catalog, classifier=Stub())
    result = p.process('How many podiums did Leclerc get in 2022?')
    assert result.status == ProcessingStatus.READY
    assert result.classification.method == ClassificationMethod.EMBEDDING
    assert result.to_dict()['classification']['margin'] == pytest.approx(0.3)


def test_pipeline_does_not_keep_internal_session(pipeline):
    pipeline.process('How many podiums did Leclerc get in 2022?')
    result = pipeline.process('And in 2020?')
    assert result.status == ProcessingStatus.NEEDS_CLARIFICATION
    assert result.intent is None
