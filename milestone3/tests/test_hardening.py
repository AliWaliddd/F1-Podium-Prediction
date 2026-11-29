"""Targeted audit regressions, not an independent classifier benchmark."""
import numpy as np
import pytest

from milestone3.preprocessing.deployment import create_deployed_pipeline, unsupported_topic
from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.schemas import ProcessingStatus


class TiedEncoder:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 4))


@pytest.fixture(scope='module')
def pipeline():
    return create_deployed_pipeline(encoder=TiedEncoder())


@pytest.mark.parametrize('question', [
    'How many points did Leclerc score at Monza in 2022?',
    'How many points did Leclerc score at Silverstone in 2022?',
    'How many points did Leclerc score for Ferrari in 2022?',
    'How many points did Leclerc score at Atlantis in 2022?',
    'Who won the 2024 Miami GP at Silverstone?',
    'Who won the 2024 Miami GP at Atlantis?',
])
def test_no_silently_dropped_location_or_team(pipeline, question):
    result = pipeline.process(question)
    assert result.status == ProcessingStatus.NEEDS_CLARIFICATION
    assert any(i.slot == 'scope' for i in result.issues)


def test_circuit_follow_up_retains_driver_and_year(pipeline):
    first = pipeline.process('How many wins did Vettel have at Monza in 2019?')
    second = pipeline.process('What about Silverstone?', cached_intent=first.intent,
                              cached_entities=first.entities)
    assert first.status == second.status == ProcessingStatus.READY
    assert second.entities['circuit'].id == 9
    assert second.entities['driver'] == first.entities['driver']
    assert second.entities['start_year'] == second.entities['end_year'] == 2019
    assert first.entities['circuit'].id == 14


@pytest.mark.parametrize('question', [
    'Predict Norris to win the 2024 Miami GP',
    'Predict the winner of the 2024 Miami GP',
    'What is the exact finishing position predicted for Norris at Miami?',
    'Who will win the 2024 Miami GP?',
    'Will Norris win at Miami in 2024?',
    "Predict Norris's finishing position in the 2024 Miami GP.",
    'Predict Norris finishing first at the 2024 Miami GP.',
    'What is the probability of a win for Norris?',
])
def test_unsupported_prediction_targets(pipeline, question):
    result = pipeline.process(question)
    assert result.status == ProcessingStatus.OUT_OF_SCOPE
    assert result.intent == Intent.OUT_OF_SCOPE


@pytest.mark.parametrize('question,expected', [
    ('Predict Norris at the 2024 Miami GP with grid 3rd.', {'grid_position': 3}),
    ('Before the 2019 Austrian Grand Prix, what would the model predict for Charles Leclerc starting from pole?', {'grid_position': 1}),
    ('If George Russell lines up sixth in the 2023 Spanish GP, can he make the podium?', {'grid_position': 6}),
    ('Predict Norris with qualifying pole and grid 3rd.', {'grid_position': 3, 'qualifying_position': 1}),
    ('Predict Norris with grid P4.', {'grid_position': 4}),
    ('Predict Norris with qualifying position 2nd.', {'qualifying_position': 2}),
])
def test_prediction_positions(pipeline, question, expected):
    result = pipeline.process(question)
    assert result.status == ProcessingStatus.PREDICTION
    assert result.prediction_features == expected
    if 'George Russell' in question:
        assert result.entities['driver'].id == 847
        assert result.entities['race'].id == 1105
        assert 'circuit' not in result.entities


def test_conflicting_ordinal_features(pipeline):
    result = pipeline.process('Predict Norris with grid 3rd and grid 4th.')
    assert result.status == ProcessingStatus.NEEDS_CLARIFICATION
    assert 'grid_position' not in result.prediction_features


@pytest.mark.parametrize('question', [
    'What is the boiling point of water?',
    'What are the symptoms of influenza?',
    'What is the square root of 81?',
    'Show me the lyrics to a song about F1.',
])
def test_explicit_non_f1_topics(pipeline, question):
    assert pipeline.process(question).status == ProcessingStatus.OUT_OF_SCOPE


@pytest.mark.parametrize('question', [
    'Who won the 2024 Miami GP?',
    'How many podiums did Leclerc get in 2022?',
    'How many wins did Vettel have at Monza before 2020?',
    'Who won the 2024 British GP at Silverstone?',
    'Who finished ahead more often, Norris or Ricciardo at McLaren?',
])
def test_supported_questions_not_blocked(pipeline, question):
    assert pipeline.process(question).status == ProcessingStatus.READY


def test_unknown_topic_not_automatically_out_of_scope(pipeline):
    assert unsupported_topic('Tell me something interesting.') is None
    assert pipeline.process('Tell me something interesting.').status == ProcessingStatus.NEEDS_CLARIFICATION


def test_unsupported_circuit_podiums_not_retrieved(pipeline):
    result = pipeline.process('How many podiums did Norris get at Miami in 2024?')
    assert result.status in (ProcessingStatus.OUT_OF_SCOPE, ProcessingStatus.NEEDS_CLARIFICATION)


def test_explicit_model_flags(pipeline):
    result = pipeline.process('Predict Norris with grid_zero_flag 0, qualifying_missing_flag 1, driver_standings_missing_flag 0, constructor_standings_missing_flag 1.')
    assert result.status == ProcessingStatus.PREDICTION
    assert result.prediction_features == {'grid_zero_flag': 0, 'qualifying_missing_flag': 1, 'driver_standings_missing_flag': 0, 'constructor_standings_missing_flag': 1}


def test_polite_historical_question_not_future_prediction():
    from milestone3.preprocessing.semantic_guards import unsupported_prediction
    assert unsupported_prediction('Can you tell me how many times Vettel did win at Monza?') is None
