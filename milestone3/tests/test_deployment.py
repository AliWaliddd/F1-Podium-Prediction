"""Regression checks for the post-holdout deployment guard and factory."""
import numpy as np
import pytest

from milestone3.preprocessing.deployment import (
    DeploymentClassifier, create_deployed_pipeline, unsupported_topic,
    MIN_SCORE, MIN_MARGIN, MASKED,
)
from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.schemas import (
    ClassificationMethod, ClassificationResult, ClassificationStatus, ProcessingStatus,
)


@pytest.mark.parametrize('question', [
    'Can I order a Ferrari team hoodie?',
    'What tyre strategy did Alonso use at Spa?',
    'Which compound was fitted to the car in its final stint?',
    'Read me the team radio transcript from the race.',
    'What was the development budget of Mercedes?',
    'How does a solar eclipse occur?',
])
def test_explicit_unsupported_topics(question):
    class NeverCalled:
        def classify(self, message):
            raise AssertionError('Explicit refusal must not fall through to MiniLM.')
    result = DeploymentClassifier(NeverCalled()).classify(question)
    assert result.intent == Intent.OUT_OF_SCOPE
    assert result.status == ClassificationStatus.CLASSIFIED


@pytest.mark.parametrize('question', [
    'Who won the 2024 Miami GP?',
    'How reliable was Ferrari from 2018 to 2020?',
    'What was the fastest pit stop at the 2023 Qatar GP?',
    'And in 2020?',
    'Tell me something interesting.',
])
def test_supported_or_uncertain_questions_not_refused(question):
    assert unsupported_topic(question) is None


def test_uncertainty_preserved():
    expected = ClassificationResult(ClassificationMethod.EMBEDDING,
                                    ClassificationStatus.UNCERTAIN, reason='Low confidence.')
    class Uncertain:
        def classify(self, message):
            return expected
    assert DeploymentClassifier(Uncertain()).classify('Tell me more.') is expected


class DummyEncoder:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 4))


@pytest.fixture(scope='module')
def pipeline():
    return create_deployed_pipeline(encoder=DummyEncoder())


def test_frozen_hybrid_configuration(pipeline):
    neural = pipeline.classifier.hybrid.neural
    assert neural.min_score == MIN_SCORE == 0.65
    assert neural.min_margin == MIN_MARGIN == 0.12
    assert MASKED is False and neural.masker is None


def test_refusal_leaves_context_intact(pipeline):
    first = pipeline.process('How many podiums did Leclerc get in 2022?')
    assert first.status == ProcessingStatus.READY
    before = dict(first.entities)
    result = pipeline.process('Where can I buy a team jacket?',
                              cached_intent=first.intent, cached_entities=first.entities)
    assert result.status == ProcessingStatus.OUT_OF_SCOPE
    assert not result.entities
    assert first.entities == before
    follow = pipeline.process('And in 2020?', cached_intent=first.intent,
                              cached_entities=first.entities)
    assert follow.status == ProcessingStatus.READY
    assert follow.entities['season'] == 2020
    assert follow.entities['driver'].id == 844


def test_prediction_route(pipeline):
    result = pipeline.process('Predict Norris at the 2024 Miami GP with grid 3.')
    assert result.status == ProcessingStatus.PREDICTION
    assert result.prediction_features['grid_position'] == 3
