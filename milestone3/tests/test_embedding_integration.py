"""Opt-in smoke tests with the actual MiniLM model (first run may download it).

Run from the repository root:
    RUN_MINILM_TESTS=1 python -m pytest milestone3/tests/test_embedding_integration.py -v -s

These are integration checks, not the held-out classifier accuracy evaluation.
"""
import math
import os

import pytest

from milestone3.preprocessing.embedding_classifier import EmbeddingClassifier
from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.schemas import ClassificationMethod, ClassificationStatus


pytestmark = pytest.mark.skipif(
    os.environ.get('RUN_MINILM_TESTS') != '1',
    reason='Opt in with RUN_MINILM_TESTS=1 to load the real model.',
)


@pytest.fixture(scope='module')
def classifier():
    return EmbeddingClassifier(device='cpu')


@pytest.mark.parametrize('question, expected', [
    ('How many podiums did Leclerc get in 2022?', Intent.DRIVER_SEASON_PODIUMS),
    ('Who won the 2023 Bahrain Grand Prix?', Intent.RACE_PODIUM),
    ('Predict Norris at the 2024 Miami GP.', Intent.PODIUM_PREDICTION),
])
def test_real_semantic_inference(classifier, question, expected):
    result = classifier.classify(question)
    print(f'\nQuestion: {question}\nExpected: {expected.value}\n'
          f'Intent: {result.intent}\nStatus: {result.status.value}\n'
          f'Similarity: {result.best_score}\nMargin: {result.margin}\nReason: {result.reason}')
    assert result.method == ClassificationMethod.EMBEDDING
    assert set(result.scores) == set(Intent)
    assert all(math.isfinite(score) and -1 <= score <= 1 for score in result.scores.values())
    ranked = sorted(result.scores.values(), reverse=True)
    assert result.best_score == pytest.approx(ranked[0])
    assert result.second_best_score == pytest.approx(ranked[1])
    assert result.margin == pytest.approx(ranked[0] - ranked[1])
    # Provisional thresholds may legitimately lead to abstention. A confident
    # incorrect route is a failure, not a successful smoke test.
    if result.status == ClassificationStatus.CLASSIFIED:
        assert result.intent == expected
        assert result.best_score >= classifier.min_score
        assert result.margin >= classifier.min_margin
    else:
        assert result.status == ClassificationStatus.UNCERTAIN
        assert result.intent is None


def test_real_reference_embeddings(classifier):
    # A reference phrase must have cosine similarity near one with itself.
    intent = Intent.DRIVER_SEASON_PODIUMS
    result = classifier.classify(classifier.examples[intent][0])
    assert result.scores[intent] == pytest.approx(1.0, abs=1e-5)
    assert result.best_score == pytest.approx(1.0, abs=1e-5)


def test_explicit_out_of_scope(classifier):
    result = classifier.classify('What is the capital of Egypt?')
    assert result.status == ClassificationStatus.CLASSIFIED
    assert result.intent == Intent.OUT_OF_SCOPE


def test_follow_up(classifier):
    result = classifier.classify('And in 2020?')
    assert result.status == ClassificationStatus.FOLLOW_UP
    assert result.intent is None
