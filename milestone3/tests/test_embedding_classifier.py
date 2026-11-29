"""Deterministic classifier unit tests; no external model download required."""
import json

import numpy as np
import pytest

from milestone3.preprocessing.embedding_classifier import EmbeddingClassifier, load_examples
from milestone3.preprocessing.entity_catalog import EntityCatalog
from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.schemas import ClassificationMethod, ClassificationStatus
from milestone3.preprocessing.text_normalizer import normalize_text

LABELS = tuple(Intent)


def vector(intent):
    result = np.zeros(len(LABELS) + 1)
    result[LABELS.index(intent)] = 1
    return result


class FakeEncoder:
    def __init__(self):
        self.calls = []
        self.vectors = {normalize_text(p): vector(intent) * 3 for intent, phrases in load_examples().items() for p in phrases}

    def encode(self, texts, **kwargs):
        self.calls.append(texts)
        return np.array([self.vectors[t] for t in texts])


@pytest.fixture(scope='module')
def catalog():
    return EntityCatalog()


@pytest.fixture
def setup(catalog):
    encoder = FakeEncoder()
    classifier = EmbeddingClassifier(catalog, encoder=encoder)
    return classifier, encoder


def test_reference_set():
    examples = load_examples()
    assert set(examples) == set(Intent)
    assert all(len(phrases) == 6 for phrases in examples.values())
    assert len({normalize_text(p) for phrases in examples.values() for p in phrases}) == 72


@pytest.mark.parametrize('intent', [i for i in Intent if i != Intent.OUT_OF_SCOPE])
def test_semantic_route(setup, intent):
    classifier, encoder = setup
    encoder.vectors['a distinct test phrase'] = vector(intent) * 5
    result = classifier.classify('A distinct test phrase')
    assert result.intent == intent
    assert result.status == ClassificationStatus.CLASSIFIED
    assert result.method == ClassificationMethod.EMBEDDING
    assert result.best_score == pytest.approx(1.0)
    assert result.margin == pytest.approx(1.0)
    assert len(result.scores) == 12


def test_reference_embeddings_cached(setup):
    classifier, encoder = setup
    encoder.vectors['a new query'] = vector(Intent.RACE_PODIUM)
    classifier.classify('a new query')
    classifier.classify('a new query')
    assert [len(batch) for batch in encoder.calls] == [72, 1, 1]


def test_low_similarity_abstains(setup):
    classifier, encoder = setup
    v = np.zeros(len(LABELS) + 1)
    v[-1] = 1
    encoder.vectors['some vague wording'] = v
    result = classifier.classify('some vague wording')
    assert result.status == ClassificationStatus.UNCERTAIN
    assert result.intent is None
    assert 'below' in result.reason


def test_close_labels_abstain(setup):
    classifier, encoder = setup
    encoder.vectors['some vague wording'] = vector(Intent.RACE_PODIUM) + .99 * vector(Intent.PODIUM_PREDICTION)
    result = classifier.classify('some vague wording')
    assert result.status == ClassificationStatus.UNCERTAIN
    assert result.best_score > .55
    assert result.margin < .08


def test_out_of_scope_similarity_is_not_refusal(setup):
    classifier, encoder = setup
    encoder.vectors['some vague wording'] = vector(Intent.OUT_OF_SCOPE)
    result = classifier.classify('some vague wording')
    assert result.status == ClassificationStatus.UNCERTAIN
    assert result.intent is None
    assert result.best_score == pytest.approx(1)


def test_explicit_scope_guard(setup):
    classifier, encoder = setup
    result = classifier.classify('What is the capital of Egypt?')
    assert result.intent == Intent.OUT_OF_SCOPE
    assert result.status == ClassificationStatus.CLASSIFIED
    assert len(encoder.calls) == 1


@pytest.mark.parametrize('question', ['And in 2020?', 'What about Norris?', '2021?'])
def test_follow_up_guard(setup, question):
    classifier, encoder = setup
    result = classifier.classify(question)
    assert result.status == ClassificationStatus.FOLLOW_UP
    assert result.intent is None
    assert len(encoder.calls) == 1


def test_empty_input(setup):
    classifier, encoder = setup
    assert classifier.classify('  ').status == ClassificationStatus.UNCERTAIN
    assert len(encoder.calls) == 1


@pytest.mark.parametrize('kwargs', [{'min_score': -1}, {'min_score': 2}, {'min_margin': -1}, {'min_margin': 3}])
def test_invalid_thresholds(catalog, kwargs):
    with pytest.raises(ValueError):
        EmbeddingClassifier(catalog, encoder=FakeEncoder(), **kwargs)


def test_missing_labels(tmp_path):
    path = tmp_path / 'examples.json'
    path.write_text('{}')
    with pytest.raises(ValueError):
        load_examples(path)


def test_duplicate_examples(tmp_path):
    examples = {i.value: list(p) for i, p in load_examples().items()}
    examples[LABELS[0].value].append(examples[LABELS[1].value][0])
    path = tmp_path / 'examples.json'
    path.write_text(json.dumps(examples))
    with pytest.raises(ValueError):
        load_examples(path)


def test_zero_vector(setup):
    classifier, encoder = setup
    encoder.vectors['some vague wording'] = np.zeros(len(LABELS) + 1)
    with pytest.raises(ValueError, match='norms'):
        classifier.classify('some vague wording')
