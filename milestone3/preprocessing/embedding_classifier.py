"""Local semantic intent classification with confidence-based abstention."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .entity_catalog import EntityCatalog
from .intents import Intent
from .rule_classifier import RuleBasedClassifier, explicit_out_of_scope
from .schemas import ClassificationMethod, ClassificationResult, ClassificationStatus
from .text_normalizer import normalize_text

DEFAULT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
DEFAULT_EXAMPLES = Path(__file__).resolve().parents[1] / 'evaluation' / 'intent_examples.json'


def load_examples(path: str | Path = DEFAULT_EXAMPLES) -> dict[Intent, tuple[str, ...]]:
    with Path(path).open(encoding='utf-8') as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict) or set(raw) != {intent.value for intent in Intent}:
        raise ValueError('Reference examples must cover exactly the registered intents.')
    examples = {}
    seen = set()
    for intent in Intent:
        phrases = raw[intent.value]
        if not isinstance(phrases, list) or not phrases or any(not isinstance(p, str) or not normalize_text(p) for p in phrases):
            raise ValueError(f'Invalid examples for {intent.value}.')
        keys = [normalize_text(p) for p in phrases]
        if len(set(keys)) != len(keys) or seen.intersection(keys):
            raise ValueError('Reference examples must not be duplicated.')
        seen.update(keys)
        examples[intent] = tuple(phrases)
    return examples


class EmbeddingClassifier:
    """Maximum example cosine similarity per label; thresholds are provisional.

    The shared explicit scope and slot-only follow-up guards do not call the
    rule-based intent classifier. Other intent decisions use embeddings alone.
    Inject an encoder for deterministic unit tests without downloading a model.
    """

    def __init__(self, catalog: EntityCatalog | None = None, *,
                 model_name: str = DEFAULT_MODEL, device: str = 'cpu',
                 min_score: float = 0.55, min_margin: float = 0.08,
                 examples_path: str | Path = DEFAULT_EXAMPLES, encoder=None):
        if not (0 <= min_score <= 1 and 0 <= min_margin <= 2):
            raise ValueError('min_score must be in [0, 1] and min_margin in [0, 2].')
        self.min_score = min_score
        self.min_margin = min_margin
        self.model_name = model_name
        self.examples = load_examples(examples_path)
        self._guards = RuleBasedClassifier(catalog)
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(model_name, device=device)
        self._encoder = encoder
        self._labels = tuple(intent for intent, phrases in self.examples.items() for _ in phrases)
        texts = [normalize_text(p) for phrases in self.examples.values() for p in phrases]
        self._reference = self._encode(texts)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.asarray(self._encoder.encode(list(texts), convert_to_numpy=True, show_progress_bar=False), dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not np.isfinite(vectors).all():
            raise ValueError('Encoder returned invalid embeddings.')
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0) or not np.isfinite(norms).all():
            raise ValueError('Encoder returned invalid embedding norms.')
        return vectors / norms

    def classify(self, message: str) -> ClassificationResult:
        text = normalize_text(message)
        def result(status, intent=None, reason='', **kwargs):
            return ClassificationResult(method=ClassificationMethod.EMBEDDING,
                                        status=status, intent=intent, reason=reason, **kwargs)
        if not text:
            return result(ClassificationStatus.UNCERTAIN, reason='Empty question.')
        refusal = explicit_out_of_scope(text)
        if refusal:
            return result(ClassificationStatus.CLASSIFIED, Intent.OUT_OF_SCOPE, refusal)
        if self._guards.is_follow_up(text):
            return result(ClassificationStatus.FOLLOW_UP, reason='Slot-only follow-up; use cached intent if available.')
        query = self._encode([text])[0]
        similarities = np.clip(self._reference @ query, -1.0, 1.0)
        scores = {intent: -1.0 for intent in Intent}
        for intent, similarity in zip(self._labels, similarities):
            scores[intent] = max(scores[intent], float(similarity))
        ranked = sorted(scores, key=lambda i: scores[i], reverse=True)
        best, second = ranked[:2]
        details = dict(best_score=scores[best], second_best_score=scores[second], scores=scores)
        if best == Intent.OUT_OF_SCOPE:
            return result(ClassificationStatus.UNCERTAIN, reason='Similarity alone cannot establish out-of-scope intent; ask for clarification.', **details)
        if scores[best] < self.min_score:
            return result(ClassificationStatus.UNCERTAIN, reason='Best similarity below minimum score.', **details)
        if scores[best] - scores[second] <= 1e-12 or scores[best] - scores[second] < self.min_margin:
            return result(ClassificationStatus.UNCERTAIN, reason='Best and second-best intents too close.', **details)
        return result(ClassificationStatus.CLASSIFIED, best, 'Highest example cosine similarity passed both thresholds.', **details)
