"""Production preprocessing entry point, separate from frozen experiment code.

The hybrid configuration is the one evaluated on the final holdout. The
additional explicit scope guard is a post-evaluation change, not part of those
reported metrics. Session state and user-facing refusal text belong to Member 4.
"""
from __future__ import annotations

import re
from pathlib import Path

from .entity_catalog import EntityCatalog
from .intents import Intent
from .optimized_classifier import (
    HybridClassifier, ImprovedEmbeddingClassifier, ImprovedRuleClassifier,
)
from .pipeline import Classifier, PreprocessingPipeline
from .schemas import ClassificationMethod, ClassificationResult, ClassificationStatus
from .text_normalizer import normalize_text
from .semantic_guards import unsupported_prediction

MIN_SCORE = 0.65
MIN_MARGIN = 0.12
MASKED = False

# Positive evidence of unsupported information. Never use a low embedding
# similarity or the absence of an entity as proof of out-of-scope intent.
_SCOPE_PATTERNS = tuple((re.compile(pattern), reason) for pattern, reason in (
    (r'\b(?:merchandise|team (?:jacket|shirt|cap|hoodie)s?|souvenirs?|replica helmet)\b', 'Merchandise information is unavailable.'),
    (r'\b(?:tyre|tire) (?:strategy|choice|selection|wear|degradation)\b|\b(?:which|what) compound\b|\bcompound\b.{0,80}\bstint\b|\b(?:soft|medium|hard) (?:tyres?|tires?)\b', 'Tyre compounds and stint strategy are not in the supported data.'),
    (r'\b(?:team radio|radio (?:message|conversation|communication|transcript|recording|chatter)s?)\b|\bwhat did\b.{0,100}\b(?:race engineer|team radio)\b.{0,40}\b(?:say|tell)\b', 'Radio transcripts are unavailable.'),
    (r'\b(?:cost cap|development budget|team budget|financial statements?|operating costs?)\b|\b(?:spend|spent|spending|cost|costs)\b.{0,100}\b(?:engine development|car development|development programme|development program)\b', 'Team financial and development spending data are unavailable.'),
    (r'\b(?:homework|medical diagnosis|symptoms of|chemical formula|distance (?:to|from) the moon|boiling point of|square root of|capital cities|how to install|film recommendations|movie plot|song lyrics|lyrics to a song)\b', 'Question is outside the supported Formula 1 domain.'),
    (r'\b(?:phases of the moon|moon (?:has|have) phases|lunar phases|solar eclipse|photosynthesis|periodic table)\b', 'Question is outside the Formula 1 domain.'),
))


def unsupported_topic(message: str) -> str | None:
    prediction = unsupported_prediction(message)
    if prediction:
        return prediction
    text = normalize_text(message)
    return next((reason for pattern, reason in _SCOPE_PATTERNS if pattern.search(text)), None)


class DeploymentClassifier:
    """Explicit scope check followed by the unchanged evaluated hybrid."""

    def __init__(self, hybrid: Classifier):
        self.hybrid = hybrid

    def classify(self, message: str) -> ClassificationResult:
        reason = unsupported_topic(message)
        if reason is not None:
            return ClassificationResult(
                method=ClassificationMethod.RULE_BASED,
                status=ClassificationStatus.CLASSIFIED,
                intent=Intent.OUT_OF_SCOPE,
                reason='Deployment scope guard: ' + reason,
            )
        return self.hybrid.classify(message)


def create_deployed_pipeline(*, data_dir: str | Path | None = None,
                             encoder=None) -> PreprocessingPipeline:
    """Create once per application process; reuse for each turn.

    Optional encoder injection supports offline testing. Default inference
    uses the original MiniLM model on CPU. No session cache is stored here.
    """
    catalog = EntityCatalog(data_dir)
    neural = ImprovedEmbeddingClassifier(
        catalog, masked=MASKED, min_score=MIN_SCORE,
        min_margin=MIN_MARGIN, device='cpu', encoder=encoder,
    )
    hybrid = HybridClassifier(ImprovedRuleClassifier(catalog), neural)
    return PreprocessingPipeline(catalog=catalog, classifier=DeploymentClassifier(hybrid))
