"""Stateless orchestration of Member 1 preprocessing modules.

Member 4 supplies session context and owns all cache updates and clarification
turns. This module never mutates the supplied context or performs retrieval.
"""
from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Mapping, Protocol

from .entity_catalog import EntityCatalog
from .entity_extractor import EntityExtractor
from .entity_validator import EntityValidator, format_clarification
from .intents import Intent, Route, get_intent_definition
from .rule_classifier import RuleBasedClassifier
from .schemas import (
    ClassificationMethod, ClassificationResult, ClassificationStatus,
    EntityIssue, EntityIssueType, EntityRef, EntityType, EntityValue,
    PreprocessingResult, ProcessingStatus,
)
from .text_normalizer import normalize_text
from .semantic_guards import filter_issues, unsupported_prediction


class Classifier(Protocol):
    def classify(self, message: str) -> ClassificationResult: ...


class PreprocessingPipeline:
    """Reuse loaded catalogue and classifier across requests, without session state."""

    def __init__(self, catalog: EntityCatalog | None = None, *,
                 data_dir: str | Path | None = None,
                 method: ClassificationMethod = ClassificationMethod.RULE_BASED,
                 classifier: Classifier | None = None):
        if catalog is not None and data_dir is not None:
            raise ValueError('Supply either catalog or data_dir, not both.')
        self.catalog = catalog if catalog is not None else EntityCatalog(data_dir)
        self.extractor = EntityExtractor(self.catalog)
        self.validator = EntityValidator(self.catalog)
        if classifier is not None:
            self.classifier = classifier
        elif ClassificationMethod(method) == ClassificationMethod.RULE_BASED:
            self.classifier = RuleBasedClassifier(self.catalog)
        else:
            from .embedding_classifier import EmbeddingClassifier
            self.classifier = EmbeddingClassifier(self.catalog)

    def process(self, message: str, *, cached_intent: Intent | None = None,
                cached_entities: Mapping[str, EntityValue] | None = None) -> PreprocessingResult:
        """Classify, extract, merge explicitly supplied context, validate, route.

        Pass context from a completed or pending turn only when appropriate.
        No cache is retained in this object. Prediction feature values are taken
        only from this message; defaults and form state belong to integration.
        """
        unsupported = unsupported_prediction(message)
        if unsupported:
            classification = ClassificationResult(ClassificationMethod.RULE_BASED,
                ClassificationStatus.CLASSIFIED, Intent.OUT_OF_SCOPE, reason=unsupported)
        else:
            classification = self.classifier.classify(message)
        intent = classification.intent
        follow_up = classification.status == ClassificationStatus.FOLLOW_UP
        if follow_up:
            intent = cached_intent if cached_intent != Intent.OUT_OF_SCOPE else None
        elif classification.status != ClassificationStatus.CLASSIFIED:
            intent = None
        if intent is None:
            return PreprocessingResult(
                status=ProcessingStatus.NEEDS_CLARIFICATION,
                clarification='Please rephrase your question or specify what Formula 1 information you want.',
                classification=classification,
            )
        definition = get_intent_definition(intent)
        if definition.route == Route.REFUSAL:
            return PreprocessingResult(status=ProcessingStatus.OUT_OF_SCOPE,
                                       intent=intent, classification=classification)

        explicit = self.extractor.extract(message, intent)
        explicit = self.validator.annotate_unknown_mentions(message, intent, explicit)
        slots = set(definition.required_entities + definition.optional_entities)
        text = normalize_text(message)
        contextual = bool(re.search(r'^(?:and\b|what about\b|how about\b)|\b(?:he|she|his|her|they|their|that driver|that team|that race|that circuit|same season)\b', text))
        use_context = cached_intent not in (None, Intent.OUT_OF_SCOPE) and (follow_up or intent == cached_intent or contextual)
        previous = {k: v for k, v in (cached_entities or {}).items() if k in slots} if use_context else {}
        # Across intents do not inherit the first driver of an unresolved pair
        # when a pronoun could refer to either. Ask for the relevant driver.
        if use_context and cached_intent == Intent.TEAMMATE_COMPARISON and intent != cached_intent:
            previous.pop('driver', None)
        merged = {**previous, **explicit.entities}
        issues = list(explicit.issues)

        # A race ID denotes one edition. Re-resolve the same GP when only its
        # year changes, rather than passing the old ID to the new query.
        old_race = previous.get('race')
        if ('season' in explicit.entities and 'race' not in explicit.entities
                and isinstance(old_race, EntityRef) and old_race.type == EntityType.RACE
                and explicit.entities['season'] != previous.get('season')):
            record = self.catalog.race_record(old_race.id)
            if record is not None:
                merged['race'] = record.grand_prix_name

        # One unnamed replacement in an existing two-driver comparison cannot
        # safely identify which of the two slots the user intends to change.
        if (follow_up and intent == Intent.TEAMMATE_COMPARISON
                and 'driver' in explicit.entities and 'second_driver' not in explicit.entities
                and 'driver' in previous and 'second_driver' in previous):
            issues.append(EntityIssue('driver', EntityIssueType.AMBIGUOUS,
                message='Which two drivers would you like to compare? Please name both.'))
        # Reject slot-only input irrelevant to the cached intent instead of
        # silently repeating an old answer (e.g. a circuit for season totals).
        if follow_up and not explicit.entities and not issues and not explicit.prediction_features:
            return PreprocessingResult(status=ProcessingStatus.NEEDS_CLARIFICATION,
                                       intent=intent, classification=classification,
                                       clarification='Which detail of the previous question would you like to change?')
        validated = self.validator.validate(intent, replace(explicit, entities=merged, issues=tuple(issues)))
        extra_issues = filter_issues(message, intent, self.extractor, validated.entities,
                                     follow_up=follow_up)
        if extra_issues:
            validated = replace(validated, issues=validated.issues + extra_issues)
        status = (ProcessingStatus.NEEDS_CLARIFICATION if validated.issues else
                  ProcessingStatus.PREDICTION if definition.route == Route.PREDICTION else ProcessingStatus.READY)
        return PreprocessingResult(status=status, intent=intent, entities=validated.entities,
                                   issues=validated.issues, clarification=format_clarification(validated.issues),
                                   classification=classification, prediction_features=validated.prediction_features)
