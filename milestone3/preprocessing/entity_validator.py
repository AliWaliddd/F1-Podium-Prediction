"""Resolve/validate entity slots and suggest corrections without guessing.

Call annotate_unknown_mentions on the current extraction BEFORE session merging.
Call validate on the merged extraction AFTER session merging. No cache is mutated.
"""
from __future__ import annotations

import re
from dataclasses import replace

from rapidfuzz import fuzz, process

from .entity_catalog import EntityCatalog
from .intents import Intent, get_intent_definition
from .schemas import (
    EntityExtractionResult, EntityIssue, EntityIssueType, EntityRef, EntityType,
)
from .text_normalizer import normalize_alias, normalize_text

_SLOT_TYPES = {
    'driver': EntityType.DRIVER, 'second_driver': EntityType.DRIVER,
    'constructor': EntityType.CONSTRUCTOR, 'circuit': EntityType.CIRCUIT,
    'race': EntityType.RACE,
}
_YEAR_SLOTS = {'season', 'start_year', 'end_year'}
_LABELS = {'driver': 'driver', 'second_driver': 'second driver',
           'constructor': 'constructor', 'circuit': 'circuit', 'race': 'Grand Prix',
           'season': 'season (year)', 'start_year': 'starting year', 'end_year': 'ending year'}
# Narrow patterns for explicitly named but unresolved entities. Unknown free-form
# phrasing falls back to a missing-slot question, never an invented entity.
_NAME_PATTERNS = {
    'driver': (
        r'\b(?:did|does|will)\s+(.+?)\s+(?:get|score|win|record|achieve|finish|take|have|secure|earn|claim|collect)\b',
        r'^\s*(?:and |what about |how about )(.+?)(?=\s+(?:in|at|before|after)\b|[,.?!]|$)',
        r'^\s*predict\s+(.+?)(?=\s+(?:at|in|for|with|from|on)\b|[,.?!]|$)',
        r'\b(?:podiums?|wins|points|poles)\s+(?:for|by)\s+(.+?)(?=\s+(?:in|at|before|after|since|between|from)\b|[,.?!]|$)',
    ),
    'constructor': (
        r'\b(?:reliable was|reliable were|reliability of|reliability for)\s+(.+?)(?=\s+(?:in|between|from|before|after|since|through|during|until)\b|[,.?!]|$)',
    ),
    'circuit': (
        r'\b(?:at|around)\s+(.+?)(?=\s+(?:in|before|after|since|between|from|during)\b|[,.?!]|$)',
    ),
    'race': (
        r'\b(?:at|in|won)\s+(?:the\s+)?(?:\d{4}\s+)?(.+?\s+(?:grand prix|gp))\b',
    ),
}
_NON_NAMES = {'he', 'she', 'they', 'him', 'her', 'them', 'it', 'that', 'this',
              'the driver', 'that driver', 'this driver', 'the team', 'that team',
              'the circuit', 'that circuit', 'the race', 'that race', 'the grand prix',
              'the constructor', 'that constructor', 'his', 'their', 'who', 'what', 'in', 'at', 'before', 'after', 'since', 'then'}


class EntityValidator:
    def __init__(self, catalog: EntityCatalog | None = None, *, suggestion_cutoff: float = 80.0):
        if not 0 <= suggestion_cutoff <= 100:
            raise ValueError('suggestion_cutoff must be between 0 and 100')
        self.catalog = catalog if catalog is not None else EntityCatalog()
        self.suggestion_cutoff = suggestion_cutoff
        self._aliases = {kind: self.catalog.alias_index(kind) for kind in EntityType}

    def suggest(self, slot: str, mention: str, season: int | None = None, *, limit: int = 5) -> tuple[EntityRef, ...]:
        """Return ranked candidate IDs; never accept a fuzzy match automatically."""
        kind = _SLOT_TYPES.get(slot)
        key = normalize_alias(mention)
        if kind is None or len(key) < 4 or key in _NON_NAMES or limit <= 0:
            return ()
        aliases = self._aliases[kind]
        scores: dict[EntityRef, float] = {}
        for alias, score, _ in process.extract_iter(key, aliases.keys(), scorer=fuzz.ratio,
                                                     score_cutoff=self.suggestion_cutoff):
            for ref in aliases[alias]:
                if kind == EntityType.RACE and season is not None:
                    if self.catalog.race_record(ref.id).year != season:
                        continue
                scores[ref] = max(score, scores.get(ref, 0.0))
        # Unqualified race names may match dozens of editions. Ask for a year
        # rather than choosing arbitrary historic editions as typo suggestions.
        if kind == EntityType.RACE and season is None:
            return ()
        return tuple(sorted(scores, key=lambda r: (-scores[r], r.name, r.id))[:limit])

    def _unknown(self, slot: str, mention: str, season: int | None) -> EntityIssue:
        candidates = self.suggest(slot, mention, season)
        return EntityIssue(slot, EntityIssueType.UNRECOGNIZED, mention, candidates,
                           f'Could not identify the {_LABELS[slot]} "{mention}".')

    def annotate_unknown_mentions(self, message: str, intent: Intent,
                                  extraction: EntityExtractionResult) -> EntityExtractionResult:
        """Flag explicit unresolved mentions before a cached entity can mask them."""
        definition = get_intent_definition(intent)
        text = normalize_text(message)
        issues = list(extraction.issues)
        season = extraction.entities.get('season')
        season = season if type(season) is int else None
        for slot in definition.required_entities + definition.optional_entities:
            if slot not in _NAME_PATTERNS or slot in extraction.entities or any(i.slot == slot for i in issues):
                continue
            if slot == 'circuit' and slot not in definition.required_entities and ('race' in extraction.entities or any(i.slot == 'race' for i in issues)):
                continue
            for pattern in _NAME_PATTERNS[slot]:
                match = re.search(pattern, text)
                if not match:
                    continue
                mention = normalize_alias(match.group(1)).removeprefix('the ')
                if (not mention or mention in _NON_NAMES or normalize_alias(match.group(1)) in _NON_NAMES
                        or re.search(r'\d', mention) or len(mention.split()) > 6
                        or mention.split()[0] in {'in', 'at', 'before', 'after', 'since', 'from', 'between'}):
                    continue
                if mention in {'driver', 'constructor', 'team', 'circuit', 'race', 'grand prix'}:
                    continue
                # Slot-only updates can refer to another recognized entity
                # (e.g. 'What about Silverstone?' in a driver/circuit query).
                other_kinds = {ref.type for ref in extraction.entities.values()
                               if isinstance(ref, EntityRef) and ref.type != _SLOT_TYPES[slot]}
                other_kinds.update(c.type for issue in issues for c in issue.candidates
                                   if c.type != _SLOT_TYPES[slot])
                if any(self.catalog.lookup(kind, mention) for kind in other_kinds):
                    continue
                if 'race' in extraction.entities and slot != 'race' and self.catalog.lookup(EntityType.RACE, mention):
                    continue
                issues.append(self._unknown(slot, mention, season))
                break
        # Add suggestions to previously recognized unresolved names as well.
        issues = [replace(i, candidates=self.suggest(i.slot, i.mention, season))
                  if i.type == EntityIssueType.UNRECOGNIZED and i.mention and not i.candidates
                  else i for i in issues]
        return replace(extraction, issues=tuple(issues))

    def validate(self, intent: Intent, extraction: EntityExtractionResult) -> EntityExtractionResult:
        """Validate compatible slots and resolve deferred race names using a year."""
        definition = get_intent_definition(intent)
        slots = definition.required_entities + definition.optional_entities
        if intent == Intent.OUT_OF_SCOPE:
            return EntityExtractionResult()
        entities = {k: v for k, v in extraction.entities.items() if k in slots}
        issues = list(extraction.issues)

        def blocked(slot):
            return any(i.slot == slot for i in issues)

        def invalid(slot, message):
            if not blocked(slot):
                issues.append(EntityIssue(slot, EntityIssueType.INVALID, message=message))
            entities.pop(slot, None)

        # An explicitly ambiguous/invalid mention must not be masked by cache.
        for issue in issues:
            entities.pop(issue.slot, None)

        for slot in _YEAR_SLOTS.intersection(entities):
            value = entities[slot]
            if value is None and slot != 'season':
                continue  # Explicitly open endpoint, not a missing year.
            if type(value) is not int or not 1900 <= value <= 2199:
                invalid(slot, f'Please provide a valid {_LABELS[slot]}.')
        season = entities.get('season')
        start, end = entities.get('start_year'), entities.get('end_year')
        if start is not None and end is not None and start > end:
            invalid('start_year', 'The starting year must not exceed the ending year.')

        for slot, kind in _SLOT_TYPES.items():
            if slot not in entities:
                continue
            value = entities[slot]
            if slot == 'race' and isinstance(value, str) and value.strip():
                if season is None:
                    continue  # A required season is handled below; prediction may omit it.
                refs = self.catalog.lookup_races(value, season)
                if not refs:
                    refs = tuple(dict.fromkeys(r for c in self.catalog.lookup(EntityType.CIRCUIT, value)
                                               for r in self.catalog.races_at_circuit(c.id, season)))
                if len(refs) == 1:
                    entities[slot] = refs[0]
                else:
                    entities.pop(slot)
                    if len(refs) > 1:
                        issues.append(EntityIssue(slot, EntityIssueType.AMBIGUOUS, value, refs,
                                                  'Which Grand Prix do you mean?'))
                    else:
                        issues.append(EntityIssue(slot, EntityIssueType.UNRECOGNIZED, value,
                                                  self.suggest(slot, value, season),
                                                  f'No matching race in the dataset for {season}.'))
                continue
            if not isinstance(value, EntityRef) or value.type != kind or self.catalog.get(kind, value.id) != value:
                invalid(slot, f'Please select a valid {_LABELS[slot]} from the dataset.')
            elif slot == 'race' and season is not None and self.catalog.race_record(value.id).year != season:
                invalid(slot, 'The selected Grand Prix does not match the selected season.')

        if intent == Intent.TEAMMATE_COMPARISON and 'driver' in entities and 'second_driver' in entities:
            if entities['driver'] == entities['second_driver']:
                invalid('second_driver', 'Please specify two different drivers.')

        for slot in definition.required_entities:
            if slot not in entities and not blocked(slot):
                issues.append(EntityIssue(slot, EntityIssueType.MISSING,
                                          message=f'Please specify the {_LABELS[slot]}.'))
        return replace(extraction, entities=entities, issues=tuple(issues))


def format_clarification(issues: tuple[EntityIssue, ...]) -> str | None:
    """One deterministic user-facing clarification with canonical candidate names."""
    if not issues:
        return None
    lines = []
    for issue in issues:
        line = issue.message or f'Please clarify {issue.slot.replace("_", " ")}.'
        if issue.candidates:
            prefix = 'Did you mean: ' if issue.type == EntityIssueType.UNRECOGNIZED else 'Options: '
            line += ' ' + prefix + ', '.join(c.name for c in issue.candidates) + '?'
        if line not in lines:
            lines.append(line)
    return '\n'.join(lines)
