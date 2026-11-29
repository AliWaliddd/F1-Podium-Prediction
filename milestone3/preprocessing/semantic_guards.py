"""Post-evaluation routing safeguards; do not change frozen classifier scores."""
from __future__ import annotations

import re

from .intents import Intent, get_intent_definition
from .schemas import EntityIssue, EntityIssueType, EntityRef, EntityType
from .text_normalizer import normalize_alias, normalize_text


def unsupported_prediction(message: str) -> str | None:
    text = normalize_text(message)
    # Polite request openers do not imply a future outcome.
    text = re.sub(r'^(?:can|could|would|will) you (?:please )?(?:tell me|show me|give me|explain|list|say)\b', '', text).strip()
    future = re.search(r'\b(?:predict\w*|forecast\w*|probability|likelihood|chances?|odds|will|would|could|can|estimate|how likely)\b', text)
    if not future:
        return None
    target = re.search(r'\b(?:race winner|winner of|who (?:will|would|could|can) win|to win|win at|win in|winning (?:the|a|this) race|win (?:the|a|this|\d{4})\b|exact (?:finish(?:ing)? )?position|finish(?:ing)? position (?:predicted|forecast)|predicted finish(?:ing)? position|predict\w*[^?.!]{0,100}\bfinish(?:ing)? position|what position (?:will|would)|finish(?:ing)? (?:first|second|third|fourth|[1-9]\d*(?:st|nd|rd|th))|(?:win|victory) probability|probability of (?:a )?win|chance(?:s)? of winning|qualifying (?:winner|prediction)|predict\w* (?:the )?(?:grid|qualifying|pit stop|lap time))\b', text)
    if target:
        return 'Only binary podium prediction is supported, not a specific race result or other prediction target.'
    return None


def filter_issues(message, intent, extractor, entities, *, follow_up=False):
    """Reject recognized restrictions that cannot be represented by a template.

    Only explicit text is inspected, never unrelated cache slots. Catalogue
    matches alone can be noisy (e.g. historical team names in ordinary prose),
    so require a qualifier or an explicit GP name for unsupported restrictions.
    """
    if intent == Intent.OUT_OF_SCOPE:
        return ()
    definition = get_intent_definition(intent)
    slots = set(definition.required_entities + definition.optional_entities)
    words = normalize_alias(message)
    mentions = {kind: extractor._mentions(kind, words) for kind in (EntityType.CIRCUIT, EntityType.RACE, EntityType.CONSTRUCTOR)}
    def qualified(m, pattern):
        return bool(re.search(pattern + r'\s+(?:the\s+)?$', words[:m.start]))
    def overlaps(m, others):
        return any(o.start <= m.start and m.end <= o.end and o.end-o.start > m.end-m.start for o in others)
    def issue(slot, message):
        return EntityIssue(slot, EntityIssueType.INVALID, message=message)
    drivers = extractor._mentions(EntityType.DRIVER, words)
    full_drivers = [m for m in drivers if any(normalize_alias(r.name) == m.text for r in m.refs)]
    gp = [m for m in mentions[EntityType.RACE] if m.text.endswith((' grand prix', ' gp'))]
    circuits = [m for m in mentions[EntityType.CIRCUIT] if not overlaps(m, gp+full_drivers) and (qualified(m, r'\b(?:at|around|on|in|circuit|track|venue)') or follow_up or len(m.text.split()) > 1)]
    teams = [m for m in mentions[EntityType.CONSTRUCTOR] if not overlaps(m, gp+circuits+full_drivers) and (qualified(m, r'\b(?:for|with|at|driving for|team|constructor)') or follow_up)]
    # Explicit but unknown location restrictions must not disappear either.
    # Use the original punctuation-aware wording to avoid capturing dates
    # or idioms such as 'at least' / 'at the end of the season'.
    text = normalize_text(message)
    for match in re.finditer(r'\b(?:at|around)\s+(?:the\s+)?(.+?)(?=\s+(?:in|before|after|since|during|between|from)\b|[,?.!]|$)', text):
        name = normalize_alias(match.group(1))
        if (not name or re.search(r'\d', name) or name.split()[0] in {'least','most','end','start','beginning','same','each','all','every','that','this','a','an'}
                or name in {'home','pole','circuit','track','race'}):
            continue
        if any(extractor.catalog.lookup(kind, name) for kind in (EntityType.CIRCUIT, EntityType.RACE, EntityType.CONSTRUCTOR)):
            continue
        # If part of a valid known location was captured (e.g. 'Monza and ...'),
        # the ordinary explicit-mention checks remain responsible for it.
        if any(m.text in name for m in circuits+gp+teams):
            continue
        if intent in (Intent.DRIVER_SEASON_PERFORMANCE, Intent.DRIVER_SEASON_PODIUMS,
                      Intent.DRIVER_POLE_POSITIONS, Intent.RACE_PODIUM,
                      Intent.GRID_POSITION_GAINS, Intent.FASTEST_PIT_STOP):
            return (issue('scope', f'Could not resolve or apply the location restriction "{name}". Please clarify.'),)
    # Circuit-specific wins accepts a circuit but not a particular GP edition.
    if 'race' not in slots and 'circuit' not in slots and (circuits or gp):
        return (issue('scope', 'This question type does not support a circuit or Grand Prix filter. Please clarify the requested statistic.'),)
    if intent == Intent.DRIVER_CIRCUIT_WINS and gp:
        return (issue('scope', 'This question type counts wins at a circuit, not a named Grand Prix. Please specify the circuit.'),)
    if 'constructor' not in slots and teams:
        return (issue('scope', 'This question type does not support a constructor filter. Please clarify the requested statistic.'),)
    race = entities.get('race')
    if isinstance(race, EntityRef) and race.type == EntityType.RACE:
        record = extractor.catalog.race_record(race.id)
        if record and any(record.circuit_id not in {r.id for r in m.refs} for m in circuits):
            return (issue('scope', 'The Grand Prix and circuit do not match. Please specify the intended race or circuit.'),)
        circuit = entities.get('circuit')
        if record and isinstance(circuit, EntityRef) and circuit.id != record.circuit_id:
            return (issue('scope', 'The Grand Prix and circuit do not match. Please specify the intended race or circuit.'),)
    return ()
