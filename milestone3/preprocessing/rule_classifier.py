"""Deterministic intent classification for the F1 Graph-RAG assistant.

No Cypher, network calls or session mutation. UNKNOWN wording is not evidence
of an out-of-scope question. Entity resolution is left to the extractor.
"""
from __future__ import annotations

import re

from .entity_catalog import EntityCatalog
from .intents import Intent
from .schemas import ClassificationMethod, ClassificationResult, ClassificationStatus, EntityType
from .text_normalizer import normalize_alias, normalize_text


def _has(text: str, pattern: str) -> bool:
    return re.search(pattern, text) is not None


_PREDICT = r"\b(?:predict(?:ion|ed)?|forecast|probability|likelihood|chances?|odds)\b|\bhow likely\b|\b(?:will|would|could|can|going to)\b.*\b(?:podium|top[ -]three|top[ -]3)\b"
_PODIUM = r"\b(?:podiums?|top[ -](?:three|3)|first three|three best finishers)\b"
_WINS = r"\b(?:wins?|won|winning|victor(?:y|ies)|victorious)\b"
_POINTS = r"\b(?:points|pts)\b"
_COUNT = r"\b(?:how many|how often|how much|number of|count|total|tally|times)\b"
_RACE = r"\b(?:grand prix|gp|race|event)\b"
_CIRCUIT = r"\b(?:circuit|track|venue)\b"
_RELIABILITY = r"\b(?:reliab\w*|classified finish(?:es)?|finish rate|completion rate|race completion|finished (?:its|their) races)\b"
_HEAD = r"\b(?:team[ -]?mates?|head[ -]to[ -]head|versus|vs\.?|outfinish\w*|out[ -]?perform\w*|finished ahead|finish(?:ed)? (?:higher|better|in front)|beat|beaten|shared races|compare)\b"
_POLE = r"\b(?:poles?|pole positions?|qualifying first|qualified first|qualif(?:y|ied) on pole|fastest in qualifying|first on the grid in qualifying)\b"
_GRID = r"\b(?:grid|starting (?:position|place)|start(?:ed|ing)? (?:from|position))\b"
_GAIN = r"\b(?:gain\w*|climb\w*|recover\w*|made up|moved up|improv\w*|lost|change|progress)\b"
_PIT = r"\bpit[ -]?stops?\b|\bpit[ -]lane stops?\b|\bstops? in (?:the )?pits\b"
_FAST = r"\b(?:fastest|quickest|shortest|minimum|best|least time|lowest time)\b"
_PARTICIPATION = r"\b(?:drivers?|racers?|participants?|entrants?|competitors?)\b.*\b(?:competed|participated|raced|took part|entered|appeared|were on the grid|participating|racing|competing|active|in)\b|\b(?:who)\b.*\b(?:competed|participated|raced|took part|entered)\b|\b(?:list|name|show|which|all)\b.*\b(?:drivers?|racers?|participants?|entrants?|competitors?)\b"


def explicit_out_of_scope(text: str) -> str | None:
    """Positive evidence of unsupported topics; never a similarity threshold.

    Shared with the neural classifier. Intentionally conservative: unfamiliar
    questions without explicit evidence are classified as uncertain instead.
    """
    text = normalize_text(text)
    patterns = (
        (r"\b(?:salary|salaries|net worth|earnings|paycheck|wages|sponsorship deal|contract value|girlfriend|boyfriend|married|wife|husband|children|biography|birthday|date of birth|nationality|height|weight|age|born)\b", "Unsupported personal or commercial information."),
        (r"\b(?:weather|temperature|rain forecast|ticket prices?|buy tickets|live stream|watch online|tv channel|broadcast schedule|current standings|official championship standings|world champion|championship winner|championship standings|sprint (?:race|points|results?|winner)|fastest lap|lap times?|top speed|tyre compounds?|tire compounds?|fuel consumption|engine specifications?|mechanical retirement rate|average pit[ -]?stops?|number of pit[ -]?stops?|pit[ -]?stop count|team changes?|changed teams|average finish(?:ing)?|average finishing position)\b", "Requested information is outside the supported retrieval templates."),
        (r"\b(?:capital of|recipe|cook(?:ing)?|football|soccer|basketball|cricket|tennis|stock market|bitcoin|cryptocurrency|prime minister|president of|translate|write (?:a |me )?(?:poem|essay|story|code)|solve (?:this |the )?(?:equation|math)|population of)\b", "Question is outside the Formula 1 assistant's domain."),
        (r"\b(?:predict|forecast)\b.*\b(?:exact (?:finish(?:ing)? )?position|race winner|world champion|lap time)\b", "Only binary podium prediction is supported."),
    )
    for pattern, reason in patterns:
        if _has(text, pattern):
            return reason
    return None


class RuleBasedClassifier:
    """Ordered semantic rules, with catalogue hints for driver/circuit wording."""

    def __init__(self, catalog: EntityCatalog | None = None):
        self.catalog = catalog if catalog is not None else EntityCatalog()
        self._indexes = {kind: self.catalog.alias_index(kind) for kind in EntityType}
        self._hints = {}
        for kind, index in self._indexes.items():
            aliases = [alias for alias in index if len(alias) >= 3]
            # Driver codes like AND/GAS can be ordinary English words. Use full
            # names and surnames here; exact codes remain available to extraction.
            if kind == EntityType.DRIVER:
                aliases = [alias for alias in aliases if any(
                    alias == normalize_alias(ref.name) or
                    normalize_alias(ref.name).endswith(' ' + alias)
                    for ref in index[alias])]
            if kind == EntityType.RACE:
                aliases = [alias for alias in aliases if ' grand prix' in alias or alias.endswith(' gp')]
            pattern = '|'.join(re.escape(alias) for alias in sorted(aliases, key=lambda a: (-len(a), a)))
            self._hints[kind] = re.compile(r'(?<!\w)(?:' + pattern + r')(?!\w)') if pattern else re.compile(r'(?!)')

    def _mentions(self, text: str, kind: EntityType) -> bool:
        return self._hints[kind].search(normalize_alias(text)) is not None

    def is_follow_up(self, text: str) -> bool:
        """Recognize explicit slot-only updates, not general unrecognized questions."""
        text = normalize_text(text).strip(' ?!.')
        if not text:
            return False
        remainder = re.sub(r'^(?:and\s+|what about\s+|how about\s+|instead(?:\s+of)?\s+)', '', text)
        remainder = re.sub(r'^(?:in|at|for|during|before|after|since|between|from)\s+', '', remainder)
        remainder = re.sub(r'\s+instead$', '', remainder)
        if re.fullmatch(r'\d{4}(?:\s*(?:-|to|and|through)\s*\d{4})?', remainder):
            return True
        key = normalize_alias(remainder)
        if any(key in index for index in self._indexes.values()) and key:
            return True
        # A bare entity plus a year (e.g. "Norris in 2020").
        stripped = re.sub(r'\b(?:in|during|for)?\s*\d{4}\b', '', remainder).strip()
        key = normalize_alias(stripped)
        return bool(key and stripped != remainder and any(key in index for index in self._indexes.values()))

    @staticmethod
    def _result(intent: Intent | None, reason: str, status: ClassificationStatus = ClassificationStatus.CLASSIFIED) -> ClassificationResult:
        return ClassificationResult(method=ClassificationMethod.RULE_BASED,
                                    status=status, intent=intent, reason=reason)

    def classify(self, message: str) -> ClassificationResult:
        """Classify one message. FOLLOW_UP means the caller may reuse cached intent."""
        text = normalize_text(message)
        result = self._result
        if not text:
            return result(None, 'Empty question.', ClassificationStatus.UNCERTAIN)
        refusal = explicit_out_of_scope(text)
        if refusal:
            return result(Intent.OUT_OF_SCOPE, refusal)

        driver = self._mentions(text, EntityType.DRIVER)
        circuit = self._mentions(text, EntityType.CIRCUIT)
        race = self._mentions(text, EntityType.RACE) or _has(text, _RACE)
        podium = _has(text, _PODIUM)
        wins = _has(text, _WINS)
        points = _has(text, _POINTS)
        count = _has(text, _COUNT)
        driver_subject = driver or _has(text, r'\b(?:he|she|his|her|driver)\b')

        if _has(text, _PREDICT) and (podium or driver or race or circuit or _has(text, r'\bgrid\b')):
            return result(Intent.PODIUM_PREDICTION, 'Prediction wording with podium, driver or race context.')

        matches: dict[Intent, str] = {}
        if _has(text, _PIT) and _has(text, _FAST):
            matches[Intent.FASTEST_PIT_STOP] = 'Fastest/shortest pit-stop wording.'
        if _has(text, _GAIN) and (_has(text, _GRID) or _has(text, r'\b(?:positions?|places?)\b')):
            matches[Intent.GRID_POSITION_GAINS] = 'Grid/position gain wording.'
        if _has(text, _RELIABILITY):
            matches[Intent.CONSTRUCTOR_RELIABILITY] = 'Reliability or classified-finish wording.'
        if _has(text, _HEAD) and (_has(text, r'\b(?:team[ -]?mates?|head[ -]to[ -]head|shared races|finished ahead|outfinish\w*)\b') or (driver and _has(text, r'\b(?:and|or|vs|versus|beat|against)\b'))):
            matches[Intent.TEAMMATE_COMPARISON] = 'Driver head-to-head or teammate wording.'
        if _has(text, _POLE):
            matches[Intent.DRIVER_POLE_POSITIONS] = 'Pole or qualifying-first wording.'
        if wins and (circuit or _has(text, _CIRCUIT)) and (driver_subject or count) and not points and not _has(text, r'^who\b'):
            matches[Intent.DRIVER_CIRCUIT_WINS] = 'Driver win count with a circuit reference.'
        elif points or (wins and not (_has(text, r'\b(?:who|winner|which driver)\b') and (race or circuit))):
            if points or count or driver_subject or _has(text, r'\b(?:season|career|wins)\b'):
                matches[Intent.DRIVER_SEASON_PERFORMANCE] = 'Driver points or season-win wording.'
        if podium and (count or driver_subject) and not _has(text, r'\b(?:who|which drivers?|top three drivers)\b'):
            matches[Intent.DRIVER_SEASON_PODIUMS] = 'Driver podium count wording.'
        elif (podium or wins or _has(text, r'\b(?:winner|top[ -](?:3|three)|first three|top finishers|finished first|came first|took first place)\b')) and (race or circuit or _has(text, r'\b(?:who|winner)\b')) and not (wins and (Intent.DRIVER_CIRCUIT_WINS in matches or Intent.DRIVER_SEASON_PERFORMANCE in matches)):
            matches[Intent.RACE_PODIUM] = 'Race winner or podium lineup wording.'
        if _has(text, _PARTICIPATION) and not (podium or wins or points or _has(text, _POLE) or _has(text, _GAIN) or _has(text, _HEAD)):
            matches[Intent.SEASON_DRIVERS] = 'Season participation wording.'

        if len(matches) == 1:
            intent, reason = next(iter(matches.items()))
            if intent in {Intent.DRIVER_SEASON_PODIUMS, Intent.DRIVER_POLE_POSITIONS} and (circuit or self._mentions(text, EntityType.RACE)):
                return result(Intent.OUT_OF_SCOPE, 'This template supports season totals, not circuit or race-specific totals.')
            if intent in {Intent.DRIVER_SEASON_PERFORMANCE, Intent.DRIVER_SEASON_PODIUMS, Intent.DRIVER_POLE_POSITIONS} and _has(text, r'\b(?:career|all[ -]time|across all seasons|entire career)\b'):
                return result(Intent.OUT_OF_SCOPE, 'This template supports one season, not career totals.')
            return result(intent, reason)
        if matches:
            return result(None, 'Conflicting intent rules: ' + ', '.join(i.value for i in matches), ClassificationStatus.UNCERTAIN)
        if self.is_follow_up(text):
            return result(None, 'Explicit slot-only follow-up; reuse cached intent if available.', ClassificationStatus.FOLLOW_UP)
        return result(None, 'No unambiguous supported intent rule matched; ask for clarification.', ClassificationStatus.UNCERTAIN)
