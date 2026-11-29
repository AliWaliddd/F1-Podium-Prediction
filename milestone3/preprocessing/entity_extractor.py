"""Extract explicit F1 entity mentions; session merging and required slots are separate."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .entity_catalog import EntityCatalog
from .intents import Intent, get_intent_definition
from .schemas import EntityExtractionResult, EntityIssue, EntityIssueType, EntityRef, EntityType
from .text_normalizer import normalize_alias, normalize_text

_YEAR = r'(?:19\d{2}|20\d{2}|21\d{2})'
_RANGE = re.compile(rf'\b(?:between\s+({_YEAR})\s+and\s+({_YEAR})|(?:from\s+)?({_YEAR})\s*(?:-|to|through|until)\s*({_YEAR}))\b')
_BOUND = re.compile(rf'\b(before|after|since|until|through|up to|prior to)\s+({_YEAR})\b')
# Avoid English words that also happen to be historical surnames or team aliases.
# Explicit full names remain searchable. Ambiguous ordinary words may require full names.
_COMMON = {'and', 'the', 'for', 'in', 'at', 'to', 'on', 'of', 'or', 'as', 'is', 'it',
           'may', 'will', 'can', 'was', 'had', 'has', 'get', 'got', 'win', 'won', 'race',
           'team', 'driver', 'drivers', 'how', 'who', 'what', 'when',
           'where', 'why', 'all', 'one', 'two', 'top', 'last', 'first', 'second', 'best',
           'fast', 'gas', 'bar', 'ram', 'era', 'life', 'love', 'said', 'new',
           'did', 'not', 'no', 'yes', 'his', 'her', 'he', 'she', 'now', 'see', 'time', 'per'}

# Only explicitly supplied numerical values are extracted. Derived flags and
# historical feature calculation belong to the original prediction pipeline.
_FEATURES = {
    'grid_position': r'grid(?: position)?|starting (?:grid|position|place)|start(?:ing|s)? from|lines? up(?: in)?|line[ds] up(?: in)?|starts? in|starting in',
    'qualifying_position': r'qualifying(?: position)?|qualified|qualifies',
    'grid_zero_flag': r'grid zero flag',
    'qualifying_missing_flag': r'qualifying missing flag',
    'driver_standings_missing_flag': r'driver standings missing flag',
    'constructor_standings_missing_flag': r'constructor standings missing flag',
    'driver_previous_races': r'driver previous races|driver prior races|previous races',
    'driver_previous_podiums': r'driver previous podiums|driver prior podiums|previous podiums',
    'driver_historical_podium_rate': r'driver historical podium rate|career podium rate|driver career podium rate',
    'driver_recent5_podium_rate': r'driver recent5 podium rate|(?:driver )?recent (?:five|5)[ -]race podium rate|last (?:five|5) races podium rate',
    'constructor_previous_starts': r'constructor previous starts|team previous starts',
    'constructor_previous_podiums': r'constructor previous podiums|team previous podiums',
    'constructor_historical_podium_rate': r'constructor historical podium rate|team historical podium rate',
    'driver_standings_position_before_race': r'driver standings position(?: before race)?|driver championship position',
    'driver_standings_points_before_race': r'driver standings points(?: before race)?|driver championship points',
    'constructor_standings_position_before_race': r'constructor standings position(?: before race)?|team championship position|constructor championship position',
    'constructor_standings_points_before_race': r'constructor standings points(?: before race)?|team championship points|constructor championship points',
}

@dataclass(frozen=True)
class _Mention:
    start: int
    end: int
    text: str
    refs: tuple[EntityRef, ...]


class EntityExtractor:
    def __init__(self, catalog: EntityCatalog | None = None):
        self.catalog = catalog if catalog is not None else EntityCatalog()
        self._indexes = {kind: self.catalog.alias_index(kind) for kind in EntityType}
        self._patterns = {}
        for kind, index in self._indexes.items():
            keys = []
            for alias, refs in index.items():
                if alias in _COMMON or len(alias) < 2:
                    continue
                if kind == EntityType.DRIVER:
                    # Prefer real names/refs; isolated three-letter codes can
                    # collide with ordinary words and are deliberately excluded.
                    if len(alias) <= 3 and not any(normalize_alias(r.name).endswith(' '+alias) for r in refs):
                        continue
                if kind == EntityType.RACE:
                    # Year is extracted independently; retain the reusable GP name.
                    if re.search(rf'\b{_YEAR}\b', alias):
                        continue
                keys.append(alias)
            pattern = '|'.join(re.escape(k) for k in sorted(keys, key=lambda k: (-len(k), k)))
            self._patterns[kind] = re.compile(r'(?<!\w)(?:'+pattern+r')(?!\w)') if pattern else re.compile(r'(?!)')

    def _mentions(self, kind: EntityType, text: str) -> list[_Mention]:
        return [_Mention(m.start(), m.end(), m.group(), self._indexes[kind][m.group()])
                for m in self._patterns[kind].finditer(text)]

    @staticmethod
    def _put(slot, mention, entities, issues):
        if len(mention.refs) == 1:
            entities[slot] = mention.refs[0]
        else:
            issues.append(EntityIssue(slot, EntityIssueType.AMBIGUOUS, mention.text,
                                      mention.refs, f'Which {slot.replace("_", " ")} do you mean?'))

    @staticmethod
    def _years(text, range_mode, entities, issues):
        ranges = list(_RANGE.finditer(text))
        bounds = list(_BOUND.finditer(text))
        years = list(dict.fromkeys(int(y) for y in re.findall(rf'\b{_YEAR}\b', text)))
        slot = 'start_year' if range_mode else 'season'
        if len(ranges) == 1 and not bounds:
            match = ranges[0]
            start, end = map(int, [v for v in match.groups() if v is not None])
            if range_mode and set(years) <= {start, end}:
                if start <= end:
                    entities.update(start_year=start, end_year=end)
                else:
                    entities['end_year'] = end
                    issues.append(EntityIssue('start_year', EntityIssueType.INVALID,
                                              message='The starting year must not exceed the ending year.'))
                return
        elif len(bounds) == 1 and not ranges and len(years) == 1 and range_mode:
            op, value = bounds[0].groups()
            year = int(value)
            if op in ('after', 'since'):
                entities.update(start_year=year + (op == 'after'), end_year=None)
            else:
                entities.update(start_year=None, end_year=year - (op in ('before', 'prior to')))
            return
        elif not bounds and not ranges and len(years) <= 1:
            if years:
                if range_mode:
                    entities.update(start_year=years[0], end_year=years[0])
                else:
                    entities['season'] = years[0]
            return
        issues.append(EntityIssue(slot, EntityIssueType.INVALID, message='Please specify one season or a valid supported year range.'))

    @staticmethod
    def _feature_pattern(alias):
        return rf'\b(?:{alias})\s*(?:is\s+|of\s+|at\s+|=\s*|:\s*)?p?([+-]?\d+(?:\.\d+)?)\s*(?:st|nd|rd|th)?\s*(%)?(?!\w|\.\d)'

    @staticmethod
    def _prediction_features(text, issues):
        features = {}
        # Underscores in explicit feature keys become spaces, without losing decimals.
        text = text.replace('_', ' ')
        occupied = []
        for key, alias in sorted(_FEATURES.items(), key=lambda item: not item[0].startswith('constructor_')):
            pattern = EntityExtractor._feature_pattern(alias)
            values = []
            for match in re.finditer(pattern, text):
                if any(match.start() < end and start < match.end() for start, end in occupied):
                    continue
                occupied.append(match.span())
                val = float(match.group(1))
                if match.group(2):
                    if not key.endswith('_rate'):
                        issues.append(EntityIssue(key, EntityIssueType.INVALID, match.group(), message='Percentage is only valid for a rate.'))
                        continue
                    val /= 100
                values.append(int(val) if val.is_integer() else val)
            if key in ('grid_position', 'qualifying_position'):
                # Position words are interpreted only after explicit feature
                # wording. Qualifying pole does not imply the actual grid.
                ordinal = {'pole': 1, 'first': 1, 'second': 2, 'third': 3,
                           'fourth': 4, 'fifth': 5, 'sixth': 6, 'seventh': 7,
                           'eighth': 8, 'ninth': 9, 'tenth': 10,
                           'eleventh': 11, 'twelfth': 12, 'thirteenth': 13,
                           'fourteenth': 14, 'fifteenth': 15, 'sixteenth': 16,
                           'seventeenth': 17, 'eighteenth': 18, 'nineteenth': 19,
                           'twentieth': 20}
                alternatives = '|'.join(ordinal)
                pattern = rf'\b(?:{alias})\s*(?:is\s+|of\s+|at\s+|the\s+)?({alternatives})\b'
                for match in re.finditer(pattern, text):
                    values.append(ordinal[match.group(1)])
            if len(set(values)) > 1:
                issues.append(EntityIssue(key, EntityIssueType.INVALID, message='Conflicting feature values.'))
            elif values:
                features[key] = values[0]
        return features

    def extract(self, message: str, intent: Intent) -> EntityExtractionResult:
        """Return explicit entities and unresolved mentions; do not read or mutate cache."""
        if intent == Intent.OUT_OF_SCOPE:
            return EntityExtractionResult()
        definition = get_intent_definition(intent)
        slots = set(definition.required_entities + definition.optional_entities)
        text = normalize_text(message)
        words = normalize_alias(text)
        entities, issues = {}, []
        temporal_text = text
        if intent == Intent.PODIUM_PREDICTION:
            # Four-digit feature values are not necessarily seasons.
            temporal_text = text.replace('_', ' ')
            for alias in _FEATURES.values():
                temporal_text = re.sub(self._feature_pattern(alias), ' ', temporal_text)
        self._years(temporal_text, bool({'start_year', 'end_year'} & slots), entities, issues)
        # Race/GP and circuit names may overlap (e.g. Miami). Resolve only slots
        # allowed by the chosen intent; prefer explicit GP names for race requests.
        races = self._mentions(EntityType.RACE, words) if 'race' in slots else []
        circuits = self._mentions(EntityType.CIRCUIT, words) if {'circuit','race'} & slots else []
        if 'race' in slots and races:
            explicit = [m for m in races if m.text.endswith((' grand prix',' gp'))]
            races = explicit or races
        # A shorter location alias inside a full driver name is not a
        # location mention (George Russell vs Prince George Circuit).
        if 'driver' in slots:
            full_drivers = [m for m in self._mentions(EntityType.DRIVER, words)
                            if any(normalize_alias(r.name) == m.text for r in m.refs)]
            def inside_driver(m):
                return any(d.start <= m.start and m.end <= d.end
                           and d.end-d.start > m.end-m.start for d in full_drivers)
            races = [m for m in races if not inside_driver(m)]
            circuits = [m for m in circuits if not inside_driver(m)]
        locations = races + circuits
        teams = self._mentions(EntityType.CONSTRUCTOR, words) if 'constructor' in slots else []
        # An explicit team phrase (e.g. at McLaren) takes precedence over a
        # same-spelling driver surname in a teammate question.
        contextual_teams = [m for m in teams if re.search(r'\b(?:at|for|with|driving for|team)\s*$', words[:m.start])]
        if 'driver' in slots:
            drivers = self._mentions(EntityType.DRIVER, words)
            # Do not interpret a substring of a named race/circuit as a driver.
            drivers = [m for m in drivers if not any(l.start <= m.start and m.end <= l.end and l.end-l.start > m.end-m.start for l in locations)]
            drivers = [m for m in drivers if not any(t.start <= m.start and m.end <= t.end for t in contextual_teams)]
            unique = []
            for m in drivers:
                if not any(m.refs == prev.refs for prev in unique):
                    unique.append(m)
            allowed = 2 if 'second_driver' in slots else 1
            for slot, mention in zip(('driver','second_driver'), unique[:allowed]):
                self._put(slot, mention, entities, issues)
            if len(unique) > allowed:
                issues.append(EntityIssue('driver', EntityIssueType.INVALID, message='Too many driver mentions for this question.'))
        if 'constructor' in slots:
            teams = [m for m in teams if not any(l.start <= m.start and m.end <= l.end and l.end-l.start > m.end-m.start for l in locations)]
            # Do not reinterpret a matched driver as a constructor without
            # team context; full constructor aliases remain available.
            if 'driver' in slots:
                teams = [t for t in teams if t in contextual_teams or not any(d.start <= t.start and t.end <= d.end for d in drivers)]
            self._single('constructor', teams, entities, issues)
        if 'circuit' in slots and circuits:
            self._single('circuit', circuits, entities, issues)
        if 'race' in slots:
            season = entities.get('season')
            if races:
                race = races[0]
                if len({tuple(m.refs) for m in races}) > 1:
                    issues.append(EntityIssue('race', EntityIssueType.INVALID, message='Please specify one Grand Prix.'))
                elif season is None:
                    entities['race'] = race.text
                else:
                    refs = self.catalog.lookup_races(race.text, season)
                    if refs:
                        self._put('race', _Mention(race.start, race.end, race.text, refs), entities, issues)
                    else:
                        issues.append(EntityIssue('race', EntityIssueType.UNRECOGNIZED, race.text, message=f'No matching race in the dataset for {season}.'))
            elif circuits:
                # A circuit may host multiple races in the same season.
                refs = tuple(dict.fromkeys(r for m in circuits for c in m.refs for r in self.catalog.races_at_circuit(c.id, season)))
                if season is None:
                    entities['race'] = circuits[0].text
                elif refs:
                    self._put('race', _Mention(0, 0, circuits[0].text, refs), entities, issues)
                else:
                    issues.append(EntityIssue('race', EntityIssueType.UNRECOGNIZED, circuits[0].text, message=f'No matching race in the dataset for {season}.'))
        features = self._prediction_features(text, issues) if intent == Intent.PODIUM_PREDICTION else {}
        return EntityExtractionResult(entities=entities, issues=tuple(issues), prediction_features=features)

    def _single(self, slot, mentions, entities, issues):
        if not mentions:
            return
        unique = tuple(dict.fromkeys(r for m in mentions for r in m.refs))
        self._put(slot, _Mention(0, 0, ' / '.join(m.text for m in mentions), unique), entities, issues)
