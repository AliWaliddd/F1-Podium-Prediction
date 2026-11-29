"""Experimental v2 classifiers; original baseline modules stay unchanged."""
from dataclasses import replace
import re

from .embedding_classifier import EmbeddingClassifier
from .rule_classifier import RuleBasedClassifier, explicit_out_of_scope
from .intents import Intent
from .schemas import EntityType, ClassificationStatus
from .text_normalizer import normalize_text, normalize_alias


def extra_scope(text):
    """Explicit unsupported topics, never inferred from a low embedding score."""
    text = normalize_text(text)
    patterns = (
        r'\b(?:ingredients|lasagna|hotel rooms?|accommodation|social media|instagram|followers|television rights|broadcast rights|rights to televise|paddock pass|annual pass|ticket cost|ticket availability)\b',
        r'\b(?:capital city|exchange rate|movie recommendations|football scores|restaurant recommendations)\b',
    )
    return any(re.search(p, text) for p in patterns)


class ImprovedRuleClassifier(RuleBasedClassifier):
    """Add semantic paraphrase patterns; preserve baseline for comparison."""
    def classify(self, message):
        text = normalize_text(message)
        if extra_scope(text):
            return self._result(Intent.OUT_OF_SCOPE, 'Explicit unsupported topic (v2).')
        if explicit_out_of_scope(text) or self.is_follow_up(text):
            return super().classify(message)
        original = super().classify(message)
        if original.intent in (Intent.PODIUM_PREDICTION, Intent.OUT_OF_SCOPE):
            return original
        has = lambda p: bool(re.search(p, text))
        race = self._mentions(text, EntityType.RACE) or has(r'\b(?:grand prix|gp)\b')
        driver = self._mentions(text, EntityType.DRIVER)
        team = self._mentions(text, EntityType.CONSTRUCTOR)
        circuit = self._mentions(text, EntityType.CIRCUIT)
        candidates = set()
        if has(r'\b(?:pit[ -]?stops?|visit\w* to the pits|stops? in the pits)\b') and has(r'\b(?:fastest|quickest|shortest|minimum|smallest|least|lowest|best)\b'):
            candidates.add(Intent.FASTEST_PIT_STOP)
        if has(r'\b(?:grid|start(?:ing)? (?:slot|spot|position|rank)|their start)\b') and has(r'\b(?:climb\w*|gain\w*|improv\w*|made up|advance\w*|upward move|recover\w*|moved up)\b'):
            candidates.add(Intent.GRID_POSITION_GAINS)
        if team and has(r'\b(?:classified|dependab\w*|reliab\w*|completion|finish rate)\b'):
            candidates.add(Intent.CONSTRUCTOR_RELIABILITY)
        if has(r'\b(?:team[ -]?mates?|shared[ -]races?|shared a team|same team)\b') and has(r'\b(?:compare|ahead|in front|better|higher|beat|outfinish\w*|finishing record)\b'):
            candidates.add(Intent.TEAMMATE_COMPARISON)
        if driver and has(r'\bqualif\w*\b') and has(r'\b(?:first|first-place|fastest|top|topped|pole)\b') and not race:
            candidates.add(Intent.DRIVER_POLE_POSITIONS)
        if race and has(r'\b(?:who|which (?:drivers?|racers?)|name|identify|give|show|list|tell me)\b') and has(r'\b(?:victorious|winning driver|winner|won|podium|first,? second (?:and )?third|medal.position|top[ -]three)\b') and not has(r'\b(?:how many|how often|count|tally)\b'):
            candidates.add(Intent.RACE_PODIUM)
        if driver and has(r'\b(?:wins?|won|victor\w*|triumph\w*|finish(?:ed)? first|first.place finishes|chequered flag in first)\b') and not has(r'\b(?:qualif\w*|pit[ -]?stop|team[ -]?mate)\b'):
            if circuit and not has(r'\b(?:points|pts)\b') and (not race or has(r'\b(?:how many|how often|count|tally|times|number of)\b')):
                candidates.add(Intent.DRIVER_CIRCUIT_WINS)
            elif not race:
                candidates.add(Intent.DRIVER_SEASON_PERFORMANCE)
        if driver and not race and not circuit and has(r'\b(?:first three finishers|top[ -]3 finishes|top[ -]three finishes|podium record)\b'):
            candidates.add(Intent.DRIVER_SEASON_PODIUMS)
        if has(r'\b(?:driver entry roster|driver roster|entry roster|list of entrants|drivers? who took part|who took part as drivers|competitors raced)\b') and not race:
            candidates.add(Intent.SEASON_DRIVERS)
        if len(candidates) == 1:
            return self._result(next(iter(candidates)), 'Extended paraphrase rule (v2).')
        if len(candidates) > 1:
            return self._result(None, 'Conflicting extended rules (v2).', ClassificationStatus.UNCERTAIN)
        return original


class EntityMasker:
    """Replace known name spans with typed words; leave input for extraction intact."""
    def __init__(self, catalog):
        aliases = {}
        for kind in (EntityType.DRIVER, EntityType.CONSTRUCTOR, EntityType.CIRCUIT, EntityType.RACE):
            for alias, refs in catalog.alias_index(kind).items():
                if len(alias) < 3 or re.search(r'\d', alias):
                    continue
                if kind == EntityType.DRIVER and not any(alias == normalize_alias(r.name) or normalize_alias(r.name).endswith(' ' + alias) for r in refs):
                    continue
                if kind == EntityType.RACE and not alias.endswith((' grand prix', ' gp')):
                    continue
                if alias in {'race','driver','team','circuit','grand prix','points','hill','will','can','may','best','first','last','time','rose','bell','white','king','young','brown','green','black','power','speed','hunt','west','east','north','south','park','field','hall','hope','love','and','for','the','from','more','one','two','three','new','old','year','season'}:
                    continue
                aliases.setdefault(alias, kind.value)
        self.aliases = aliases
        self.pattern = re.compile(r'(?<!\w)(?:'+'|'.join(map(re.escape, sorted(aliases, key=lambda a:(-len(a),a))))+r')(?!\w)')

    def __call__(self, text):
        text = normalize_alias(text)
        text = self.pattern.sub(lambda m: ' '+self.aliases[m.group()]+' ', text)
        text = re.sub(r'\b(?:19|20|21)\d{2}\b', ' year ', text)
        return ' '.join(text.split())


class ImprovedEmbeddingClassifier(EmbeddingClassifier):
    def __init__(self, catalog=None, *, masked=False, **kwargs):
        from .entity_catalog import EntityCatalog
        catalog = catalog if catalog is not None else EntityCatalog()
        self.masker = EntityMasker(catalog) if masked else None
        super().__init__(catalog, **kwargs)

    def _encode(self, texts):
        return super()._encode([self.masker(t) for t in texts] if self.masker else texts)

    def classify(self, message):
        if extra_scope(message):
            from .schemas import ClassificationResult, ClassificationMethod
            return ClassificationResult(ClassificationMethod.EMBEDDING, ClassificationStatus.CLASSIFIED, Intent.OUT_OF_SCOPE, reason='Explicit unsupported topic (v2).')
        return super().classify(message)


class HybridClassifier:
    """Rule-first fallback. Preserve the actual deciding method in the result."""
    def __init__(self, rule, neural):
        self.rule, self.neural = rule, neural

    def classify(self, message):
        first = self.rule.classify(message)
        if first.status != ClassificationStatus.UNCERTAIN or 'Conflicting' in first.reason:
            return replace(first, reason='Hybrid rule stage: '+first.reason)
        second = self.neural.classify(message)
        return replace(second, reason='Hybrid neural fallback: '+second.reason)
