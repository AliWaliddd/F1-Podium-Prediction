"""Regression tests for missing slots, clarification and safe typo suggestions."""
import pytest
from dataclasses import replace

from milestone3.preprocessing.entity_catalog import EntityCatalog
from milestone3.preprocessing.entity_extractor import EntityExtractor
from milestone3.preprocessing.entity_validator import EntityValidator, format_clarification
from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.schemas import EntityExtractionResult, EntityIssue, EntityIssueType, EntityRef, EntityType


@pytest.fixture(scope='module')
def catalog():
    return EntityCatalog()


@pytest.fixture(scope='module')
def validator(catalog):
    return EntityValidator(catalog)


@pytest.fixture(scope='module')
def extractor(catalog):
    return EntityExtractor(catalog)


def run(validator, extractor, message, intent):
    return validator.validate(intent, validator.annotate_unknown_mentions(message, intent, extractor.extract(message, intent)))


@pytest.mark.parametrize('question,intent', [
    ('How many podiums did Leclerc get in 2022?', Intent.DRIVER_SEASON_PODIUMS),
    ('How reliable was Mercedes before 2020?', Intent.CONSTRUCTOR_RELIABILITY),
    ('How reliable was redbull since 2014?', Intent.CONSTRUCTOR_RELIABILITY),
    ('How many wins did Vettel have at Monza?', Intent.DRIVER_CIRCUIT_WINS),
    ('Who finished ahead more often, Norris or Ricciardo at McLaren?', Intent.TEAMMATE_COMPARISON),
    ('Who won the 2024 Miami GP?', Intent.RACE_PODIUM),
    ('Predict Norris at the 2024 Miami GP.', Intent.PODIUM_PREDICTION),
    ('Predict Norris with grid 3.', Intent.PODIUM_PREDICTION),
    ('Which drivers competed in 2025?', Intent.SEASON_DRIVERS),
])
def test_ready_questions(validator, extractor, question, intent):
    result = run(validator, extractor, question, intent)
    assert not result.issues
    assert format_clarification(result.issues) is None


@pytest.mark.parametrize('question,intent,missing', [
    ('How many podiums did Leclerc get?', Intent.DRIVER_SEASON_PODIUMS, {'season'}),
    ('How many podiums in 2022?', Intent.DRIVER_SEASON_PODIUMS, {'driver'}),
    ('How reliable was Mercedes?', Intent.CONSTRUCTOR_RELIABILITY, {'start_year', 'end_year'}),
    ('Who won the Miami GP?', Intent.RACE_PODIUM, {'season'}),
    ('Compare Norris', Intent.TEAMMATE_COMPARISON, {'second_driver'}),
])
def test_missing_slots(validator, extractor, question, intent, missing):
    r = run(validator, extractor, question, intent)
    assert {i.slot for i in r.issues if i.type == EntityIssueType.MISSING} == missing
    assert len(r.issues) == len(missing)
    assert format_clarification(r.issues)


def test_ambiguous_driver_and_stale_cache(validator, extractor, catalog):
    intent = Intent.DRIVER_SEASON_PODIUMS
    r = extractor.extract('How many podiums did Schumacher get in 2002?', intent)
    r = replace(r, entities={**r.entities, 'driver': catalog.get(EntityType.DRIVER, 844)})
    r = validator.validate(intent, r)
    assert 'driver' not in r.entities
    assert len(r.issues) == 1 and r.issues[0].type == EntityIssueType.AMBIGUOUS
    assert 'Michael Schumacher' in format_clarification(r.issues)
    assert len(r.issues[0].candidates) == 3


@pytest.mark.parametrize('question,slot,name,intent', [
    ('How many podiums did Leclarc get in 2022?', 'driver', 'Charles Leclerc', Intent.DRIVER_SEASON_PODIUMS),
    ('How reliable was Mercedez in 2022?', 'constructor', 'Mercedes', Intent.CONSTRUCTOR_RELIABILITY),
    ('How many wins did Vettel have at Monzza before 2020?', 'circuit', 'Autodromo Nazionale di Monza', Intent.DRIVER_CIRCUIT_WINS),
    ('What about Leclarc?', 'driver', 'Charles Leclerc', Intent.DRIVER_SEASON_PODIUMS),
])
def test_typo_suggestions_never_accept(validator, extractor, question, slot, name, intent):
    r = run(validator, extractor, question, intent)
    issue = next(i for i in r.issues if i.slot == slot)
    assert issue.type == EntityIssueType.UNRECOGNIZED
    assert name in {c.name for c in issue.candidates}
    assert slot not in r.entities
    assert 'Did you mean:' in format_clarification(r.issues)


def test_unknown_not_inherited(validator, extractor, catalog):
    intent = Intent.DRIVER_SEASON_PODIUMS
    q = 'How many podiums did Zzzunknown get in 2022?'
    r = validator.annotate_unknown_mentions(q, intent, extractor.extract(q, intent))
    assert r.issues[0].type == EntityIssueType.UNRECOGNIZED
    r = validator.validate(intent, replace(r, entities={**r.entities, 'driver': catalog.get(EntityType.DRIVER, 844)}))
    assert 'driver' not in r.entities
    assert not r.issues[0].candidates


@pytest.mark.parametrize('q', ['And in 2020?', 'How many points did he score in 2019?', 'What about in 2020?'])
def test_contextual_followup_not_typo(validator, extractor, q):
    intent = Intent.DRIVER_SEASON_PERFORMANCE
    r = validator.annotate_unknown_mentions(q, intent, extractor.extract(q, intent))
    assert not r.issues


def test_resolve_deferred_race(validator):
    r = validator.validate(Intent.RACE_PODIUM, EntityExtractionResult({'race': 'miami gp', 'season': 2024}))
    assert r.entities['race'].id == 1126 and not r.issues


def test_deferred_circuit_ambiguous_race(validator):
    r = validator.validate(Intent.RACE_PODIUM, EntityExtractionResult({'race': 'silverstone', 'season': 2020}))
    assert r.issues[0].type == EntityIssueType.AMBIGUOUS
    assert {c.id for c in r.issues[0].candidates} == {1034, 1035}


def test_no_race_for_year(validator):
    r = validator.validate(Intent.RACE_PODIUM, EntityExtractionResult({'race': 'miami gp', 'season': 2025}))
    assert r.issues[0].type == EntityIssueType.UNRECOGNIZED
    assert '2025' in format_clarification(r.issues)


def test_race_season_mismatch(validator, catalog):
    r = validator.validate(Intent.RACE_PODIUM, EntityExtractionResult({'race': catalog.get(EntityType.RACE, 1126), 'season': 2023}))
    assert 'race' not in r.entities and r.issues[0].type == EntityIssueType.INVALID


@pytest.mark.parametrize('value', [None, True, '2022', 22])
def test_invalid_season(validator, value):
    r = validator.validate(Intent.SEASON_DRIVERS, EntityExtractionResult({'season': value}))
    assert r.issues[0].type == EntityIssueType.INVALID
    assert 'season' not in r.entities


def test_duplicate_teammates(validator, catalog):
    d = catalog.get(EntityType.DRIVER, 846)
    r = validator.validate(Intent.TEAMMATE_COMPARISON, EntityExtractionResult({'driver': d, 'second_driver': d}))
    assert r.issues[0].slot == 'second_driver'
    assert r.issues[0].type == EntityIssueType.INVALID


def test_invalid_canonical_ref(validator):
    r = validator.validate(Intent.DRIVER_SEASON_PODIUMS, EntityExtractionResult({'driver': EntityRef(EntityType.DRIVER, 99999, 'Fake'), 'season': 2022}))
    assert r.issues[0].type == EntityIssueType.INVALID


def test_out_of_scope_drops_extraction(validator):
    r = validator.validate(Intent.OUT_OF_SCOPE, EntityExtractionResult({'season': 2022}, (EntityIssue('driver', EntityIssueType.MISSING),)))
    assert not r.entities and not r.issues


def test_invalid_range(validator, catalog):
    r = validator.validate(Intent.CONSTRUCTOR_RELIABILITY, EntityExtractionResult({'constructor': catalog.get(EntityType.CONSTRUCTOR, 9), 'start_year': 2020, 'end_year': 2010}))
    assert r.issues[0].type == EntityIssueType.INVALID


def test_fuzzy_race_filtered_by_season(validator):
    candidates = validator.suggest('race', 'miamii gp', 2024)
    assert candidates and candidates[0].id == 1126
    assert all(validator.catalog.race_record(c.id).year == 2024 for c in candidates)
    assert not validator.suggest('race', 'miamii gp')
