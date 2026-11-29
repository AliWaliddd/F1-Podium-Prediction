"""Data-integrity checks only: never classify or tune against the held-out set."""
import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from milestone3.preprocessing.entity_catalog import EntityCatalog
from milestone3.preprocessing.intents import Intent, get_intent_definition
from milestone3.preprocessing.schemas import EntityIssueType, EntityType
from milestone3.preprocessing.text_normalizer import normalize_alias

EVAL_DIR = Path(__file__).resolve().parents[1] / 'evaluation'


def read_split(name):
    with (EVAL_DIR / f'intent_{name}.csv').open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ['id', 'question', 'intent']
        return list(reader)


def entity_cases():
    return json.loads((EVAL_DIR / 'entity_test.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize('split, per_intent', [('dev', 3), ('test', 5)])
def test_intent_split_is_balanced(split, per_intent):
    rows = read_split(split)
    assert Counter(row['intent'] for row in rows) == {i.value: per_intent for i in Intent}
    assert all(row['id'] and normalize_alias(row['question']) for row in rows)
    assert len({row['id'] for row in rows}) == len(rows)
    assert len({normalize_alias(row['question']) for row in rows}) == len(rows)


def test_reference_dev_and_test_are_disjoint():
    examples = json.loads((EVAL_DIR / 'intent_examples.json').read_text(encoding='utf-8'))
    ref = {normalize_alias(q) for questions in examples.values() for q in questions}
    dev = {normalize_alias(r['question']) for r in read_split('dev')}
    test = {normalize_alias(r['question']) for r in read_split('test')}
    assert len(ref) == 72
    assert len(dev) == 36 and len(test) == 60
    assert not ref & dev and not ref & test and not dev & test


def test_split_ids_are_disjoint():
    assert not {r['id'] for r in read_split('dev')} & {r['id'] for r in read_split('test')}


def test_entity_cases_have_valid_slots_and_issue_types():
    cases = entity_cases()
    assert len(cases) == 24
    assert len({c['id'] for c in cases}) == len(cases)
    assert len({normalize_alias(c['question']) for c in cases}) == len(cases)
    assert {c['intent'] for c in cases} == {i.value for i in Intent if i != Intent.OUT_OF_SCOPE}
    for case in cases:
        definition = get_intent_definition(Intent(case['intent']))
        slots = set(definition.required_entities + definition.optional_entities)
        values = case['expected_entities']
        issues = case['expected_issues']
        assert set(values) <= slots
        assert all(i['slot'] in slots and EntityIssueType(i['type']) for i in issues)
        assert not set(values) & {i['slot'] for i in issues}
        assert set(definition.required_entities) <= set(values) | {i['slot'] for i in issues}
        if case['expected_prediction_features']:
            assert case['intent'] == Intent.PODIUM_PREDICTION.value
    assert {i['type'] for c in cases for i in c['expected_issues']} == {i.value for i in EntityIssueType}


def test_entity_gold_ids_exist_in_original_catalogue():
    catalog = EntityCatalog()
    kinds = {'driver': EntityType.DRIVER, 'second_driver': EntityType.DRIVER,
             'constructor': EntityType.CONSTRUCTOR, 'circuit': EntityType.CIRCUIT,
             'race': EntityType.RACE}
    for case in entity_cases():
        entities = case['expected_entities']
        for slot, value in entities.items():
            if slot in kinds:
                assert type(value) is int and catalog.get(kinds[slot], value) is not None, case['id']
            else:
                assert value is None or type(value) is int, case['id']
        if 'race' in entities:
            assert catalog.race_record(entities['race']).year == entities['season']


def test_entity_questions_are_separate_from_intent_evaluation():
    questions = {normalize_alias(c['question']) for c in entity_cases()}
    for split in ('dev', 'test'):
        assert not questions & {normalize_alias(r['question']) for r in read_split(split)}
