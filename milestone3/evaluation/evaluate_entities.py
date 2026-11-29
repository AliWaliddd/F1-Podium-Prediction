"""Evaluate extraction + validation independently, using the gold intent."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from milestone3.preprocessing.entity_catalog import EntityCatalog
from milestone3.preprocessing.entity_extractor import EntityExtractor
from milestone3.preprocessing.entity_validator import EntityValidator
from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.schemas import EntityRef
from milestone3.evaluation.evaluate_intents import write_csv

EVAL_DIR = Path(__file__).resolve().parent


def canonical_entities(entities):
    return {key: value.id if isinstance(value, EntityRef) else value for key, value in entities.items()}


def compare_case(case, result):
    expected = case['expected_entities']
    actual = canonical_entities(result.entities)
    gold_issues = {(i['slot'], i['type']) for i in case['expected_issues']}
    actual_issues = {(i.slot, i.type.value) for i in result.issues}
    slots = set(expected) | set(actual)
    correct_slots = sum(s in expected and s in actual and expected[s] == actual[s] for s in slots)
    return {
        'id': case['id'], 'question': case['question'], 'intent': case['intent'],
        'entities_correct': expected == actual,
        'issues_correct': gold_issues == actual_issues,
        'clarification_correct': bool(gold_issues) == bool(actual_issues),
        'features_correct': case['expected_prediction_features'] == result.prediction_features,
        'correct_slots': correct_slots, 'total_slots': len(slots),
        'expected_entities': json.dumps(expected, sort_keys=True, ensure_ascii=False),
        'actual_entities': json.dumps(actual, sort_keys=True, ensure_ascii=False),
        'expected_issues': json.dumps(sorted(gold_issues)),
        'actual_issues': json.dumps(sorted(actual_issues)),
        'expected_features': json.dumps(case['expected_prediction_features'], sort_keys=True),
        'actual_features': json.dumps(result.prediction_features, sort_keys=True),
    }


def summarize(rows):
    if not rows:
        raise ValueError('Empty entity evaluation set')
    n = len(rows)
    keys = ('entities_correct', 'issues_correct', 'clarification_correct', 'features_correct')
    total_slots = sum(r['total_slots'] for r in rows)
    return {'n': n, **{k.replace('_correct', '_accuracy'): sum(r[k] for r in rows) / n for k in keys},
            'slot_accuracy': sum(r['correct_slots'] for r in rows) / total_slots if total_slots else None,
            'full_case_accuracy': sum(all(r[k] for k in keys) for r in rows) / n,
            'methodology': 'Gold intent supplied; exact entity dictionaries including explicit null endpoints, issue slot/type sets, and prediction features. No classifier or session cache.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=EVAL_DIR / 'results')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = json.loads((EVAL_DIR / 'entity_test.json').read_text(encoding='utf-8'))
    catalog = EntityCatalog()
    extractor, validator = EntityExtractor(catalog), EntityValidator(catalog)
    rows = []
    for case in cases:
        intent = Intent(case['intent'])
        extracted = extractor.extract(case['question'], intent)
        annotated = validator.annotate_unknown_mentions(case['question'], intent, extracted)
        result = validator.validate(intent, annotated)
        rows.append(compare_case(case, result))
    summary = summarize(rows)
    write_csv(args.output_dir / 'entity_predictions.csv', rows)
    (args.output_dir / 'entity_metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(f'Artifacts saved in {args.output_dir}')


if __name__ == '__main__':
    main()
