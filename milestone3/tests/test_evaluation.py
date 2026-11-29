"""Evaluation logic tests on synthetic data, not the held-out questions."""
from types import SimpleNamespace

import pytest

from milestone3.evaluation.evaluate_intents import (
    BASELINE, calibrate, label, metrics, read_items, save_matrix, threshold_label,
)
from milestone3.evaluation.evaluate_entities import compare_case, summarize
from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.schemas import (
    ClassificationMethod, ClassificationResult, ClassificationStatus,
    EntityExtractionResult, EntityIssue, EntityIssueType, EntityRef, EntityType,
)

A = Intent.DRIVER_SEASON_PERFORMANCE
B = Intent.DRIVER_SEASON_PODIUMS


def scores(best=A, second=B, a=0.7, b=0.6):
    values = {i: -0.2 for i in Intent}
    values.update({best: a, second: b})
    return ClassificationResult(method=ClassificationMethod.EMBEDDING,
        status=ClassificationStatus.UNCERTAIN, best_score=a, second_best_score=b, scores=values)


def test_abstention_counts_as_error():
    m = metrics([A.value, A.value, B.value, B.value], [A.value, 'UNCERTAIN', A.value, B.value])
    assert m['accuracy'] == 0.5
    assert m['coverage'] == 0.75
    assert m['accepted_accuracy'] == pytest.approx(2/3)
    assert m['wrong_classifications'] == 1


def test_no_accepted_predictions():
    m = metrics([A.value], ['FOLLOW_UP'])
    assert m['accuracy'] == 0 and m['accepted_accuracy'] is None


def test_threshold_replay_checks_both_limits():
    r = scores()
    assert threshold_label(r, .55, .08) == A.value
    assert threshold_label(r, .75, .08) == 'UNCERTAIN'
    assert threshold_label(r, .55, .15) == 'UNCERTAIN'


def test_similarity_cannot_trigger_refusal():
    assert threshold_label(scores(Intent.OUT_OF_SCOPE, A), 0, 0) == 'UNCERTAIN'


def test_ties_abstain():
    assert threshold_label(scores(a=.7, b=.7), 0, 0) == 'UNCERTAIN'


def test_explicit_guards_are_preserved():
    refusal = ClassificationResult(ClassificationMethod.EMBEDDING, ClassificationStatus.CLASSIFIED, Intent.OUT_OF_SCOPE)
    follow = ClassificationResult(ClassificationMethod.EMBEDDING, ClassificationStatus.FOLLOW_UP)
    assert threshold_label(refusal, 1, 1) == Intent.OUT_OF_SCOPE.value
    assert threshold_label(follow, 1, 1) == 'FOLLOW_UP'


def test_calibration_prefers_development_accuracy():
    chosen, trials = calibrate([A.value, B.value], [scores(a=.48, b=.20), scores(B, A, .8, .2)])
    assert chosen['accuracy'] == 1
    assert chosen['min_score'] <= .48
    assert len(trials) == 72


def test_matrix_includes_abstentions(tmp_path):
    save_matrix(tmp_path, 'synthetic', [A.value, B.value], [A.value, 'UNCERTAIN'])
    assert (tmp_path / 'synthetic_confusion_matrix.png').stat().st_size > 0
    import csv
    with (tmp_path / 'synthetic_confusion_matrix.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert rows[1]['UNCERTAIN'] == '1'


def test_read_items_rejects_duplicate_ids(tmp_path):
    p = tmp_path / 'items.csv'
    p.write_text(f'id,question,intent\nX,q1,{A.value}\nX,q2,{B.value}\n')
    with pytest.raises(ValueError, match='Duplicate'):
        read_items(p)


def test_entity_metrics_distinguish_missing_and_null_slots():
    case = {'id': 'X', 'question': 'q', 'intent': A.value,
            'expected_entities': {'driver': 18, 'start_year': None}, 'expected_issues': [],
            'expected_prediction_features': {}}
    ref = EntityRef(EntityType.DRIVER, 18, 'Jenson Button')
    actual = EntityExtractionResult(entities={'driver': ref})
    row = compare_case(case, actual)
    assert not row['entities_correct'] and row['correct_slots'] == 1 and row['total_slots'] == 2
    assert summarize([row])['slot_accuracy'] == .5


def test_entity_metrics_check_issue_type_not_just_clarification():
    case = {'id': 'X', 'question': 'q', 'intent': A.value, 'expected_entities': {},
            'expected_issues': [{'slot': 'driver', 'type': 'AMBIGUOUS'}], 'expected_prediction_features': {}}
    actual = EntityExtractionResult(issues=(EntityIssue('driver', EntityIssueType.MISSING),))
    row = compare_case(case, actual)
    assert row['clarification_correct'] and not row['issues_correct']
    assert summarize([row])['full_case_accuracy'] == 0
