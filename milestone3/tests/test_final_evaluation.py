"""Integrity and synthetic evaluator tests; never classify the final holdout."""
import json
import pytest
from milestone3.evaluation.evaluate_final import check_holdout, load_config, evaluate
from milestone3.evaluation.evaluate_intents import EVAL_DIR, read_items
from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.schemas import ClassificationResult, ClassificationMethod, ClassificationStatus


def test_fresh_holdout_integrity():
    rows = read_items(EVAL_DIR/'intent_final_test.csv')
    old = read_items(EVAL_DIR/'intent_dev.csv') + read_items(EVAL_DIR/'intent_test.csv')
    examples = json.loads((EVAL_DIR/'intent_examples.json').read_text(encoding='utf-8'))
    check_holdout(rows, old, examples)


def test_duplicate_holdout_rejected():
    rows = read_items(EVAL_DIR/'intent_final_test.csv')
    with pytest.raises(ValueError):
        check_holdout(rows, [rows[0]], {})


def config(margin):
    return {mode: dict(mode=mode, masked=True, min_score=.65, min_margin=margin) for mode in ('embedding','hybrid')}


def test_frozen_config(tmp_path):
    p = tmp_path/'config.json'
    p.write_text(json.dumps(config(.04)))
    assert load_config(p)['embedding']['min_margin'] == .04


def test_zero_margin_rejected(tmp_path):
    p = tmp_path/'config.json'
    p.write_text(json.dumps(config(0)))
    with pytest.raises(ValueError):
        load_config(p)


def test_synthetic_evaluator(tmp_path):
    class Stub:
        def classify(self, question):
            return ClassificationResult(ClassificationMethod.RULE_BASED, ClassificationStatus.CLASSIFIED, Intent.RACE_PODIUM)
    rows = [dict(id='SYN-1', question='synthetic A', intent=Intent.RACE_PODIUM.value), dict(id='SYN-2', question='synthetic B', intent=Intent.SEASON_DRIVERS.value)]
    result = evaluate({'stub': Stub()}, rows, tmp_path)
    assert result['stub']['accuracy'] == .5
    assert result['stub']['wrong_classifications'] == 1
    assert (tmp_path/'stub_confusion_matrix.png').is_file()
    assert (tmp_path/'comparison.csv').is_file()
    assert (tmp_path/'intent_errors.csv').read_text().count('SYN-2') == 1
