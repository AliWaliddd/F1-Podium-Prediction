"""Calibrate on development data only, then compare on the held-out test set.
Run from repository root: python -m milestone3.evaluation.evaluate_intents
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from milestone3.preprocessing.embedding_classifier import EmbeddingClassifier
from milestone3.preprocessing.entity_catalog import EntityCatalog
from milestone3.preprocessing.intents import Intent
from milestone3.preprocessing.rule_classifier import RuleBasedClassifier
from milestone3.preprocessing.schemas import ClassificationStatus

EVAL_DIR = Path(__file__).resolve().parent
LABELS = [i.value for i in Intent]
ABSTENTIONS = ['UNCERTAIN', 'FOLLOW_UP']
ALL_LABELS = LABELS + ABSTENTIONS
BASELINE = (0.55, 0.08)
SCORE_GRID = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
MARGIN_GRID = (0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15)


def read_items(path: Path) -> list[dict]:
    with path.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(not r.get('id') or not r.get('question') or r.get('intent') not in LABELS for r in rows):
        raise ValueError(f'Invalid intent dataset: {path}')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f'Duplicate item IDs: {path}')
    return rows


def label(result) -> str:
    if result.status == ClassificationStatus.CLASSIFIED:
        if result.intent is None:
            raise ValueError('Classified result missing intent')
        return result.intent.value
    return result.status.value


def threshold_label(result, min_score: float, min_margin: float) -> str:
    """Replay embedding threshold decisions on development scores only.

    Explicit scope/follow-up guards have no scores and retain their result.
    The out-of-scope embedding winner cannot establish refusal by similarity.
    """
    if not result.scores:
        return label(result)
    ranked = sorted(result.scores, key=result.scores.get, reverse=True)
    best, second = ranked[:2]
    score = result.scores[best]
    margin = score - result.scores[second]
    if best == Intent.OUT_OF_SCOPE or score < min_score or margin <= 1e-12 or margin < min_margin:
        return 'UNCERTAIN'
    return best.value


def metrics(gold: list[str], predictions: list[str]) -> dict:
    if not gold or len(gold) != len(predictions):
        raise ValueError('Gold and predictions must be nonempty and aligned')
    if any(g not in LABELS for g in gold) or any(p not in ALL_LABELS for p in predictions):
        raise ValueError('Unexpected evaluation label')
    report = classification_report(gold, predictions, labels=LABELS, output_dict=True, zero_division=0)
    accepted = sum(p in LABELS for p in predictions)
    correct = sum(g == p for g, p in zip(gold, predictions))
    return {
        'n': len(gold), 'correct': correct,
        'accuracy': float(accuracy_score(gold, predictions)),
        'macro_precision': report['macro avg']['precision'],
        'macro_recall': report['macro avg']['recall'],
        'macro_f1': report['macro avg']['f1-score'],
        'coverage': accepted / len(gold),
        'clarification_rate': (len(gold) - accepted) / len(gold),
        'accepted_accuracy': correct / accepted if accepted else None,
        'wrong_classifications': accepted - correct,
        'per_intent': {k: report[k] for k in LABELS},
    }


def calibrate(gold, results):
    """Maximize strict dev accuracy, then minimize wrong accepted labels.

    Remaining ties prefer thresholds closer to the original defaults; the
    last tie-break is deterministic. No held-out questions are used here.
    """
    trials = []
    for score in SCORE_GRID:
        for margin in MARGIN_GRID:
            predicted = [threshold_label(r, score, margin) for r in results]
            m = metrics(gold, predicted)
            trials.append({'min_score': score, 'min_margin': margin,
                           **{k: m[k] for k in ('accuracy', 'coverage', 'wrong_classifications', 'macro_f1')}})
    def rank(row):
        distance = abs(row['min_score'] - BASELINE[0]) + abs(row['min_margin'] - BASELINE[1])
        return (-row['accuracy'], row['wrong_classifications'], round(distance, 10), -row['min_score'], -row['min_margin'])
    return min(trials, key=rank), trials


def run_classifier(classifier, rows):
    results, latency = [], []
    for row in rows:
        started = time.perf_counter()
        results.append(classifier.classify(row['question']))
        latency.append((time.perf_counter() - started) * 1000)
    return results, latency


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_matrix(output, name, gold, predictions):
    matrix = confusion_matrix(gold, predictions, labels=ALL_LABELS)[:len(LABELS), :]
    write_csv(output / f'{name}_confusion_matrix.csv', [
        {'actual': intent, **dict(zip(ALL_LABELS, map(int, row)))} for intent, row in zip(LABELS, matrix)
    ])
    fig, ax = plt.subplots(figsize=(15, 10))
    image = ax.imshow(matrix, cmap='Blues', vmin=0, aspect='auto')
    fig.colorbar(image, ax=ax, fraction=0.025)
    ax.set_xticks(range(len(ALL_LABELS)), ALL_LABELS, rotation=50, ha='right', fontsize=9)
    ax.set_yticks(range(len(LABELS)), LABELS, fontsize=9)
    ax.set(xlabel='Predicted label or abstention', ylabel='Gold intent', title=f'{name.replace("_", " ").title()} — held-out intent confusion matrix')
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            ax.text(j, i, str(count), ha='center', va='center', color='white' if count > matrix.max() / 2 else 'black', fontsize=9)
    fig.tight_layout()
    fig.savefig(output / f'{name}_confusion_matrix.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=EVAL_DIR / 'results')
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    dev_path, test_path = EVAL_DIR / 'intent_dev.csv', EVAL_DIR / 'intent_test.csv'
    dev = read_items(dev_path)
    catalog = EntityCatalog()
    rule = RuleBasedClassifier(catalog)
    neural = EmbeddingClassifier(catalog, min_score=BASELINE[0], min_margin=BASELINE[1])
    dev_gold = [r['intent'] for r in dev]
    dev_rule, _ = run_classifier(rule, dev)
    dev_neural, _ = run_classifier(neural, dev)
    baseline = metrics(dev_gold, [label(r) for r in dev_neural])
    assert [label(r) for r in dev_neural] == [threshold_label(r, *BASELINE) for r in dev_neural], 'Threshold replay mismatch'
    chosen, trials = calibrate(dev_gold, dev_neural)
    neural.min_score, neural.min_margin = chosen['min_score'], chosen['min_margin']
    write_csv(output / 'threshold_calibration.csv', trials)
    print(f'Development: {len(dev)} questions; selected score={neural.min_score:.2f}, margin={neural.min_margin:.2f}', flush=True)
    print(f'Neural development accuracy: {baseline["accuracy"]:.2%} -> {chosen["accuracy"]:.2%}', flush=True)
    # Thresholds are frozen before accessing held-out items.
    test = read_items(test_path)
    if {r['id'] for r in dev} & {r['id'] for r in test}:
        raise ValueError('Development and test IDs overlap')
    gold = [r['intent'] for r in test]
    summary = {
        'methodology': 'Development-only threshold grid search; strict accuracy counts abstentions as incorrect. Test results are comparison only, not used to tune thresholds.',
        'model': neural.model_name,
        'dataset_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (dev_path, test_path, EVAL_DIR / 'intent_examples.json')},
        'development': {'rule_based': metrics(dev_gold, [label(r) for r in dev_rule]),
                        'embedding_baseline': baseline,
                        'embedding_calibrated': metrics(dev_gold, [threshold_label(r, neural.min_score, neural.min_margin) for r in dev_neural])},
        'thresholds': {'min_score': neural.min_score, 'min_margin': neural.min_margin},
        'test': {},
    }
    predictions = []
    for name, classifier in [('rule_based', rule), ('embedding', neural)]:
        results, elapsed = run_classifier(classifier, test)
        predicted = [label(r) for r in results]
        m = metrics(gold, predicted)
        m['mean_latency_ms'] = mean(elapsed)
        summary['test'][name] = m
        save_matrix(output, name, gold, predicted)
        for item, result, pred, ms in zip(test, results, predicted, elapsed):
            predictions.append({'method': name, 'id': item['id'], 'question': item['question'],
                                'gold': item['intent'], 'prediction': pred, 'correct': pred == item['intent'],
                                'status': result.status.value, 'best_score': result.best_score,
                                'margin': result.margin, 'reason': result.reason, 'latency_ms': ms})
        print(f'{name}: {m["correct"]}/{m["n"]} correct | accuracy={m["accuracy"]:.2%} | macro F1={m["macro_f1"]:.4f} | coverage={m["coverage"]:.2%} | mean latency={m["mean_latency_ms"]:.2f} ms', flush=True)
    write_csv(output / 'intent_predictions.csv', predictions)
    errors = [r for r in predictions if not r['correct']]
    if errors:
        write_csv(output / 'intent_errors.csv', errors)
    else:
        (output / 'intent_errors.csv').write_text(','.join(predictions[0]) + '\n', encoding='utf-8')
    (output / 'intent_metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Artifacts saved in {output}')


if __name__ == '__main__':
    main()
