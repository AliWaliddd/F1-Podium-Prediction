"""Compare frozen classifiers on the new holdout. No tuning is performed."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from milestone3.preprocessing.entity_catalog import EntityCatalog
from milestone3.preprocessing.rule_classifier import RuleBasedClassifier
from milestone3.preprocessing.embedding_classifier import EmbeddingClassifier
from milestone3.preprocessing.optimized_classifier import (
    ImprovedRuleClassifier, ImprovedEmbeddingClassifier, HybridClassifier,
)
from milestone3.preprocessing.text_normalizer import normalize_text
from .evaluate_intents import EVAL_DIR, LABELS, read_items, run_classifier, label, metrics, save_matrix, write_csv


def load_config(path):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    for mode in ('embedding', 'hybrid'):
        row = config[mode]
        if row['mode'] != mode or type(row['masked']) is not bool:
            raise ValueError(f'Invalid configuration: {mode}')
        score, margin = row['min_score'], row['min_margin']
        if not (math.isfinite(score) and 0 <= score <= 1 and math.isfinite(margin) and 0 < margin <= 2):
            raise ValueError(f'Invalid frozen thresholds: {mode}')
    return config


def check_holdout(rows, previous_rows, examples):
    from collections import Counter
    counts = Counter(r['intent'] for r in rows)
    if counts != {k: 5 for k in LABELS}:
        raise ValueError('Final holdout must have exactly five questions per label.')
    ids = {r['id'] for r in rows}
    texts = {normalize_text(r['question']) for r in rows}
    if len(ids) != len(rows) or len(texts) != len(rows):
        raise ValueError('Duplicated final items.')
    if ids.intersection(r['id'] for r in previous_rows):
        raise ValueError('Final IDs overlap prior datasets.')
    old = {normalize_text(r['question']) for r in previous_rows}
    old.update(normalize_text(q) for qs in examples.values() for q in qs)
    if texts & old:
        raise ValueError('Final questions duplicate prior questions or reference examples.')


def evaluate(classifiers, rows, output):
    gold = [r['intent'] for r in rows]
    summary, predictions = {}, []
    for name, classifier in classifiers.items():
        # Warm-up excluded from timings; initial model loading also excluded.
        classifier.classify('How many podiums did Leclerc get in 2022?')
        results, elapsed = run_classifier(classifier, rows)
        predicted = [label(r) for r in results]
        m = metrics(gold, predicted)
        m['mean_latency_ms'] = mean(elapsed)
        summary[name] = m
        save_matrix(output, name, gold, predicted)
        for item, result, pred, ms in zip(rows, results, predicted, elapsed):
            predictions.append(dict(method=name, id=item['id'], question=item['question'],
                                    gold=item['intent'], prediction=pred, correct=pred == item['intent'],
                                    status=result.status.value, deciding_method=result.method.value,
                                    best_score=result.best_score, margin=result.margin, reason=result.reason,
                                    latency_ms=ms))
        print(f'{name}: {m["correct"]}/{m["n"]} | accuracy={m["accuracy"]:.2%} | coverage={m["coverage"]:.2%} | wrong={m["wrong_classifications"]} | macro F1={m["macro_f1"]:.4f} | mean latency={m["mean_latency_ms"]:.2f} ms', flush=True)
    write_csv(output/'intent_predictions.csv', predictions)
    with (output/'intent_errors.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(p for p in predictions if not p['correct'])
    write_csv(output/'comparison.csv', [dict(method=name, **{k:v for k,v in m.items() if k != 'per_intent'}) for name,m in summary.items()])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=EVAL_DIR/'results'/'final_test')
    parser.add_argument('--config', type=Path, default=EVAL_DIR/'results'/'optimization_dev'/'selected_config.json')
    args = parser.parse_args()
    config = load_config(args.config)
    # The original calibrated settings are the historical baseline, not a deployment recommendation.
    baseline = json.loads((EVAL_DIR/'results'/'intent_metrics.json').read_text(encoding='utf-8'))['thresholds']
    catalog = EntityCatalog()
    rule = ImprovedRuleClassifier(catalog)
    def neural(row):
        return ImprovedEmbeddingClassifier(catalog, masked=row['masked'], min_score=row['min_score'], min_margin=row['min_margin'])
    classifiers = {
        'baseline_rule': RuleBasedClassifier(catalog),
        'baseline_embedding': EmbeddingClassifier(catalog, **baseline),
        'improved_rule': rule,
        'optimized_embedding': neural(config['embedding']),
        'hybrid': HybridClassifier(rule, neural(config['hybrid'])),
    }
    # Freeze configurations before opening the holdout.
    final_path = EVAL_DIR/'intent_final_test.csv'
    previous_paths = [EVAL_DIR/'intent_dev.csv', EVAL_DIR/'intent_test.csv']
    example_path = EVAL_DIR/'intent_examples.json'
    rows = read_items(final_path)
    check_holdout(rows, [r for p in previous_paths for r in read_items(p)], json.loads(example_path.read_text(encoding='utf-8')))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        'methodology': 'Fresh 60-item holdout authored after baseline analysis; no tuning on final items. Strict accuracy includes abstentions as incorrect. All classifiers receive identical items. Latencies exclude model loading and warm-up.',
        'baseline_thresholds': baseline,
        'frozen_configuration': config,
        'sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [final_path,*previous_paths,example_path,args.config]},
        'test': evaluate(classifiers, rows, output),
    }
    (output/'final_metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Final results:', output)


if __name__ == '__main__':
    main()
