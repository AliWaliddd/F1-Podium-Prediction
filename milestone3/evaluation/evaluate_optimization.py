"""Development-only v2 experiments. Does not read intent_test.csv."""
import json
from pathlib import Path
from statistics import mean

from milestone3.preprocessing.entity_catalog import EntityCatalog
from milestone3.preprocessing.rule_classifier import RuleBasedClassifier
from milestone3.preprocessing.embedding_classifier import EmbeddingClassifier
from milestone3.preprocessing.optimized_classifier import ImprovedRuleClassifier, ImprovedEmbeddingClassifier
from milestone3.preprocessing.schemas import ClassificationStatus
from .evaluate_intents import read_items, run_classifier, label, metrics, threshold_label, write_csv, EVAL_DIR

SCORES = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
MARGINS = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12)


def hybrid_labels(rule_results, neural_labels):
    return [label(r) if r.status != ClassificationStatus.UNCERTAIN or 'Conflicting' in r.reason else n
            for r, n in zip(rule_results, neural_labels)]


def main():
    output = EVAL_DIR / 'results' / 'optimization_dev'
    output.mkdir(parents=True, exist_ok=True)
    dev = read_items(EVAL_DIR / 'intent_dev.csv')
    gold = [r['intent'] for r in dev]
    catalog = EntityCatalog()
    old_rule, _ = run_classifier(RuleBasedClassifier(catalog), dev)
    rule, _ = run_classifier(ImprovedRuleClassifier(catalog), dev)
    old_neural, _ = run_classifier(EmbeddingClassifier(catalog, min_score=.35, min_margin=0), dev)
    summary = {name: metrics(gold, [label(r) for r in results]) for name, results in [('baseline_rule',old_rule), ('baseline_embedding',old_neural), ('improved_rule',rule)]}
    trials, candidates = [], []
    for masked in (False, True):
        neural = ImprovedEmbeddingClassifier(catalog, masked=masked)
        results, _ = run_classifier(neural, dev)
        for score in SCORES:
            for margin in MARGINS:
                labels = [threshold_label(r, score, margin) for r in results]
                for mode, predictions in [('embedding',labels), ('hybrid',hybrid_labels(rule,labels))]:
                    m = metrics(gold, predictions)
                    row = dict(mode=mode, masked=masked, min_score=score, min_margin=margin, **{k:m[k] for k in ('accuracy','macro_f1','coverage','accepted_accuracy','wrong_classifications')})
                    trials.append(row)
                    candidates.append((row,m))
    def rank(item):
        r, _ = item
        return (-r['accuracy'], r['wrong_classifications'], -r['min_margin'], -r['min_score'], r['masked'])
    selected = {}
    for mode in ('embedding','hybrid'):
        row, m = min((i for i in candidates if i[0]['mode']==mode), key=rank)
        selected[mode] = row
        summary['best_'+mode] = m
    write_csv(output/'trials.csv', trials)
    (output/'development_metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (output/'selected_config.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
    for name,m in summary.items():
        print(f'{name}: {m["correct"]}/{m["n"]} | accuracy={m["accuracy"]:.2%} | wrong={m["wrong_classifications"]} | coverage={m["coverage"]:.2%}')
    print(json.dumps(selected,indent=2))
    print('Development results:',output)

if __name__ == '__main__':
    main()
