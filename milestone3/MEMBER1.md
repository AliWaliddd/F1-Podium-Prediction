# Member 1 — Intent classification and entity extraction

CSEN903 Formula 1 Graph-RAG Assistant, Milestone 3. This document covers Member 1 only; it is not the final team report or application README.

## Setup and execution

From the repository root, use Python 3.11 (tested locally on macOS ARM64, Python 3.11.18):

```sh
conda create -n f1-ms3 python=3.11 -y
conda activate f1-ms3
python -m pip install -r milestone3/requirements.txt
python -m pip check
python -m pytest milestone3/tests -v
RUN_MINILM_TESTS=1 python -m pytest milestone3/tests -v
```

The full suite returned 306 passing tests on the developer's MacBook, including the opt-in MiniLM tests. The initial model download needs network access; subsequent inference can use the cached model. Member 1 requires no Neo4j connection, API keys or GPU. The catalogue reads `drivers.csv`, `constructors.csv`, `circuits.csv`, and `races.csv` from `milestone2/` by default. Keep the original CSVs and graph schema unchanged. The model is `sentence-transformers/all-MiniLM-L6-v2`, executed on CPU.

## Design and files

| File under `milestone3/preprocessing/` | Responsibility |
|---|---|
| `intents.py` | Central intent labels, slots and routes |
| `schemas.py` | Typed classification, entity and preprocessing contracts |
| `text_normalizer.py` | Unicode, accent, case, whitespace and alias normalization |
| `entity_catalog.py` | Dataset-backed names, aliases, IDs, candidate sets and race editions |
| `rule_classifier.py` | Original rule-based classifier, contextual guards |
| `embedding_classifier.py` | Original reference-example cosine-similarity classifier, score and margin checks |
| `entity_extractor.py` | Explicit entities, date bounds and supported numerical prediction features |
| `entity_validator.py` | Required slots, ambiguity, invalid values and spelling suggestions |
| `pipeline.py` | Stateless classification, extraction, contextual merge, validation and routing |
| `optimized_classifier.py` | Expanded rules, optional entity masking and hybrid fallback |
| `deployment.py` | Production factory with selected hybrid and additional explicit scope guard |

The rule classifier is interpretable and fast but can miss paraphrases. MiniLM compares a question against cached reference embeddings; its highest similarity and margin over the next-best intent must meet thresholds. Low confidence is not evidence that a question is outside the supported scope. The hybrid first uses improved rules, falls back to neural classification on an uncertain non-conflicting rule result, and retains follow-up/conflict decisions. The deployment guard handles explicitly recognized unsupported topics before the hybrid.

## Intent contract for Member 2

The ten retrieval labels cover all seven assignment categories. Prediction and refusal are separate routes. Canonical entity references include `type`, `id` and `name`. The following slots are defined in `intents.py`.

| Intent | Required slots | Optional slots | Example |
|---|---|---|---|
| DRIVER_SEASON_PERFORMANCE | driver, season | — | How many points did Alonso earn in 2012? |
| DRIVER_SEASON_PODIUMS | driver, season | — | How many podiums did Leclerc get in 2022? |
| DRIVER_CIRCUIT_WINS | driver, circuit | start_year, end_year | How many wins did Vettel get at Monza before 2020? |
| CONSTRUCTOR_RELIABILITY | constructor, start_year, end_year | — | How reliable was Williams from 2014 to 2021? |
| TEAMMATE_COMPARISON | driver, second_driver | constructor, start_year, end_year | Who finished ahead more often, Norris or Ricciardo at McLaren? |
| RACE_PODIUM | race, season | — | Who won the 2023 Bahrain Grand Prix? |
| DRIVER_POLE_POSITIONS | driver, season | — | How many poles did Leclerc get in 2022? |
| GRID_POSITION_GAINS | race, season | — | Who gained the most grid places at the 2021 Italian GP? |
| FASTEST_PIT_STOP | race, season | — | What was the fastest pit stop at the 2023 Qatar GP? |
| SEASON_DRIVERS | season | — | Which drivers competed in 2007? |
| PODIUM_PREDICTION | driver | race, season, constructor, circuit | Predict Norris at the 2024 Miami GP with grid 3. |
| OUT_OF_SCOPE | — | — | Where can I buy a Ferrari team jacket? |

`season` is an integer; `start_year` and `end_year` are inclusive integer bounds or explicit `None` (unbounded). A missing key and a key set to `None` are not equivalent. A race reference identifies a specific edition by ID, not merely a Grand Prix name. Use the IDs from the entity objects in parameterized Cypher, e.g. `result.entities['driver'].id`. Never concatenate user text into Cypher. Handle absent optional filters and explicit unbounded endpoints deliberately. Member 2 must define template result columns, count semantics, empty-result detection, and race/season scope; Grand Prix points exclude sprints under the existing graph schema.

## Integration contract for Member 4

Instantiate once (e.g. `st.cache_resource`), not on every Streamlit rerun:

```python
from milestone3.preprocessing.deployment import create_deployed_pipeline
from milestone3.preprocessing.schemas import ProcessingStatus

pipeline = create_deployed_pipeline()
result = pipeline.process('How many podiums did Leclerc get in 2022?')
assert result.status == ProcessingStatus.READY
assert result.entities['driver'].id == 844
assert result.entities['season'] == 2022

follow = pipeline.process(
    'And in 2020?',
    cached_intent=result.intent,
    cached_entities=result.entities,
)
# follow.entities['driver'].id == 844; follow.entities['season'] == 2020
```

`process(message, *, cached_intent=None, cached_entities=None)` returns a `PreprocessingResult`. Use `.to_dict()` for the retrieval trace/log, keeping the typed objects for later `process()` calls. Do not pass deserialized dictionaries in place of `EntityRef` objects. The result includes `status`, `intent`, `entities`, `issues`, `clarification`, `classification`, and `prediction_features`. Classification carries method, status, intent, scores, margin and reason (neural scores are cosine similarities, not probabilities). The pipeline is stateless and does not modify supplied cache dictionaries.

| Status | Integration behavior |
|---|---|
| READY | Dispatch registered graph template with resolved entities. Save appropriate session context. |
| PREDICTION | Switch to prediction view and pass entities and explicit features. No model is run here. |
| NEEDS_CLARIFICATION | Show the clarification and any candidate entities; do not retrieve or score. Preserve pending context separately so the user's next reply can resolve it. |
| OUT_OF_SCOPE | Show an explicit knowledge-limit refusal, no retrieval trace, preserve prior cache. |

Member 4 owns session state, pending clarification turns and cache updates, UI, trace and logging. A year-only follow-up re-resolves a cached race ID to the new edition. A two-driver follow-up that cannot identify which driver to replace needs clarification. Do not overwrite the last successful cache with an out-of-scope result or unresolved entities. When handling a clarification answer, use the pending intent and compatible resolved context, and test the full conversation, including candidates, with actual UI state. The pipeline is not a complete conversation manager.

Prediction feature extraction supplies only explicitly mentioned numeric values (e.g. `grid_position`, `qualifying_position`, `driver_recent5_podium_rate`). It does not compute missing historical inputs, infer flags, set defaults, or guarantee a complete Milestone 1 feature vector. Member 2/4 must retain the exact original feature order, compute only leakage-safe pre-race values, validate ranges and show editable defaults as specified. Historical explanation facts must precede the scored race strictly. No model retraining belongs inside the application.

## Experiments and reproduction

Reference examples: 72 (six per intent). Development: 36 (three per intent). Initial held-out: 60 (five per intent). A fresh final holdout: 60 (five per intent), authored after the first error analysis. Entity evaluation: 24 cases with gold intents; it measures extraction/validation independently, not end-to-end chatbot accuracy. All 12 intent labels are represented, including prediction and out-of-scope. The held-out sets are distinct from the reference/development examples. The final holdout was not used for threshold tuning; it was used for classifier selection. Questions are curated, not a random sample of live user traffic.

Preserve the submitted baseline artifacts. To reproduce intent evaluation into a separate directory:

```sh
python -m milestone3.evaluation.evaluate_intents --output-dir milestone3/evaluation/results/reproduced_baseline
python -m milestone3.evaluation.evaluate_entities --output-dir milestone3/evaluation/results/reproduced_entities
python -m milestone3.evaluation.evaluate_final --output-dir milestone3/evaluation/results/reproduced_final
```

`evaluate_optimization` uses development data only and writes to `results/optimization_dev/`; archive that directory before rerunning it. `evaluate_final` reads the frozen `results/optimization_dev/selected_config.json` by default. The original entity extractor was updated after the baseline experiment, so rerunning entity evaluation with current code reproduces the corrected behavior rather than the initial 23/24 result. Keep the archived baseline output as evidence of the earlier run. Do not rerun experiments just to replace historical measurements. Record dependency versions (`python -m pip freeze`) separately if needed; platform-specific packages may differ.

### Results: original held-out set (60)

| Metric | Rule-based | MiniLM (calibrated baseline) |
|---|---:|---:|
| Correct | 32 | 37 |
| Strict accuracy | 53.33% | 61.67% |
| Macro F1 | 65.11% | 60.02% |
| Coverage | 56.67% | 93.33% |
| Accuracy among classified | 94.12% | 66.07% |
| Wrong classifications | 2 | 19 |
| Mean latency (ms) | 0.36 | 8.02 |

Baseline development neural accuracy improved from 27.78% to 47.22% after threshold calibration (score 0.35, margin 0.00). This zero margin is a baseline limitation, corrected by imposing a positive margin in optimized models. Improved development rules and hybrid each scored 36/36; optimized masked MiniLM scored 33/36. Development scores are not evidence of held-out generalization.

### Results: fresh final holdout (60)

| Metric | Original rules | Original MiniLM | Improved rules | Optimized MiniLM | Hybrid |
|---|---:|---:|---:|---:|---:|
| Correct | 33 | 33 | 37 | 38 | 40 |
| Strict accuracy | 55.00% | 55.00% | 61.67% | 63.33% | 66.67% |
| Macro F1 | 63.70% | 51.58% | 68.76% | 71.37% | 72.56% |
| Coverage | 60.00% | 95.00% | 66.67% | 68.33% | 71.67% |
| Accuracy among classified | 91.67% | 57.89% | 92.50% | 92.68% | 93.02% |
| Wrong classifications | 3 | 24 | 3 | 3 | 3 |
| Mean latency (ms) | 0.37 | 8.34 | 0.73 | 8.19 | 4.03 |

Strict accuracy counts abstentions as incorrect. Macro F1 is over the 12 intent classes. Coverage is the fraction assigned a label; accuracy among classified is conditional on acceptance. Latencies exclude initialization and warm-up. Consult the confusion matrices, per-intent metrics and predictions in `results/final_test/` and original `results/` for the report. Do not confuse classifier-only metrics with graph retrieval correctness or answer faithfulness.

### Entity results

Initial full-case accuracy: 23/24 (95.83%); slot accuracy 98.11%; clarification and feature accuracy 100%. After correcting the reversed year-range inconsistency, all metrics were 100% on the same 24 cases. This is a regression/improvement check, not a new independent estimate of extraction performance.

### Deployment choice and limitations

Deploy the rule-first hybrid with unmasked MiniLM fallback (minimum score 0.65, margin 0.12). It has the best strict accuracy and macro F1 of the five configurations on the same final set and made only three wrong predictions. It abstained on 17/60. Its 66.67% accuracy is for the evaluated hybrid, not the final deployment wrapper. The optimized standalone embedding uses masking, score 0.65 and margin 0.04.

Observed hybrid errors include circuit victories misclassified as season performance (Vettel at Singapore since 2011); grid gains misclassified as season drivers (2024 São Paulo GP); and a race podium phrased as "rostrum" misclassified as season drivers (2011 Chinese GP). These show the effect of unfamiliar phrasing and overlapping intent vocabulary. All five evaluated configurations missed the five final out-of-scope labels. The explicit deployment scope guard was added after inspection of that holdout; targeted regression tests passed, but no new independent accuracy or refusal-rate claim is made for the deployed wrapper. Unrecognized unsupported topics may still prompt clarification. Future work should assess a fresh external question set, improve coverage, and test full conversation/graph/LLM integration. The 306 tests are software verification, not 306 independent classification examples.

## Handover checklist

- Member 2: agree on all 10 graph intent/template mappings and required slots; test real Neo4j retrieval and actual empty results. Use the saved original model/preprocessing and pre-race features for prediction.
- Member 3: use graph/prediction outputs as the only factual context for answer generation; own LLM experiments and their evaluation.
- Member 4: use `create_deployed_pipeline()`, handle all four statuses, implement pending clarification state and cache retention, and test the full UI and log/trace. No session state is stored in Member 1's pipeline.
- Team: include the generated confusion matrices, tables, error analysis and limitations in the final report. Keep the GitHub repository private until the assignment's evaluation instructions require otherwise. Never commit credentials, tokens, local environments or caches.

Member 1 implementation and local verification are complete; full team integration and final report assembly are still pending.

## Phase 10 — Final hardening (post-evaluation)

The final audit revealed that unsupported filters could be dropped, circuit follow-ups could be mistaken for driver changes, unsupported prediction targets could route to the podium form, and ordinal grid inputs could be missed. The deployed pipeline now checks explicit circuit/GP and constructor restrictions against the selected template, rejects inconsistent race/circuit combinations, and asks for clarification instead of silently dropping detected filters. It also rejects explicit winner or exact finishing-position predictions. The validator recognizes when an explicit follow-up names a different entity type. The extractor supports ordinal grid and qualifying values, pole wording, all 17 explicitly named model inputs (including the four binary flags), and avoids interpreting a shorter circuit alias inside a full driver's name as a location. It does not infer flags or defaults; feature validation remains the prediction/interface responsibility.

`semantic_guards.py` contains targeted post-classification safeguards; the deployment scope guard also recognizes additional explicitly unsupported topics. These safeguards are conservative and do not provide exhaustive natural-language understanding. An unfamiliar or ambiguous question can still require clarification. Member 4 must execute retrieval only for `READY`, show clarification for `NEEDS_CLARIFICATION`, and not commit rejected/clarification scope changes to the last successful cache. The additional `scope` issue slot describes a question-level restriction rather than an entity field. No changes to the Neo4j schema or intent registry were made.

Regression suite in the audit environment: 335 passed, six opt-in real MiniLM tests skipped (35 additional tests). The existing 24-case entity evaluation was independently reproduced at 100% after the changes. Local full-suite verification remains necessary. These are targeted regression checks, not new independent accuracy measurements. The original and optimized classifiers, reference/dev/test datasets, frozen configurations, and recorded evaluation outputs were preserved. Report the 66.67% strict accuracy and 93.02% accepted accuracy for the measured hybrid, not as a fresh score for the hardened deployment.

Dependency versions reported from the original working Apple Silicon environment are recorded in `requirements-member1-macos-arm64.txt`. This is a direct-dependency snapshot, not a cross-platform transitive lockfile. Keep the shared requirements flexible for the rest of the team, and record the final resolved environment with `python -m pip freeze` if needed. No installation changes are required for Phase 10.
