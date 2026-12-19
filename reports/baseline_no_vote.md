# Baseline: TF-IDF + logistic regression

Model: tfidf(word 1-2 + char_wb 3-5) + logistic regression (class_weight=balanced, alpha=0.1 i.e. C=10). Label: first topic (single-label).

Cleaning: clean.clean_corpus without step 5 (6 steps).

Data: 3733 clauses from 93 contracts. Dev (cross-validation): 2966 clauses / 76 contracts. Held-out test: 767 clauses / 17 contracts.

## Random clause split vs contract split

Same model, same dev data, 5-fold cross-validation; only the way folds are built differs. Scores are computed on pooled out-of-fold predictions. "Exact-text leak" is the share of validation clauses whose text appears word for word in the training folds. Macro-F1 averages over the topics that have at least one clause in the evaluated rows (in each fold for the fold std); a topic with no clause there would count as F1 = 0 without saying anything about the model.

| Evaluation | Clauses | Accuracy | Macro-F1 | Fold macro-F1 std | Exact-text leak |
|---|---|---|---|---|---|
| Random clause split (CV) | 2966 | 0.857 | 0.826 | 0.025 | 7.0% |
| Contract split (CV) | 2966 | 0.827 | 0.801 | 0.025 | 7.7% |
| Contract split (held-out test) | 767 | 0.819 | 0.785 | | 4.4% |
| Held-out test without near-copies of dev | 617 | 0.794 | 0.752 | | 0.0% |

Topics left out of held-out macro-F1 (no test clause): `changes`. Without near-copies: `changes`.

## Held-out test without near-copies of training clauses

Shops copy legal templates, so some test clauses have a near-copy in the dev (training) contracts even though no contract is on both sides. 150 of 767 test clauses (19.6%) have one (cosine similarity >= 0.9 of character 3-5-gram TF-IDF on `clean.dedup_key(text)`, the definition of notebook 01 section 7). The second held-out row scores the same model's predictions without them: the gap to the first row is the part of the test score that comes from recognizing copied templates.

## Per-topic F1 (contract split)

Sorted by support in the dev set.

| Topic | Support (dev) | F1 (CV) | Precision (CV) | Recall (CV) | F1 (test) | Support (test) | F1 (test, no near-copies) | Support (test, no near-copies) | F1 random split (CV) |
|---|---|---|---|---|---|---|---|---|---|
| payment | 491 | 0.84 | 0.83 | 0.84 | 0.90 | 148 | 0.89 | 118 | 0.89 |
| conclusionOfContract | 445 | 0.75 | 0.75 | 0.75 | 0.70 | 103 | 0.68 | 89 | 0.79 |
| withdrawal | 408 | 0.92 | 0.91 | 0.92 | 0.95 | 94 | 0.93 | 72 | 0.94 |
| delivery | 352 | 0.80 | 0.78 | 0.82 | 0.76 | 113 | 0.75 | 104 | 0.81 |
| warranty | 241 | 0.84 | 0.86 | 0.83 | 0.87 | 67 | 0.85 | 53 | 0.88 |
| liability | 163 | 0.86 | 0.86 | 0.85 | 0.88 | 40 | 0.86 | 34 | 0.85 |
| prices | 122 | 0.71 | 0.68 | 0.74 | 0.78 | 24 | 0.80 | 20 | 0.71 |
| applicability | 113 | 0.68 | 0.67 | 0.69 | 0.63 | 35 | 0.62 | 31 | 0.76 |
| personalData | 103 | 0.85 | 0.84 | 0.85 | 0.36 | 11 | 0.36 | 11 | 0.88 |
| retentionOfTitle | 97 | 0.95 | 0.94 | 0.96 | 0.94 | 26 | 0.95 | 10 | 0.94 |
| arbitration | 79 | 0.97 | 0.97 | 0.96 | 0.94 | 17 | 0.90 | 9 | 0.96 |
| applicableLaw | 67 | 0.84 | 0.89 | 0.81 | 0.78 | 19 | 0.71 | 15 | 0.87 |
| textStorage | 43 | 0.87 | 0.86 | 0.88 | 0.86 | 10 | 0.80 | 7 | 0.87 |
| placeOfJurisdiction | 39 | 0.91 | 0.90 | 0.92 | 0.90 | 10 | 0.86 | 7 | 0.92 |
| contractLanguage | 37 | 0.96 | 0.97 | 0.95 | 0.78 | 9 | 0.67 | 5 | 0.96 |
| description | 35 | 0.64 | 0.68 | 0.60 | 0.67 | 9 | 0.50 | 5 | 0.75 |
| intellectualProperty | 30 | 0.79 | 0.85 | 0.73 | 0.70 | 8 | 0.71 | 7 | 0.90 |
| disposal | 29 | 0.98 | 1.00 | 0.97 | 0.83 | 7 | 0.83 | 7 | 0.98 |
| severability | 27 | 0.88 | 0.92 | 0.85 | 0.93 | 7 | 0.89 | 4 | 0.91 |
| codeOfConduct | 23 | 0.85 | 1.00 | 0.74 | 0.67 | 6 | 0.57 | 5 | 0.83 |
| age | 13 | 0.57 | 0.75 | 0.46 | 0.67 | 4 | 0.67 | 4 | 0.45 |
| changes | 9 | 0.18 | 0.50 | 0.11 | n/a | 0 | n/a | 0 | 0.31 |

Runtime: 311.7 s for all fits on Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (Python 3.12.14, scikit-learn 1.10.0).
