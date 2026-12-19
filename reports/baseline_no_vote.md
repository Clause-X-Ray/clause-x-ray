# Baseline: TF-IDF + logistic regression

Model: tfidf(word 1-2 + char_wb 3-5) + logistic regression (class_weight=balanced, alpha=0.1 i.e. C=10). Label: first topic (single-label).

Cleaning: clean.clean_corpus without step 5 (6 steps).

Data: 3733 clauses from 93 contracts. Dev (cross-validation): 2966 clauses / 76 contracts. Held-out test: 767 clauses / 17 contracts.

## Random clause split vs contract split

Same model, same dev data, 5-fold cross-validation; only the way folds are built differs. Scores are computed on pooled out-of-fold predictions. "Exact-text leak" is the share of validation clauses whose text appears word for word in the training folds.

| Evaluation | Accuracy | Macro-F1 | Fold macro-F1 std | Exact-text leak |
|---|---|---|---|---|
| Random clause split (CV) | 0.857 | 0.826 | 0.025 | 7.0% |
| Contract split (CV) | 0.827 | 0.801 | 0.025 | 7.7% |
| Contract split (held-out test) | 0.819 | 0.749 | | 4.4% |

## Per-topic F1 (contract split)

Sorted by support in the dev set.

| Topic | Support (dev) | F1 (CV) | Precision (CV) | Recall (CV) | F1 (test) | Support (test) | F1 random split (CV) |
|---|---|---|---|---|---|---|---|
| payment | 491 | 0.84 | 0.83 | 0.84 | 0.90 | 148 | 0.89 |
| conclusionOfContract | 445 | 0.75 | 0.75 | 0.75 | 0.70 | 103 | 0.79 |
| withdrawal | 408 | 0.92 | 0.91 | 0.92 | 0.95 | 94 | 0.94 |
| delivery | 352 | 0.80 | 0.78 | 0.82 | 0.76 | 113 | 0.81 |
| warranty | 241 | 0.84 | 0.86 | 0.83 | 0.87 | 67 | 0.88 |
| liability | 163 | 0.86 | 0.86 | 0.85 | 0.88 | 40 | 0.85 |
| prices | 122 | 0.71 | 0.68 | 0.74 | 0.78 | 24 | 0.71 |
| applicability | 113 | 0.68 | 0.67 | 0.69 | 0.63 | 35 | 0.76 |
| personalData | 103 | 0.85 | 0.84 | 0.85 | 0.36 | 11 | 0.88 |
| retentionOfTitle | 97 | 0.95 | 0.94 | 0.96 | 0.94 | 26 | 0.94 |
| arbitration | 79 | 0.97 | 0.97 | 0.96 | 0.94 | 17 | 0.96 |
| applicableLaw | 67 | 0.84 | 0.89 | 0.81 | 0.78 | 19 | 0.87 |
| textStorage | 43 | 0.87 | 0.86 | 0.88 | 0.86 | 10 | 0.87 |
| placeOfJurisdiction | 39 | 0.91 | 0.90 | 0.92 | 0.90 | 10 | 0.92 |
| contractLanguage | 37 | 0.96 | 0.97 | 0.95 | 0.78 | 9 | 0.96 |
| description | 35 | 0.64 | 0.68 | 0.60 | 0.67 | 9 | 0.75 |
| intellectualProperty | 30 | 0.79 | 0.85 | 0.73 | 0.70 | 8 | 0.90 |
| disposal | 29 | 0.98 | 1.00 | 0.97 | 0.83 | 7 | 0.98 |
| severability | 27 | 0.88 | 0.92 | 0.85 | 0.93 | 7 | 0.91 |
| codeOfConduct | 23 | 0.85 | 1.00 | 0.74 | 0.67 | 6 | 0.83 |
| age | 13 | 0.57 | 0.75 | 0.46 | 0.67 | 4 | 0.45 |
| changes | 9 | 0.18 | 0.50 | 0.11 | n/a | 0 | 0.31 |

Runtime: 167.1 s for all fits on Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (Python 3.12.14, scikit-learn 1.10.0).
