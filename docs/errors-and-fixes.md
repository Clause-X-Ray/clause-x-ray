# Errors and fixes

A record of problems we ran into while building this project: what happened, why, and how it was fixed. It covers setup and tooling errors as well as modelling problems (data leakage, failure cases, quantization drops).

Newest entries on top. Copy the template below for each new entry.

---

## Template

### YYYY-MM-DD: Short title

- **Area:** setup | data | training | evaluation | export | API | UI | packaging
- **Symptom:** what we saw (error message, wrong metric, odd output). Paste the key lines of the error.
- **Cause:** why it happened.
- **Fix:** what we changed (link the commit or file).
- **Lesson:** what to do or check next time (optional).

---

<!-- Entries go below this line -->

### 2026-12-18: Pylance rejects numpy arrays passed as `Sequence[str]`

- **Area:** evaluation
- **Symptom:** `Argument of type "ndarray[...]" cannot be assigned to parameter "y_pred" of type "Sequence[str]"` (Pylance `reportArgumentType`) in `experiments.py`. Code ran fine.
- **Cause:** `classification_metrics` was annotated with `Sequence[str]`, but it receives numpy arrays and pandas Series. Neither is a `Sequence` in the typing sense.
- **Fix:** annotate `y_true`/`y_pred` as `numpy.typing.ArrayLike` (what scikit-learn itself accepts) and convert with `np.asarray` at the top of the function ([evaluate.py](../src/clause_xray/evaluate.py)).
- **Lesson:** for ML helpers, type inputs as `ArrayLike`, not `Sequence`.

### 2026-12-18: Pylance rejects `TfidfVectorizer` inside `FeatureUnion`

- **Area:** training
- **Symptom:** `"TfidfVectorizer" is not assignable to "TransformerMixin"` (Pylance `reportArgumentType`) on `FeatureUnion([...])`. Code ran fine.
- **Cause:** `TfidfVectorizer` does not inherit `TransformerMixin`; it implements `fit`/`transform`/`fit_transform` itself. The bundled scikit-learn type stubs annotate `FeatureUnion` as needing `TransformerMixin | Pipeline`, which is stricter than the runtime check (duck typing).
- **Fix:** build the transformer list as `list[tuple[str, Any]]` with a comment explaining why ([baseline.py](../src/clause_xray/baseline.py)).
- **Lesson:** scikit-learn type stubs lag behind runtime behaviour. Check whether the code actually fails before restructuring it for the type checker.

### 2026-12-18: scikit-learn 1.10 FutureWarnings (`C` deprecated, `average` default changing)

- **Area:** training / evaluation
- **Symptom:** every fit printed `FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead`, and every metric call printed `The default value of 'average' will change from None to 'binary' in 1.12`.
- **Cause:** scikit-learn 1.10 renamed logistic regression's `C` to `alpha = 1/C`, and `precision_recall_fscore_support` will change its default `average`.
- **Fix:** `build_pipeline(alpha=0.1)` sets `alpha` when the installed version has it, else `C = 1/alpha`, because Colab may ship an older scikit-learn. `average=None` is now passed explicitly. Verified with `python -W error::FutureWarning`: no warnings, and the scores are identical to the `C=10` run.
- **Lesson:** `alpha` and `C` are inverses. Renaming the argument without inverting the value (`alpha=10`) would have silently made the model 100x more regularized.

### 2026-12-18: German umlauts shown as `�` in the terminal

- **Area:** data
- **Symptom:** printing clause text from a Git Bash heredoc showed `�` instead of `ä/ö/ü/ß`. It looked like a broken CSV encoding.
- **Cause:** terminal display only. The CSV is valid UTF-8 (decodes cleanly, 0 replacement characters, 3,468 rows contain umlauts).
- **Fix:** none needed for the data. `data.load` reads with `encoding="utf-8"` explicitly.
- **Lesson:** check the bytes (`raw.decode("utf-8")`, count `\ufffd`) before "fixing" an encoding problem that may only be in the console.
