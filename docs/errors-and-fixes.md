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

### 2026-12-18: Duplicated rows used as a second topic (within-contract duplicates)

- **Area:** data
- **Symptom:** 23 groups of identical clauses inside one contract (28 extra rows). In 9 of them the copies carry different topics, e.g. contract 51 has the same clause three times as delivery, delivery, warranty.
- **Cause:** annotators gave a clause a second topic by duplicating the row instead of writing `delivery,warranty` in `topics`.
- **Fix:** `clean.merge_within_contract_duplicates` merges the copies into one row with the union of topics, instead of `drop_duplicates`, which would lose the second topic ([clean.py](../src/clause_xray/clean.py), notebook section 7). Not wired into the pipeline yet.
- **Lesson:** before dropping duplicates, check whether the copies differ in their labels.

### 2026-12-18: Broken rows and "?" encoding damage in AGB-DE

- **Area:** data
- **Symptom:** three rows are not clauses: text `'#NAME?'` (id 389), text `'withdrawal:effects'` (id 315), text `'\n'` (id 3671). 76 rows in two contracts read `1.1?Diese ...`, and 2 rows contain `fu?llen`, `zuru?ck`, `gema?ß`.
- **Cause:** `#NAME?` is a spreadsheet error: a cell starting with `=`/`-` was evaluated as a formula, so the original text is lost. The `?` characters come from a lossy charset conversion upstream: the separator after section numbers, and the combining diaeresis of decomposed (NFD) umlauts, became `?`. The CSV itself is valid UTF-8 and NFC.
- **Fix:** `clean.artifact_reason` flags the broken rows; `clean.repair_lost_chars` restores `1.1 Diese` and `zurück` and skips URLs, where `?` is legitimate (`invoice?fee=0`).
- **Lesson:** a valid encoding does not mean undamaged text: search for `\w\?\w` patterns, not only for mojibake.

### 2026-12-18: pandas Styler drops `<<NAME>>` from notebook tables

- **Area:** evaluation (notebook)
- **Symptom:** in the styled DataFrames of `01_data_exploration.ipynb`, `<<NAME>>` and `< 5` disappeared (e.g. "Maps >, example.com, ..."); plain `print` showed them fine.
- **Cause:** `DataFrame.style` writes cell values into HTML without escaping by default, so the browser parses `<<NAME>>` as a tag. Captions and index labels are not escaped either.
- **Fix:** `style.format(..., escape="html")`, `format_index(escape="html")` and `set_caption(html.escape(caption))` in the notebook's `tbl()` helper.
- **Lesson:** always pass `escape="html"` when styling free text.

### 2026-12-18: joblib/loky prints `KeyError: ...joblib_memmapping_folder...` on Windows

- **Area:** evaluation (notebook)
- **Symptom:** `nbconvert --execute` succeeded, but stderr showed several tracebacks from `loky/backend/resource_tracker.py`, line 386, `del cache[rtype][name]` -> `KeyError: '...\Temp\joblib_memmapping_folder_...'`.
- **Cause:** with `n_jobs=-1`, loky registers temp folders for memmapping; on Windows its resource tracker tries to unregister a folder twice at exit. Neither `executor.shutdown()` nor `parallel_config(max_nbytes=None)` prevented it. Harmless, but looks like a failure.
- **Fix:** run the notebook's cross-validation under `joblib.parallel_config(backend="threading")`. Same runtime (about 2 minutes for the whole notebook), no tracebacks.
- **Lesson:** in notebooks on Windows, prefer the threading backend for small scikit-learn jobs.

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
