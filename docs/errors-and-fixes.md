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

### 2026-12-20: Python regexes ported to JavaScript match different text

- **Area:** UI
- **Symptom:** none in the end, because the browser port (`frontend/src/core/`) was written against a parity fixture from the start; but a literal translation of the splitter's patterns would have split "Gewährleistung" into three `\w+` words, missed headings that end before a final newline and counted an emoji as two characters.
- **Cause:** Python 3's `\w`, `\d`, `\b`, `\s` are Unicode-aware; JavaScript's are ASCII-only, even with the `u` flag. Python's `$` also matches before a final `\n`, its `.` matches `\r`, `len()` counts code points, and `strip()`, `split()`, `splitlines()` use other whitespace and line-break sets than `trim()` and `\s`.
- **Fix:** `frontend/src/core/py.ts` defines the Python classes and anchors once (`W`, `D`, `B`, `S`, `END`, `DOT`) plus `pyStrip`, `pySplit`, `pySplitlines`, `pyLen`; every ported pattern is built from them. `scripts/write_parity_fixture.py` writes Python outputs for all test strings and seeded random strings; Vitest compares (all 586 texts and 754 lines agree).
- **Lesson:** never port a regex by copying it; port the semantics, and test the port against the original on generated input.

### 2026-12-20: pdf.js 6 has no `destroy()` on the document

- **Area:** UI
- **Symptom:** `TypeError: doc.destroy is not a function` in the PDF test (pdf.js legacy build in Node).
- **Cause:** in pdf.js 6 the loading task owns the document's resources; `getDocument(...).destroy()` frees them, the document proxy no longer has the method.
- **Fix:** `frontend/src/browser/pdf.ts` keeps the loading task and calls `task.destroy()`; it also passes a copy of the bytes, because pdf.js transfers the buffer to its worker.

### 2026-12-20: Parity test reported equal objects as different

- **Area:** UI
- **Symptom:** the first Vitest run of `splitClauses` listed mismatches whose expected and actual values looked identical.
- **Cause:** the comparison used `JSON.stringify`, which keeps key order; the fixture is written with `sort_keys`, the port builds `{title, text}`.
- **Fix:** compare a canonical JSON with sorted keys (`parity.test.ts`).

### 2026-12-20: Loading a script with a dataclass through importlib failed

- **Area:** setup
- **Symptom:** `AttributeError: 'NoneType' object has no attribute '__dict__'` when `tests/test_commit_signatures.py` loaded `scripts/check_commit_signatures.py` with `importlib.util`.
- **Cause:** `@dataclass` looks up its module in `sys.modules`; a module created with `module_from_spec` is not registered there until you do it.
- **Fix:** register the module in `sys.modules` before `exec_module`.

### 2026-12-20: Gemma 3 cannot use the usual float16 GPU stacks on a Colab T4

- **Area:** setup
- **Symptom:** while choosing how to run Gemma 3 12B in 4 bits on the free Colab T4 for the second labeller (notebook 07), the obvious stacks turned out to be unreliable there: reports of empty or unstable Gemma 3 output in float16 with transformers ([#36822](https://github.com/huggingface/transformers/issues/36822)) and vLLM on a T4 ([vLLM forum](https://discuss.vllm.ai/t/gemma3-on-a-t4-gpu/643)). Nothing was run; found before building.
- **Cause:** Gemma 3's activations exceed float16's maximum (65504) and become infinite ([Unsloth](https://unsloth.ai/blog/gemma3)); the T4 (Turing) has no bfloat16, and float32 does not fit a 12B model in 15 GB.
- **Fix:** llama.cpp (`llama-cpp-python` 0.3.37, prebuilt CUDA wheel) with Google's quantisation-aware-trained Q4_0 GGUF: integer kernels for the 4-bit weights, float32 activations, a JSON-schema grammar for the answer, and KV-cache reuse for the shared prompt prefix (`clause_xray.local_llm`). The pilot in notebook 07 checks the error rate before the full run.
- **Lesson:** check a model's numeric format against the GPU before picking an inference stack; "4-bit" says nothing about the dtype of the activations.

### 2026-12-20: Desktop window took 10-15 s to show the app

- **Area:** packaging
- **Symptom:** the first packaged builds logged "Ready after 9.5s" and "15.1s"; most of it passed between "WebView2 runtime ..." and "Load model".
- **Cause:** the backend (importing FastAPI, pandas and onnxruntime, loading the model, starting uvicorn) only started in pywebview's start callback, i.e. after the window, .NET (pythonnet) and WebView2 had come up. The two waits added up.
- **Fix:** `desktop.run_window` starts the backend in its own thread before `webview.start`; the callback only waits for it and loads the URL. Measured afterwards with the tiny model: 2.2 s, 3.0 s, 6.9 s.
- **Lesson:** measure the packaged app's start from the log with timestamps per step; overlapping independent start-up work is the cheapest speed-up.

### 2026-12-20: int8 test on a random tiny BERT flipped between pass and fail

- **Area:** export
- **Symptom:** `test_onnx_int8_is_close_to_pytorch` (same top topic as PyTorch on >= 90% of clauses) failed in one run and passed in the next.
- **Cause:** a randomly initialised model is undecided: its top two topics are often a few hundredths apart, and int8 rounding (max. probability error ~0.02) can legitimately swap them. The tiny tokenizer's vocabulary is also not identical between runs (ties in the WordPiece trainer), so the inputs changed slightly.
- **Fix:** the test now requires all probabilities within 0.05 and the same top topic only where PyTorch's lead is larger than twice the measured error. How often the real model's decisions change is measured by `clause-xray eval-onnx`, not by a unit test.
- **Lesson:** agreement thresholds belong to evaluations on real models; unit tests on random models should check error bounds.

### 2026-12-20: ONNX quantization left 185 KB "<uuid>.data" files in the repo root

- **Area:** export
- **Symptom:** after the first export runs, two files like `9d60aafd-fc9b-11f1-ba60-ec49a798ec23.data` sat in the working directory and ended up in a commit (removed before it left the branch). With the real model they would have been about 440 MB each. The same runs logged `Pre-processing before quantization failed (Exception: Incomplete symbolic shape inference)`.
- **Cause:** onnxruntime's `quant_pre_process` writes intermediate models with external weight files into the current directory; when symbolic shape inference fails half way (it does not complete on exported BERTs with a dynamic sequence axis) those files are not cleaned up.
- **Fix:** `onnx_export.quantize_int8` runs pre-processing and quantization inside a temporary working directory, and pre-processing uses `skip_symbolic_shape=True` (ONNX shape inference and graph optimizations still run). The test fixture exports from an empty folder and asserts it stays empty.
- **Lesson:** run third-party tools that write intermediate files in a temporary directory, and check `git status` before every commit for files nobody meant to create.

### 2026-12-20: Licence collection failed: `PackagePath.read_text()` has no `errors`

- **Area:** packaging
- **Symptom:** `scripts/build_desktop.py` stopped after PyInstaller with `TypeError: PackagePath.read_text() got an unexpected keyword argument 'errors'`.
- **Cause:** `importlib.metadata.PackagePath.read_text` only takes `encoding`.
- **Fix:** read the file through its real path: `Path(f.locate()).read_text(encoding="utf-8", errors="replace")`.

### 2026-12-20: Labeller review: daily quota as errors, subset overwrite, stale answers, cap only in the notebook

- **Area:** API | data
- **Symptom:** a review of the (not yet run) labeller found: (1) at the free tier's daily limit every request would have been retried 6 times and saved as an error row, until 5 in a row stopped the run with a RuntimeError; (2) `label-combine --set train` would have overwritten the full `data/labels/new_topics.csv` with the training shops only; (3) `label-combine` turned saved answers into labels even when the clause text behind the id had changed; (4) the 5-per-shop cap existed only as a `.clip` in notebook 06, while `in_training` was true for every eligible row; (5) the prompt sent all loyalty programmes to payment, against the codebook's termination exception, and missed a few other codebook rules.
- **Cause:** the daily limit was only a warning before the run; a per-day 429 looked like any other 429. `label-combine` reused the selection's `--set` for the default output path. The `input_hash` check lived only in the `label` loop. The cap was planned for training but never written into the label file. The prompt was condensed from the codebook by hand.
- **Fix:** `gemini.run_resumable` sends at most `rpd` requests per run and stops cleanly; a 429 naming a per-day quota raises `DailyQuotaExhausted` and stops at once, with no error row for unsent clauses. `label-combine` refuses `--set train|test` without `--labels-out`, and drops stale answers with a warning (`labeller.drop_stale_answers`). `labeller.apply_cap` applies `TRAINING_CAP` per shop and topic (high confidence first, then a fixed hash order) and marks dropped rows with `training_note` "cap". Missing codebook rules added to `BOUNDARY_RULES`. Tests for each.
- **Lesson:** a limit that is only described (in a plan, a notebook or a warning) is not enforced; put it in the code that writes the result, and test the stop path as carefully as the happy path.

### 2026-12-20: Labeller selection: two `split` columns, and missing titles as NaN

- **Area:** data
- **Symptom:** the first dry run of the labeller's selection on the merged set failed twice: `AttributeError: 'float' object has no attribute 'lower'` in the keyword tagger, then `ValueError: The column label 'split' is not unique` when sorting the selection.
- **Cause:** (1) some shops have no clause headings (fitx.de), and pandas reads a missing `title` as NaN, a float, not None. (2) `data/merged/clauses.csv` already has a `split` column (every collected clause is `train_only` there); renaming the shop split to `split` produced a second column with the same name.
- **Fix:** `labeller.keyword_candidate` treats anything that is not a string as empty; `select_clauses` drops the merged set's `split` before the shop split takes its name. A test covers a NaN title.
- **Lesson:** the merged set's `split` means the AGB-DE contract split and is meaningless for collected clauses; any new split for collected clauses has to replace it explicitly, never sit next to it.

### 2026-12-20: An English AGB gave "no clauses found" instead of a language hint

- **Area:** API
- **Symptom:** while adding the language warning to the app, a test with an English AGB expected a classified result with a warning and got a 422 "Keine Klauseln gefunden".
- **Cause:** the clause splitter (`collect.extract.split_clauses`) drops English paragraphs as page furniture (`is_noise`: cookie banners and "Skip to content" on crawled pages). An English text therefore has no clauses left, and the generic "no clauses" message did not say why.
- **Fix:** `app/language.py` reuses the collector's stop-word shares; `analyse.analyse` raises a message that says the text does not look German when no clauses are left and the text is not German, and adds `language_warning` to results of other non-German texts (e.g. French), which are still classified.
- **Lesson:** a check added in one stage (crawling) also acts on every later input; test new input kinds end to end, not only the new function.

### 2026-12-20: Python rewrote LF files with CRLF on Windows

- **Area:** setup
- **Symptom:** after editing source files with a small Python script, git warned "CRLF will be replaced by LF" and the diff touched every line.
- **Cause:** `Path.write_text` opens the file in text mode, which writes `os.linesep` (`\r\n` on Windows) for every `\n`.
- **Fix:** convert back to LF; write with `open(path, "w", newline="")` (or `newline="\n"`) in edit scripts.
- **Lesson:** on Windows, write repo files with an explicit `newline`; `.gitattributes` normalises on commit, but the working tree diff is unreadable until then.

### 2026-12-20: PDF uploads gave footer clauses, split sentences and broken words

- **Area:** API
- **Symptom:** found in review of the app: in an uploaded PDF, a footer like "Shop GmbH – AGB – Seite 2 von 5" became a clause of its own on every page, a sentence running over a page break became two clauses, and a word hyphenated at a line end stayed broken ("zumut- bar").
- **Cause:** the PDF text was the raw pypdf text of each page, pages joined with a blank line. The model was trained on AGB-DE, whose text comes from web pages: no headers or footers, no page numbers, no line-end hyphenation. The blank line between pages also stopped the clause splitter's continuation rule (a line below an unfinished line continues it).
- **Fix:** `analyse.pdf_pages_to_text` drops lines that repeat at the top or bottom of at least half of the pages (compared with digits ignored, at least 3 pages) and page-number lines, joins pages with a single line break, and rejoins `-` + line break + lowercase letter (not before "und", "oder", ...: "Bild- und Tonträger" is a word pair). Tests build a three-page PDF with footer, page break and hyphenation.
- **Lesson:** the input the app gets must look like the training text; check each input route (paste, txt, PDF) against what the training data looked like, not only that it yields text.

### 2026-12-20: UTF-16 text files were classified as garbage without an error

- **Area:** API
- **Symptom:** found in review: a `.txt` saved by Windows PowerShell 5.1 (`Out-File`, `>`) or Notepad "Unicode" gave clauses like "G e l t u n g s b e r e i c h" and no error.
- **Cause:** `.txt` decoding tried UTF-8, then fell back to Windows-1252 with `errors="replace"`, which accepts any bytes. UTF-16 LE puts a NUL byte after every Latin letter, so the fallback produced letters with NULs in between.
- **Fix:** `analyse.decode_txt` decodes UTF-16 when the file starts with a UTF-16 BOM, or when at least 20% of the bytes are NUL (byte order from where the NULs sit), and rejects a file whose decoded text still has more than 1% NUL or replacement characters with a clear message.
- **Lesson:** a decoder fallback that never fails hides wrong input; check the decoded result before using it.

### 2026-12-20: App uploads above 1 MB would have been written to a temporary file

- **Area:** API
- **Symptom:** none seen in use; found while writing `/api/classify`. Starlette's `request.form()` keeps an uploaded file in a `SpooledTemporaryFile` that moves to a file on disk above 1 MB (`MultiPartParser.spool_max_size`). PDFs of an AGB can be larger, and uploaded documents must never touch the disk.
- **Cause:** the default spool size is a server-wide trade-off for large uploads, not a privacy choice.
- **Fix:** `app/server.py` parses the multipart body itself with Starlette's `MultiPartParser`, sets its spool size above the 10 MB upload limit (so the file stays in memory) and counts bytes while streaming, so an oversized upload is cut off early.
- **Lesson:** "never stored on disk" has to be checked in the framework's upload handling, not only in our own code.

### 2026-12-20: Mantine 9 renamed the Grid spacing prop

- **Area:** UI
- **Symptom:** `npm run build` failed in `tsc`: `Property 'gutter' does not exist on type ... GridProps`.
- **Cause:** Mantine 9 uses `gap` (and `rowGap` / `columnGap`) on `Grid`; `gutter` is the Mantine 7/8 name.
- **Fix:** `<Grid gap="xl">` in `frontend/src/ResultView.tsx`.
- **Lesson:** check the installed version's `.d.ts` files rather than older examples; the type-check in `npm run build` catches these.

### 2026-12-20: Notebook 04 first ran on an outdated merged dataset

- **Area:** data
- **Symptom:** before removing the `merged-dataset` worktree, its `data/merged/clauses.csv` differed from the main checkout's: 2,863 collected clauses from 45 shops there, 2,968 from 47 in main. Notebook 04 had been run on the main checkout's copy.
- **Cause:** `data/` is gitignored, so merging PR #2 changed the code but not the data files. The main checkout still held a copy built before PR #2's last fixes. Those fixes drop documents that are versions of AGB-DE dev contracts, and clauses near-copied from dev.
- **Fix:** rebuilt with `uv run clause-xray build-merged` on main. The output is byte-identical to the worktree's final build. Reran notebook 04: the prediction cache saw the different clause ids and predicted again. The reading barely changed (17.1% → 17.7% below 50% confidence).
- **Lesson:** after merging a change to data-building code, rebuild the gitignored outputs in every checkout that uses them. Before deleting a worktree, compare its ignored data with the main checkout's.

### 2026-12-20: Local gbert model scored 0.5% accuracy (weights file mostly zeros)

- **Area:** evaluation
- **Symptom:** notebook 04, the check on AGB-DE test: accuracy 0.5%, macro-F1 0.0% locally, against 84.6% / 80.0% for the same seed in notebook 03. Every clause was predicted as `age` with confidence 0.05 (= 1/22, a flat distribution). Loading gave no warning: no missing or mismatched keys.
- **Cause:** the `model.safetensors` copied from Drive to `models/` had the full size (440 MB), but only the first 75 MB held data; the rest was zeros. 196 of 201 tensors, the whole encoder and the classifier head, were all-zero, so every logit was 0. The copy came from a Drive for desktop streaming folder, and the download behind it stopped partway while the file kept its full size.
- **Fix:** downloaded the `best/` files again until the copy was complete; the check then reproduced 84.6% / 80.0%. Notebook 04 now stops when the check is more than 2 points off, and saved predictions carry a fingerprint of the weights file, so predictions from a broken copy are never reused.
- **Lesson:** a below-chance score with all predictions on the first label means flat logits, not a bad model: look at the weights. File size proves nothing for a copy out of a cloud folder; check the content (e.g. count all-zero tensors) before using a model.

### 2026-12-19: Merged dataset: collected versions of AGB-DE dev contracts would leak into CV folds

- **Area:** data
- **Symptom:** review of the merged dataset (PR #2). The filter's whole-document rule and the >= 0.8 "close" rule existed only for AGB-DE *test* contracts; dev contracts only got the clause-level >= 0.9 near-copy drop. alternate.de, home24.de and hoeffner.de kept 15, 13 and 12 clauses that were >= 0.7 similar to one dev contract (contracts 50, 61, 64; porta.de and armedangels.com similar), and 99 kept collected rows were >= 0.8 similar to a dev clause. The sanity check "AGB-DE rows and splits unchanged" compared `agbde_rows(...)` with itself, so it could not catch a wrong split.
- **Cause:** collected rows are `train_only`, so we treated dev overlap as a duplicate problem, not a leakage problem. But once labelled they are trained on in *every* CV fold, including the fold that validates on the contract they are a version of: that fold trains on reworded copies of its own validation contract, and its score is inflated.
- **Fix:** `collect/filter.py` rule 1b. A collected document is a version of dev contract C when >= 5 and >= 10% of its clauses are near-copies of C's clauses (the test rule, per contract), counting only near-copies that match at most 2 dev contracts (statutory and template text matches up to 17 and proves nothing). Its rows keep `split = train_only` but get `linked_contract_id`/`linked_fold`; training code must drop them when that fold validates. Versions of contracts in *different* folds are dropped whole (hoeffner.de: AGB-DE contracts 64 and 71, folds 4 and 3; sportscheck.com: contracts 1 and 16, folds 4 and 0). Rows >= 0.8 similar to a dev clause outside their linked fold are dropped. All 0.8 similarity rules now take the IDF from the reference texts only, so the filter and the build checks score each clause identically. `merged.sanity_checks` fails on any such row, on a link whose fold is not the contract's fold, and compares the AGB-DE split directly with `splits.json`. Result: 4 documents linked (alternate.de -> fold 2, porta.de -> fold 2, home24.de -> fold 1, bergfreunde.de -> fold 0; 184 rows), 117 rows dropped as versions in two folds, 334 as close to a dev clause outside their fold; collected rows kept 2,968 -> 2,863.
- **Lesson:** every overlap rule written for the test set needs a dev-fold twin as soon as extra data is trained on during cross-validation. A sanity check must compare against an independent source of truth (`splits.json`), never against output of the code it checks. AGB-DE itself has near-identical sister contracts in different folds (64/71, 1/16), which inflates its own CV scores slightly.

### 2026-12-19: Collector: robots.txt parsed with first-match rules, 429 read as "no robots.txt"

- **Area:** data
- **Symptom:** review of `collect/policy.py`. `urllib.robotparser` applies the first matching line in file order and knows no wildcards: `Allow: /` followed by `Disallow: /agb` allowed `/agb`, and `Disallow: /*agb` did not block `/de/agb`. A robots.txt answering 429 fell into "other 4xx: no robots.txt, allow all". A robots.txt over the size limit was read as an empty body, which parses as "no rules", i.e. allow all.
- **Cause:** the standard-library parser predates RFC 9309 (most specific match, `*` and `$`). The status rules copied RFC 9309's 4xx = "unavailable" without thinking about rate limiting, and the size error path returned an empty body instead of a failure.
- **Fix:** `policy.robots_allowed` implements RFC 9309 matching (longest pattern wins, allow on ties, wildcards, query and percent-decoding, agent groups merged). 429 and robots.txt that is unreachable, still redirecting after 5 hops or larger than 500 KiB mean "disallow all". `tests/test_collect_fetch.py` tests `PoliteClient` with a mocked session and clock: per-hop robots checks on redirects, the per-host rate limit and 429 handling. `pipeline.run` enforces the 1 s minimum interval itself. The 50 documents of the pilot were collected with the old parser; they were not re-checked (no new requests to the shops).
- **Lesson:** use an RFC 9309 parser (or test one against the RFC's examples) for robots.txt; every "could not read it" path must end in disallow.

### 2026-12-19: Splitter: "Folgen des Widerrufs" taken for the withdrawal form; is_noise dropped real clauses

- **Area:** data
- **Symptom:** (1) The statutory paragraph "Wenn Sie diesen Vertrag widerrufen, haben wir ..." started a withdrawal-form block, which then swallowed the following statutory paragraphs and headings that mention "Widerruf" (fressnapf.de, parship.de, sofatutor.com: wrong rows and wrong titles afterwards). (2) `is_noise` dropped real short German clauses: "in" and "a" counted as English, and "drucken"/"cookie" matched inside "ausdrucken" or a consent clause. Run on AGB-DE it dropped 5 of 3,764 rows. (3) A paragraph starting with a date ("15.03.2024 ...") was read as sub-section 15.
- **Cause:** (1) the form-intro pattern stopped at "Vertrag widerrufen", which the statutory "Folgen des Widerrufs" text also starts with, and a heading only ended the form if it did not mention "Widerruf". (2) stop-word lists shared German words; UI patterns were not anchored. (3) the sub-number pattern did not exclude a third number group.
- **Fix:** `collect/extract.py`: the intro must read "... widerrufen wollen/möchten"; markdown and numbered headings always end a form (bold-only lines do not: some shops print the whole form in bold); `#` is stripped from form lines. `is_noise` runs the language test only from 8 words, without "in"/"an"/"will"/"a", and anchors UI patterns at the row start; a test asserts it drops no AGB-DE clause. Dates are not section numbers. Re-extraction: 4,238 -> 4,267 clauses; all but two withdrawal forms now end at their "Unzutreffendes streichen" line (19 -> 22).
- **Lesson:** run every text heuristic over AGB-DE as a negative control: it is real AGB text and should survive any noise filter.

### 2026-12-19: Collected AGB: wrong titles, glued numbers and a split-up withdrawal form

- **Area:** data
- **Symptom:** review of the collected clauses before building the merged dataset. (1) One shop had the same title on 84% of its rows. (2) Two shops had every section title numbered "1." while the paragraphs below said "3.1", "10.2". (3) 33 rows began with a section number glued to the first word ("1.2Verträge ..."). (4) 12 rows of one shop began with "nach oben" (a back-to-top link). (5) The statutory model withdrawal form (Muster-Widerrufsformular) became one row per fill-in line ("Bestellt am", "Name des/der Verbraucher(s)", the seller's address), most of them dropped later as fragments.
- **Cause:** (1) the shop renders its "§ N" headings as accordion buttons (`<span>` inside `<button>`); trafilatura drops them as UI, so every clause kept the first heading it did see. (2) each heading is its own one-item `<ol>`, so the markdown numbers them all "1.". (3) number and text sit in separate HTML elements with no space between. (4) the back-to-top link has no final punctuation, so the hard-wrap rule glued it to the next line. (5) the splitter treated each form line as a paragraph.
- **Fix:** `collect/extract.py`: elements whose whole text is a "§ N Title" heading are promoted to `<h3>` before trafilatura runs (`promote_section_headings`); title numbers are repaired from the paragraph numbers below them, and a run of "1." headings is renumbered in sequence (`_fix_titles`); if paragraph numbering restarts at (1) inside a section, the stale title is blanked; a missing space after a section number is inserted; leading page furniture and code fences are removed; the model withdrawal form is kept as one clause (as AGB-DE does), ending at "Unzutreffendes streichen" or the first prose line. `clause-xray collect-reextract` re-splits the saved pages without any network access. The shop with 84% one title is now at 22% (its largest section). On the 50 documents: 4,382 -> 4,238 clauses, 2,972 -> 2,969 kept after filtering (67.8% -> 70.1%); fragment/contact/form/heading drops 427 -> 314; glued numbers 34 -> 0, "nach oben" rows 12 -> 0, short form lines 53 -> 0, title-vs-text number mismatches 56 -> 0.
- **Lesson:** a high "most common title" share per document is a cheap, reliable alarm for lost headings; check it after every splitter change.

### 2026-12-19: Collected AGB: two shops are newer versions of AGB-DE test contracts

- **Area:** data
- **Symptom:** quality audit of the 50-document pilot crawl (4,382 clauses). mediamarkt.de and rosebikes.de had 23 and 17 clauses that are near-copies (similarity >= 0.9) of AGB-DE test clauses; most of their *other* clauses were 0.7-0.9 similar to the same test contract (AGB-DE test contracts 37 and 84). Further: 86 clauses elsewhere were 0.8-0.9 similar to a test clause (mostly the statutory withdrawal text and common template sentences); 5.8% of rows were fragments (withdrawal-form fill-in lines, address lines, list items torn from their list); johnreed.fitness and mcfit.com publish the same AGB (RSG Group); ebay.de alone had 346 clauses; hellofresh.de had one title on 84% of its rows (the splitter missed the headings); several shops (hoeffner, home24, armedangels, alternate) are also in AGB-DE dev (37-42 near-copies each).
- **Cause:** AGB-DE was built from real (anonymized) shop AGB, and we crawled some of the same shops; the clause-level 0.9 near-copy flag cannot see reworded versions of a test clause. The fragments come from the HTML-to-paragraph splitter (form fields, imprint blocks, lists).
- **Fix:** `src/clause_xray/collect/filter.py` (`clause-xray collect-filter`): drops whole documents with >= 10% (and >= 5) test near-copies, clauses >= 0.8 similar to any test clause, fragments/contact/form/heading rows, exact and near duplicates (within the collection and against AGB-DE dev), and caps a document at 160 clauses. 2,972 of 4,382 clauses (68%) are kept; a 30-clause spot check of the kept set found 29 whole clauses and one list lead-in.
- **Lesson:** checking leakage clause by clause is not enough: check per *document* whether a collected AGB is a version of a test contract, and exclude AGB-DE shops from the seed list before crawling.

### 2026-12-19: AGB collector pilot: fragmented clauses, crash on streamed pages, test-set copies

- **Area:** data
- **Symptom:** first pilot run of `clause-xray collect` (50 AGB): (1) ebay.de gave 1,698 "clauses", many of them half sentences ("eine mögliche Rückerstattung des Transaktionsbetrags an den Käufer zu sichern,"); (2) ionos.de and notebooksbilliger.de failed with `RuntimeError: The content for this response was already consumed`; (3) skip links, print buttons and an English region banner ("Zum Hauptinhalt springen", "We noticed your browser is set to English") ended up as clauses; (4) 70 collected clauses, 23 of them from mediamarkt.de, are near-copies of AGB-DE test clauses.
- **Cause:** (1) the page breaks lines inside sentences and the splitter took every line as a paragraph; a wrapped "14 Tagen nach ..." even looked like a numbered heading. (2) the body is read as a stream (size cap), and the charset fallback `resp.apparent_encoding` tries to read it again. (3) trafilatura keeps some page furniture. (4) shops reuse their own and template AGB text, and AGB-DE contains (anonymized) AGB of shops we also collect.
- **Fix:** `collect/extract.py`: a line directly below an unfinished line (no blank line, no final punctuation) continues it, checked before heading detection (ebay.de: 1,698 -> about 350 clauses); short UI lines and English text are dropped (`is_noise`). `collect/fetch.py`: `decode_html` works on the bytes already read. (4) every clause gets `near_copy_of_test`; those rows must be dropped before any training.
- **Lesson:** inspect first/last clauses and the most fragmented documents of every new source before trusting counts; keep raw HTML so the splitter can be improved without fetching again.

### 2026-12-19: Colab runs filled the free Google Drive

- **Area:** training
- **Symptom:** Drive warned that storage was almost full, although the project folder held only 2.9 GB.
- **Cause:** files deleted from Colab go to the Drive trash and still count. Each finished seed deletes its 1.3 GB `checkpoint.pt`, and `RERUN = True` deletes whole run folders. The checkpoint is also overwritten every epoch, so Drive may keep old versions of it.
- **Fix:** emptied the Drive trash; `RERUN` is back to `False` in notebook 03.
- **Lesson:** keep the resume checkpoint on the Colab VM disk and save only `best/` and the metrics to Drive, or empty the trash after each model.

### 2026-12-19: gelectra-base undertrained at the BERT learning rate

- **Area:** training
- **Symptom:** gelectra-base at learning rate 5e-5 reached only 81.4% validation macro-F1 after 6 epochs (gbert-base: about 89%), with train loss still at 0.65 in the last epoch (gbert: 0.10).
- **Cause:** ELECTRA discriminators need a higher fine-tuning learning rate than BERT; the ELECTRA paper used 1e-4 for base models.
- **Fix:** learning rate 1e-4 and up to 10 epochs. Validation macro-F1 then matched gbert (84.9 to 89.3%), but on test gelectra still lost on accuracy (82.6% vs 85.1%), so gbert-base stays the model (notebook 03, section 6).
- **Lesson:** a train loss that is still high at the last epoch means undertrained, not overfit: raise the learning rate before adding epochs.

### 2026-12-19: gbert tokenizer failed to load on Colab (transformers 5)

- **Area:** training
- **Symptom:** notebook 03 on Colab, `AutoTokenizer.from_pretrained("deepset/gbert-base")`: `ValueError: Couldn't instantiate the backend tokenizer ... You need to have sentencepiece or tiktoken installed to convert a slow tokenizer to a fast one.`
- **Cause:** both deepset checkpoints (2020) ship only `vocab.txt`, and their `tokenizer_config.json` names no tokenizer class; gbert's `config.json` also has no `model_type`. transformers 4 guessed both from the model name; transformers 5, which Colab ships, does not, and falls back to a generic converter. Loading the model would have failed for the same reason.
- **Fix:** `finetune.load_config` infers `model_type` from `architectures` when it is missing (`BertForMaskedLM` -> `bert`); the tokenizer and model are loaded with that config. Verified locally with transformers 5.27 on both models, including one training epoch of gbert.
- **Lesson:** test with the library version of the runtime that will run the code (Colab), not only with a tiny test model.

### 2026-12-19: Drive sync defaulted to whichever account is mounted at G:

- **Area:** setup
- **Symptom:** `scripts/sync_to_drive.py` and `finetune.default_runs_dir` defaulted to `G:/My Drive/clause-x-ray`. On the laptop, G: is a different Google account than the one Colab should use; a plain sync would have written the project there.
- **Cause:** Drive for desktop can mount several accounts, each at its own drive letter; a hard-coded letter says nothing about which account it is.
- **Fix:** no default. Both read `CLAUSE_XRAY_DRIVE_ROOT` (the project folder in the intended account's Drive); the sync exits with a message if it is not set.
- **Lesson:** never hard-code a path into a synced cloud folder; make the user name it once.

### 2026-12-19: Fine-tuning failed on a checkpoint that already has a classification head

- **Area:** training
- **Symptom:** smoke test of `finetune.train_seed` with `hf-internal-testing/tiny-random-bert`: `RuntimeError: You set ignore_mismatched_sizes to False ... classifier.weight MISMATCH ckpt: torch.Size([2, 32]) vs model: torch.Size([22, 32])`.
- **Cause:** that checkpoint ships a 2-label head; transformers refuses to load it into a 22-label model. Plain pretrained encoders (gbert, gelectra) have no head and never hit this, but the notebook is meant to take any checkpoint.
- **Fix:** `ignore_mismatched_sizes=True` in `from_pretrained`: a wrong-sized head is replaced by a fresh one.
- **Lesson:** smoke-test model-agnostic code with an odd checkpoint, not only the intended one.

### 2026-12-19: Held-out test score partly measures memorized templates

- **Area:** evaluation
- **Symptom:** notebook 01 (section 7) found that 150 of 773 test clauses (19.4%) have a near-copy (cosine similarity >= 0.9 on the dedup key) in the dev contracts, although the split keeps every contract on one side.
- **Cause:** shops copy the same legal templates, so different contracts contain almost the same clause. A contract split cannot prevent this. The model gets these clauses right partly by recognizing text it was trained on, which inflates the test score.
- **Fix:** `evaluate.near_duplicate_mask` (same definition as the notebook, tested in `tests/test_evaluate.py`) marks test clauses with a near-copy in dev. `run_baseline` scores the same final model's predictions a second time without them (`held_out_test_no_near_dups` in the reports, CLI summary, notebook 02). On cleaned data 150 of 767 test clauses are left out; held-out macro-F1 drops from 78.6% to 75.4% and accuracy from 82.1% to 79.7%.
- **Lesson:** a group split (by contract, by document) is necessary but not sufficient when documents share boilerplate. Measure cross-split near-duplicates and report the score with and without them; compare models on both numbers.

### 2026-12-19: Macro-F1 counted a topic with no test clauses as F1 = 0

- **Area:** evaluation
- **Symptom:** held-out test macro-F1 was 75.0%, but the per-topic table showed `changes` as n/a: it has no clause in the 17 test contracts. Averaged over the other 21 topics the score was 78.6%.
- **Cause:** `classification_metrics` averaged F1 over all 22 corpus labels. scikit-learn scores a label without support as F1 = 0 (with `zero_division=0`), so a topic that is simply absent from the test set pulled macro-F1 down by ~3.6 pts without saying anything about the model. A workaround column ("Macro-F1 topics present") in notebook 02 hid the problem instead of fixing it.
- **Fix:** `classification_metrics` now averages macro-F1 only over labels with support > 0 in the evaluated rows, records the excluded labels in `macro_f1_excluded_labels` and logs a warning naming them. Per-label scores still cover every label. The same rule applies to each CV fold's macro-F1. The workaround column is removed; there is one definition.
- **Lesson:** with a fixed label list, check which labels have zero support in each evaluation set before averaging. Name excluded labels next to the score so numbers on different subsets stay comparable.

### 2026-12-19: Cleaning raised CV scores but not the held-out score

- **Area:** evaluation
- **Symptom:** after cleaning, contract-split CV macro-F1 rose from 79.9% to 81.9%, but held-out test macro-F1 stayed at 75.0% (all-22-topics definition at the time; 78.6% with topics present only, see the entry above).
- **Cause:** an ablation (`baseline --no-vote`, notebook 02) shows the text fixes are neutral (+0.2 pts CV) and the CV gain comes from the majority vote (step 5). It relabels dev rows so that copies of a clause agree; a validation row then agrees with its copy in the training folds, so CV partly measures label consistency. Test labels are never relabelled, so the test score is unaffected.
- **Fix:** none needed in the code (the effect is documented in `clean_corpus`). Held-out test is the headline number; CV only compares models trained on the same cleaned data.
- **Lesson:** any cleaning that uses labels can make CV look better than the model is. Always check the effect on an untouched test set, and run an ablation when a gain is surprisingly large.

### 2026-12-19: Damaged text, duplicated rows and inconsistent labels in AGB-DE

- **Area:** data
- **Symptom:** from the exploration notebook: ~1,000 texts with encoding damage (`1.1?Diese`, `zuru?ck`), messy whitespace or fill-in lines; 23 clauses copied within their own contract (28 extra rows), 9 of them to give the clause a second topic; 65 groups of near-identical texts across contracts with different topics; placeholders (`<<NAME>>`, `example.com`) that real AGB never contain.
- **Cause:** export damage and annotation inconsistencies upstream; one annotator decision on a shared template was not applied consistently.
- **Fix:** `clean.clean_corpus` runs seven steps in a fixed order (drop broken rows, blank label titles, `clean_text`, merge within-contract duplicates, majority vote on conflicting labels, mask entities, subtopic typos), each logged with its row count. It runs after `splits.attach_splits` because the majority vote counts dev rows only and never relabels test rows (25 dev rows changed, 62 in tied groups kept). On the real data: 3,764 -> 3,733 rows, test labels unchanged.
- **Lesson:** cleaning steps that use labels must know the split, or test labels leak into training. Merging duplicates also removes 6 test rows, so cleaned test scores are on 767 instead of 773 rows.

### 2026-12-19: Three rows that are not clauses

- **Area:** data
- **Symptom:** 3 rows have no usable clause text: id 3671 is empty (`"\n"`), id 389 is the spreadsheet error `#NAME?`, id 315 holds the label string `withdrawal:effects` instead of text. All three are `withdrawal` rows in training folds.
- **Cause:** export damage in the upstream CSV (a formula error and a value pasted into the wrong column).
- **Fix:** `clean.clean_corpus` step 1 drops every row where `clean.artifact_reason(text)` is not None and logs each dropped id. The split is assigned per contract, so it is unaffected. 3,761 rows remain.
- **Lesson:** check for empty, error-value and label-like text before training; such rows add noise and, in the label-string case, the answer itself.

### 2026-12-19: Typos in the subtopics column

- **Area:** data
- **Symptom:** the subtopic vocabulary contains `payment:mtehods` (13 rows) and `withrdrawal:effects` (1 row) next to the correct `payment:methods` and `withdrawal:effects`.
- **Cause:** annotation typos in the upstream AGB-DE CSV.
- **Fix:** `clean.SUBTOPIC_TYPOS` / `fix_subtopics`, applied in the pipeline as step 7 of `clean.clean_corpus`. `data.load` still returns the raw data so the notebook can show the defects. A check of the full vocabulary found no other misspellings.
- **Lesson:** list every value of a categorical column with its count; misspellings show up as near-duplicate rare values.

### 2026-12-18: Label leaks into the model input through the title

- **Area:** data
- **Symptom:** found in review, missed by the first EDA pass: 9 rows have a subtopic label as their `title` (ids 2269, 2490, 3308, 3537, 3552, 3553, 3559, 3561, 3682, e.g. `payment:methods`). Ids 3552/3553 are titled `payment:methods` but labelled `conclusionOfContract`.
- **Cause:** annotation values ended up in the title column. Because `input_text = title + "\n" + text`, the model reads the annotation as a feature.
- **Fix:** `clean.is_label_string` detects them; the notebook recommends blanking these titles (step 2) and shows the rows in section 4.2.
- **Lesson:** run every artifact check on *all* columns that feed the model, not just `text`.

### 2026-12-18: Quadratic regex on long tokens in `clean.py`

- **Area:** data
- **Symptom:** found in review: `mask_entities`/`repair_lost_chars` took 23-31 s on a 40k-character token like `"a." * 20000`.
- **Cause:** unbounded patterns such as `\b[\w.-]+\.(?:com|de)` and `[\w.+-]+@`: from every start position the engine scans to the end of the token and backtracks, which is O(n²).
- **Fix:** bounded repetitions modelled on DNS limits (`[\w-]{1,63}`, at most 10 dots, e-mail local part `{1,64}`, phone `{7,25}`). Tests with adversarial 40k-character inputs must finish in under 1 s ([test_clean.py](../tests/test_clean.py)).
- **Lesson:** user-uploaded text (PDF extracts) can contain huge space-free runs; bound every `+`/`*` in patterns that are not anchored.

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
