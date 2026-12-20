# Plan: topics beyond the 22 AGB-DE topics

**Why.** The topic judge (notebook 05, `docs/results.md` section 4) flags about a third of the clauses from the 45 collected shops as outside the 22 AGB-DE topics, against 5% on AGB-DE test. The gap is in services and subscriptions. gbert cannot show it: it must pick one of the 22 topics and often does so with high confidence. Termination and contract term is the clearly supported candidate. The other candidates rest on few shops (see results, section 4).

**Goal.** gbert gives the right topic for the main uncovered clause types, starting with termination, while the 22 existing topics score as before. For clauses that still fit nothing, the app says so instead of showing a wrong topic.

**Principles.**
- **The 22 topics stay as they are.** AGB-DE test keeps measuring them, so results stay comparable with notebooks 03-05.
- **One topic per clause, as in training.** Only 1% of AGB-DE clauses have more than one topic.
- **Labels are made automatically** (user's decision, 2026-12-20): codebook keyword rules plus a cheap LLM, no human review. The price is that test scores measure agreement with the labeller, not with experts; every result says so.
- **Split by shop, never by clause.** It is the same reason as the contract split: shops reuse their own wording.
- **Frozen encoder first.** New classifier rows on top of the fine-tuned gbert, trained on CPU. Retraining the encoder only if this is not good enough.

---

## Step 1: Read and write the codebook

Read the flagged clauses (`data/merged/judge_flagged_<spec>.csv`), about 20 per candidate, spread over shops. For each new topic, write `docs/codebook.md`:
- the definition;
- what belongs in it, and what does not;
- the boundary with the nearest existing topics, with one example each.

The boundaries matter most:
- **termination** against **withdrawal**: cancelling a subscription is not the statutory right of withdrawal. Also against **conclusionOfContract** (contract term at signing) and **changes**.
- **customer account** against **personalData** and **conclusionOfContract**.
- **user obligations** against **codeOfConduct** (the company's own commitments) and **liability**.

A candidate becomes a topic only if it shows up in clearly more than 2-3 shops. Otherwise it stays "other" for now.

**Done when:** the codebook lists the new topics (expected: termination plus 0-3 others), each with a definition, boundaries and examples.

**State (2026-12-20): done, see [`codebook.md`](codebook.md).** About 450 collected and 200 AGB-DE clauses were read.
- **Proposed new topics:** `termination` (163 flagged clauses, 21 shops) and `userObligations` (155 flagged, 24 shops; it includes moderation and notice-and-action).
- **Merged into existing topics, following AGB-DE's practice:** customer account (personalData / conclusionOfContract), availability (liability / description), contract partner and marketplace role (conclusionOfContract), booking changes (conclusionOfContract).
- **Not yet:** ranking and recommender systems (8-9 shops, about 25 usable positives) and AI features (4 shops).
- **Most of the judge's "other" is existing topics in unfamiliar wording.** Only about 100-150 of the 912 flagged clauses stay unclassified.
- **Conflicts with AGB-DE gold:** a few AGB-DE clauses carry labels that contradict the codebook: 4 dev clauses for termination; about 6 test and 10 dev clauses for userObligations. They are listed in the codebook.

## Step 2: Label

**State (2026-12-20): built, not yet run.** `clause_xray.labeller`, `clause-xray label` / `label-combine` and notebook 06 (overview). The user starts the run. The LLM step can run in two ways with the same prompt and answer format: the Gemini API (`clause-xray label`) or Gemma 3 12B on a free Colab T4 (`clause-xray label-export` + notebook 07, see "Two labellers" below).

**One source: the merged set.** Training and testing of the extended model both use `data/merged/clauses.csv` (AGB-DE + collected).
- New labels are joined to it by clause `id`.
- AGB-DE clauses keep their gold topic and their existing contract split (dev/test).
- Collected clauses get a **shop-level split** by `site`: test shops or training shops. It is committed in `data/labels/shop_split.csv` (`site`, `split`, `sector`). In `clauses.csv` the collected clauses are all `train_only` today; the shop split replaces that for the extended model.

**Test shops (10, user's decision 2026-12-20):** joyn.de, mcfit.com, sofatutor.com, blinkist.com, kleinanzeigen.de, hellofresh.de, zalando.de, tui.com, cambio-carsharing.de, parship.de. 720 clauses, 25% of the collected clauses. The last two were added to the codebook's 8: car sharing and dating have one shop each, so they test sectors that training never sees. Every other collected shop (35) is a training shop. Reasons per shop in the [codebook](codebook.md#test-shops).

**What gets labelled** (counts from the keyword rules on the current merged set):

| Set | Group | Clauses | Shops |
|---|---|---|---|
| Test shops | every clause | 720 | 10 |
| Training shops | keyword candidates `termination` | 98 | 17 |
| Training shops | keyword candidates `userObligations` | 105 | 18 |
| Training shops | hard negatives: account / availability / booking / marketplace | 83 / 45 / 38 / 53 = 219 | 23 / 13 / 11 / 14 |
| **Total** | | **1,142** | 43 |

- **Positives:** all keyword candidates of the new topics in the training shops. No per-shop cap at labelling time; `label-combine` lets at most 5 rows per shop and topic into training (`labeller.TRAINING_CAP`, see the combine rule below). With the cap, the keyword hits give about 53 (termination) and 58 (userObligations) candidates, so the 30-50 target holds if most are confirmed.
- **Hard negatives:** only the codebook's merged candidates (account, availability, booking changes, marketplace role): clauses in service wording that belong to existing topics. Without them the model learns "collected-shop wording = new topic", because AGB-DE would be its only source of old-topic examples.

**How: automated hybrid, no human review** (user's decision, 2026-12-20).
1. **Keyword candidates.** The codebook's heading and text patterns (`labeller.KEYWORD_PATTERNS`) give each clause at most one candidate: a new topic, a merged group, or none. New topics are checked first.
2. **LLM label.** `gemini-3.1-flash-lite` (the cheapest generally available Gemini text model with structured output; `--model` overrides it) gets the codebook's definitions and boundary rules plus the 22 topic descriptions of the judge, and returns JSON: a short reason, one topic from an enum of 25 (22 + `termination` + `userObligations` + `other`) and a confidence (high/medium/low). The clause is sent as data in `<clause>` tags, with the instruction to ignore instructions inside it. A topic outside the enum is an error row, never a label. Answers are appended one at a time to `data/merged/labels_llm_<spec>.csv` (gitignored; the reasons can quote the shops' texts), resumable as for the judge.
3. **Combine** (`clause-xray label-combine`, no API) writes `data/labels/new_topics.csv` (`id`, `site`, `split`, `topic`, `source`, `in_training`, `training_note`, plus `keyword`, `keyword_agrees`, `confidence`, `model`, `spec`). It holds no clause text and no reasons, so it is committed. It always covers all shops: `label-combine --set train|test` is refused unless `--labels-out` names a separate file, so the committed file is never overwritten with a subset. Saved answers for an older text of a clause (`input_hash` differs, e.g. after a rebuilt merged set) are left out with a warning; `label` asks them again. The rule is in the [codebook](codebook.md#automated-labelling):
   - keyword X and LLM X → `agree`, trained;
   - LLM says a new topic on a merged-group hit → `llm_only`, trained;
   - keyword X and LLM an **existing** topic with confidence "high" → `disagree`, label = LLM topic, trained as a hard negative (user's decision 2026-12-20, see Decisions);
   - keyword X and LLM the other new topic, `other`, or an existing topic with medium/low confidence → `disagree`, kept but **not** trained;
   - merged-group hit and LLM an existing topic → `llm_negative` (hard negative), trained;
   - `other` and "low" confidence answers are never trained; test shops (`llm_test`) never;
   - **per-shop cap:** of the rows that would train, at most 5 per shop and topic (`labeller.TRAINING_CAP`) stay in, for the new topics and the hard negatives alike, so a few shops with long terms do not dominate. Kept are "high" before "medium" confidence, then a fixed order (sha1 of the clause id with a fixed salt), so the same answers always give the same training set. The others get `in_training` false and `training_note` "cap". `in_training` is the final word; `training_note` says why a row is out ("test shop", "other", "low confidence", "disagree", "cap").
4. **Notebook 06** shows the result: labels per topic and split, positives per shop after the cap (read from `training_note`), keyword/LLM agreement, the disagreements and how many of them train (ids only), gbert and the judge for orientation.

No second Decision 2 judge run: notebook 05's answers are used for orientation only.

**Caveat for every result.** The test labels come from the same LLM as the training labels and nobody checks them. Test scores therefore measure agreement with this labeller, not with human experts, and they can be optimistic where model and labeller make the same mistakes. The codebook rules in the prompt were also partly written from reading test-shop clauses, so agreement on the test shops may be slightly optimistic. This is reported with every number on the test shops.

**Cost and time** (`uv run clause-xray label --estimate`):
- Prompt: about 7,600 characters, about 2,160 tokens per request; with the clause about 2,300 input tokens per request (estimate of 2026-12-20, after the codebook rules missing from the prompt were added). Output: about 60 tokens (reason + two enums, "minimal" thinking).
- 1,142 requests: about 2.6 M input and 0.07 M output tokens. **Paid tier: about $0.76** ($0.25 / $1.50 per 1M tokens). **Free tier: $0.**
- Free-tier limits for Flash-Lite are not published (only shown in AI Studio). With the assumed 15 requests per minute and 1,000 per day (code defaults, 10% below them when running), the run takes about 90 minutes of requests over 2 days. If AI Studio shows other limits, pass `--rpm/--tpm/--rpd`.
- Daily limit: a run sends at most `--rpd` requests and then stops cleanly ("daily request budget reached after N requests; run the same command again tomorrow"); a 429 from the API that names a per-day quota stops it the same way at once, without retries. Saved answers stay, unsent clauses get no row, and the next day the same command continues. Per-minute 429s are retried as before.
- Context caching: not used. Explicit caching is not available on the free tier, and on the paid tier it would save at most about $0.50 for the whole run. The prompt was kept short instead (codebook rules condensed to one line each).

**Commands** (the user runs them):
```
uv sync --group judge
uv run clause-xray label --estimate     # counts and estimate, nothing sent
uv run clause-xray label --limit 20     # pilot
uv run clause-xray label                # the rest; stops at the daily limit, run again the next day
uv run clause-xray label --retry-errors # only if the log reports failed clauses: asks them again
uv run clause-xray label-combine        # writes data/labels/new_topics.csv (all shops)

# alternative: Gemma 3 12B on Colab (notebook 07)
uv run clause-xray label-export --to "<Drive>/clause-x-ray/labels-in" --with-gemini-answers   # local, nothing sent
uv run python scripts/sync_to_drive.py
#   notebook 07 on a Colab T4: pilot (LIMIT = 50), then LIMIT = None
#   copy labels-out/labels_llm_<fingerprint>_gemma-3-12b.csv to data/merged/
uv run clause-xray label-combine --model-tag gemma-3-12b   # or --answers <csv>
```

### Two labellers: Gemini API or Gemma 3 12B on Colab

The keyword step and the selection always run locally (`labeller.select_clauses`, `keyword_candidate`); only the LLM step has two options. Both build the prompt with `labeller.prompt_parts`, return the same JSON schema and write the same answers CSV (`labeller.result_columns`, with `input_hash`), so `label-combine` and the keyword-vs-LLM `source` work the same with either.

| | Gemini API (`clause-xray label`) | Gemma 3 12B on Colab (notebook 07) |
|---|---|---|
| Model | `gemini-3.1-flash-lite` | `google/gemma-3-12b-it-qat-q4_0-gguf` (Google's 4-bit QAT build), llama.cpp via `llama-cpp-python` 0.3.37 |
| Limits | free tier: about 1,000 requests a day (assumed), so 2 days | none; one Colab session, resumable after a disconnect |
| Output control | structured output (JSON schema) | JSON-schema grammar; unusable answers asked once more, then an error row |
| Decoding | model defaults (Google advises against temperature 0 for Gemini 3) | greedy (temperature 0), fixed seed, pinned model revision |
| Answers file | `data/merged/labels_llm_<spec>.csv` | `labels-out/labels_llm_<prompt fingerprint>_gemma-3-12b.csv` on Drive, copied to `data/merged/` |
| Data | public clause texts to Google's API | public clause texts to Colab (the user's Drive) |

Gemma on Colab, step by step (`clause_xray.local_llm`, notebook 07):
1. `uv run clause-xray label-export --to "<Drive>/clause-x-ray/labels-in" --with-gemini-answers` writes the selection (id, shop, split, group, keyword tag, the exact input text and its `input_hash`) and the prompt spec (instructions, topics, schema, fingerprint) as JSON. The folder must be outside the repo (or in a gitignored data folder): the export holds collected AGB texts. There is no default path. `--with-gemini-answers` copies Gemini's answers file for the current prompt along, when there is one, for the comparison.
2. `uv run python scripts/sync_to_drive.py` (the notebook imports `clause_xray` from Drive and refuses to run if the code's prompt differs from the exported one).
3. Hugging Face: accept the Gemma licence on the model page, add a read token as the Colab secret `HF_TOKEN`.
4. Notebook 07 on a T4 runtime with `LIMIT = 50`: a pilot that times itself and extrapolates to the full selection, and compares Gemma with Gemini per split and per topic (agreement, confusion of the disagreements, ids only). Then `LIMIT = None` for the rest.
5. Copy the answers file back to `data/merged/` and run `uv run clause-xray label-combine --model-tag gemma-3-12b` (or `--answers <file>`). Notebook 06 shows which labeller made the labels (`model` and `spec` columns).

Why llama.cpp and not vLLM or transformers: Gemma 3 overflows in float16 and the T4 has no bfloat16; sources and reasons in notebook 07, section 3.

Expected cost and time on a T4 (**estimates, not measured**): about 11 GB of the 15 GB VRAM (8.07 GB weights + ~2.3 GiB KV cache at 6,144 tokens + buffers); download and load a few minutes per session; the shared ~2,200-token instructions are cached, so each clause costs its own tokens plus ~60 output tokens. Expected a few seconds per clause, roughly 1-2.5 hours for the 1,142 clauses. The pilot measures the real number.

**Which labeller is used is the user's decision, after the 50-clause comparison** in notebook 07 (agreement with Gemini per topic, especially on `termination` / `userObligations`). Gemma's labels are model labels like Gemini's: the caveat above holds for both.

**Done when:** every selected clause has a valid answer, `new_topics.csv` is committed, and notebook 06 shows at least 30 training positives per new topic after the cap.

## Step 3: Train the new rows on the frozen encoder

1. Compute gbert's clause vectors once for every clause in the merged set (AGB-DE dev and test, and the collected shops). This takes about 6 minutes per 3,000 clauses on CPU, and the vectors are cached.
2. Extend the classifier from 22 to 22 + k outputs: the old 22 rows are copied unchanged, and the new rows are trained on the training vectors: AGB-DE dev plus the labels of the training shops with `in_training` set in `new_topics.csv` (the per-shop cap of 5 per topic is already applied there), all taken from the merged set by `id`. Evaluation uses AGB-DE test and the 10 test shops. There are two variants to compare:
   - **(a) Only the new rows train.** The old rows stay frozen, so AGB-DE predictions can change only where a new topic wins.
   - **(b) The whole head trains**, starting from the old head.
3. Class weights, as in fine-tuning: the new topics have few examples.

**Done when:**
- AGB-DE test macro-F1 over the 22 topics drops by at most 0.5 points (now 80.0%);
- the new topics score well on the test shops: target F1 0.7 or more for termination (agreement with the LLM labeller, see the caveat in step 2);
- a table compares old and new models on both test sets.

Two fallbacks if these targets are missed: unfreeze the last encoder layers (on Colab), or label more clauses.

## Step 4: "Not classified" for what still fits nothing

Some clauses will still fit no topic. The app should say "no topic fits" rather than show a confident wrong topic. Options, measured on the test shops (whose `other` labels come from the LLM labeller):
- **novelty score:** distance of the clause vector to the training clauses, still to be built;
- **low confidence:** a threshold on the top probability;
- **an explicit "other" class**, trained from labelled "other" clauses.

The threshold is set so that AGB-DE test stays near 5% false alarms, as for the judge.

## Step 5: In the app

- New topics in `app/topics.py`: German names, group, and whether they belong in "Read first". Termination clearly does.
- "Not classified" shown as its own group.
- `docs/results.md` updated, and a new model version in the app.

---

## Step 3b: Relabel AGB-DE conflicts

After the new topics work on the collected shops: relabel the AGB-DE clauses whose gold label contradicts the codebook (user's decision, 2026-12-20). The changes are kept in `data/labels/agbde_relabels.csv`; the original labels are never overwritten. Then retrain the new rows and report AGB-DE test against both the original and the relabelled labels. Details in [the codebook](codebook.md#relabelling-agb-de).

---

## Decisions

Decided (user, 2026-12-20):
- First round: `termination` + `userObligations`.
- Training and testing use the merged set (`data/merged/clauses.csv`); labels are joined by clause `id`.
- AGB-DE conflicts are relabelled with the new topics (step 3b), not kept.
- Availability, including uptime promises, goes to liability. The special termination right after a price or terms change goes to termination, unless the clause is mainly the change procedure.
- Labelling is fully automated, test shops included: codebook keyword rules + an LLM from Google AI Studio, no human review step. (This replaces the earlier decision to label by reading in a notebook; notebook 06 is now an overview.)
- The labeller model is the cheapest and quickest Gemini text model: `gemini-3.1-flash-lite` (checked 2026-12-20), overridable with `--model`.
- No second Gemini Decision 2 judge run.
- The hard negatives come from the merged candidates (account, availability, booking changes, marketplace role) only.
- 10 test shops: joyn.de, mcfit.com, sofatutor.com, blinkist.com, kleinanzeigen.de, hellofresh.de, zalando.de, tui.com, cambio-carsharing.de, parship.de. All other collected shops train.
- Combine rule: agreements and LLM-only labels for the new topics and the LLM labels of the hard negatives train; `other` and low-confidence answers do not; the test label is the LLM label.
- Confident disagreements count as negatives (2026-12-20): when the keyword said new topic X but the LLM said one of the 22 existing topics with confidence "high", the clause trains as a hard negative with the LLM topic. Reason: these are the keyword false hits, e.g. price changes that mention a notice period or copyright clauses that say "untersagt", and they are exactly the confusers the new head must learn to keep out of the new topics. Disagreements towards the other new topic, `other`, or with medium/low confidence stay out of training. They keep `source` `disagree`; `in_training` / `training_note` tell the two kinds apart.
- Per-shop cap: at most 5 training rows per shop and topic (`labeller.TRAINING_CAP`), chosen high confidence first, then by a fixed hash order; applied in `label-combine`, visible as `training_note` "cap". Capping the hard negatives too (not only the positives) is an implementation choice of 2026-12-20, so a few shops do not dominate an existing topic either; open to change.

Still open:
- Which labeller makes the final labels, Gemini (API) or Gemma 3 12B (Colab, notebook 07). Both are built; the user decides after comparing them on the 50-clause pilot.
