# Results and reading

What the models in this repo achieve so far, how to read the numbers, and what they mean for the next steps. Each section points to the notebook or report with the full tables. Newest results on top.

**Task.** Give each clause of a German consumer contract (AGB) one of 22 topics (payment, delivery, withdrawal, ...), using AGB-DE (Braun and Matthes, ACL 2024, CC-BY-SA 4.0): 3,764 expert-labelled clauses from 93 contracts. After cleaning there are 3,733 clauses (`clean.clean_corpus`, notebook 01).

**How we score.** The split is by contract, never by clause: shops reuse legal templates, so a random clause split scores the model on text it has already seen (+2.9 macro-F1 in the baseline's cross-validation). 17 contracts (767 clauses) are held out as the test set and are never used for training or model selection. Macro-F1 averages over the 21 topics that have test clauses (`changes` has none). Each result is also reported without the 150 test clauses (19.6%) that have a near-copy among the training clauses. That second score shows how much of the result comes from recognising copied templates.

---

## 3. gbert-base on 45 shops outside AGB-DE (notebook 04, 2026-12-20)

`notebooks/04_predict_collected.ipynb`. The fine-tuned gbert-base (seed 43, chosen by validation) predicts topics for 2,863 clauses from 45 public German AGB collected in 2026 (shops not in AGB-DE, and no versions of its test contracts). These clauses have **no gold labels**, so this section measures how sure the model is, not how accurate it is.

**The local model is the trained model.** On a laptop CPU it reproduces the seed-43 test score exactly (accuracy 84.6%, macro-F1 80.0%). Predicting the 2,863 clauses takes about 6 minutes on CPU.

**Unsure clauses are 5x more common than on AGB-DE test.**

| Set | Clauses | Median confidence | Below 50% confidence |
|---|---|---|---|
| AGB-DE test | 767 | 0.97 | 3.3% |
| Collected shops | 2,863 | 0.93 | 17.7% |

On AGB-DE test, clauses below 50% confidence are right only 32% of the time (86% above 50%). So about 500 collected clauses are likely wrong or fit no topic.

**The 22 topics fit shops selling goods, not services and subscriptions.**

| Sector group | Sectors | Below 50% | Median confidence |
|---|---|---|---|
| Goods | sports, photo and print, small webshops, tickets, pets, energy, furniture, electronics, pharmacy, fashion | 0-13.6% | 0.97-0.98 |
| Services and subscriptions | dating, airlines and rail, gyms, car sharing, SaaS and apps, education, streaming, travel | 23-33% | 0.72-0.88 |

Marketplaces, insurance and groceries sit in between (10.6-15.6%). AGB-DE was built from webshop terms, so this is the gap one would expect.

**Termination is the clearest missing topic.** Themes are found by keyword match (rough: a keyword match is not a label):

| Theme | Clauses | Median confidence | Below 50% | Where the model puts them |
|---|---|---|---|---|
| Termination / contract term | 292 | 0.70 | 31% | conclusionOfContract 27%, applicability 21% |
| Availability / maintenance | 95 | 0.58 | 44% | conclusionOfContract 32%, liability 16% |
| User obligations | 54 | 0.69 | 28% | personalData 31%, intellectualProperty 26% |
| Platform as intermediary | 229 | 0.85 | 23% | conclusionOfContract 33%, applicability 20% |
| Customer account | 192 | 0.93 | 14% | personalData 31%, conclusionOfContract 31% |
| All collected | 2,863 | 0.93 | 18% | |

- **Termination:** large, unsure, and spread over unrelated topics. That is the pattern of a topic the list does not have.
- **Availability and user obligations:** also look uncovered.
- **Customer account:** mostly placed with confidence, so it may be covered.

**conclusionOfContract and applicability catch what does not fit.**
- conclusionOfContract is one of the two topics in 8 of the 10 most frequent low-confidence topic pairs.
- The pair applicability / conclusionOfContract alone accounts for 15% of the low-confidence clauses.
- Both are predicted more often than in AGB-DE (+4.1 and +5.4 percentage points), so their predicted share overstates how many clauses really belong there.
- This fits the AGB-DE taxonomy, where conclusionOfContract is broad by design: it covers order steps, when the contract becomes binding, order changes and restrictions, definitions of terms, and the company's withdrawal.

**Other shifts in topic shares:**
- **Rarer:** delivery (-5.7 points), withdrawal (-5.1) and retentionOfTitle (-2.0). This fits a mix with fewer shipped goods.
- **More frequent:** intellectualProperty (+3.4), plausibly software licences.
- **Never predicted:** `changes` (amendments to the terms). It makes up only 0.3% of the training clauses, so the model has hardly learned it, although such clauses are common in subscriptions.

**Limits.**
- **Few shops per sector:** most sectors have 1-3 shops, so sector numbers describe those shops more than the sector.
- **Rough themes:** a keyword match is not a label. For example, "kündig" also appears in withdrawal clauses.
- **Confidence is not correctness:** on unfamiliar text a model can be confidently wrong. Without gold labels these numbers point to problems; they do not measure them.

## 2. Fine-tuned encoder: gbert-base (notebook 03, 2026-12-19)

`notebooks/03_finetune_encoder.ipynb`. deepset/gbert-base fine-tuned on a Colab T4, 3 seeds, about 18 minutes per seed. Mean ± standard deviation over seeds:

| Held-out test (767 clauses, 17 contracts) | TF-IDF baseline | gbert-base | Gain |
|---|---|---|---|
| Accuracy | 82.1% | **85.1% ± 0.4** | +3.0 pts |
| Macro-F1 | 78.6% | **81.0% ± 0.8** | +2.4 pts |
| Accuracy, without near-copies | 79.7% | **83.5%** | +3.8 pts |
| Macro-F1, without near-copies | 75.4% | **78.2% ± 0.8** | +2.9 pts |

- **Real gain:** every seed beats the baseline on all four rows, and the macro-F1 gain is about 3 times the seed spread.
- **Less template memory:** the gain is larger on clauses without a near-copy in training, so gbert relies less on memorised templates than keyword matching does.
- **Per topic:** the biggest gain is `personalData` (F1 0.36 → 0.63, but only 11 test clauses and std 0.10). Small losses occur only on topics with 24 or fewer test clauses, which is within noise.
- **Main errors:** delivery → conclusionOfContract, and applicability ↔ conclusionOfContract. These are neighbouring topics with a fuzzy boundary in AGB text. The same pair shows up again on the collected shops (section 3).
- **Model kept:** seed 43, chosen by validation score, never by test score.

## 1. Baseline: TF-IDF + logistic regression (2026-12-18)

`reports/baseline.md` (full per-topic table), notebooks 01-02.

| Evaluation | Clauses | Accuracy | Macro-F1 |
|---|---|---|---|
| Random clause split (5-fold CV) | 2,966 | 87.8% | 84.8% |
| Contract split (5-fold CV) | 2,966 | 84.7% | 81.9% |
| Contract split, held-out test | 767 | 82.1% | 78.6% |
| Held-out test without near-copies | 617 | 79.7% | 75.4% |

The random split overstates the score by about 3 macro-F1 points; this is why every result here uses the contract split.

---

## Next steps

1. **Check the topic gap before adding labels.** Confidence alone cannot separate "between two known topics" from "no topic fits". Two independent checks:
   - **Novelty detection (local, CPU).** For each clause, take gbert's vector and measure its distance to the AGB-DE training clauses. Set the threshold on AGB-DE test, where every clause has a topic.
   - **A judge.** A judge (a decision/classification model or an LLM) scores the 22 topics against an explicit "none of these" option. The topics are described with the AGB-DE taxonomy (topics and subtopics, Appendix A of the paper). First calibrate it on AGB-DE test.

   Clauses both checks flag as uncovered are clustered and named by reading samples.
2. **If the gap holds, add topics** (termination first). Steps:
   - Write a short codebook.
   - Label about 30-50 clauses per new topic across several shops.
   - Keep some shops out of training for evaluation.
   - Train new classifier rows on the frozen gbert encoder. This runs on CPU and leaves the 22 existing topics unchanged. Unfreeze the last layers only if the new topics score too low.
3. **Re-check `changes`.** It exists in the label set but is almost absent from training data.
