# Plan: topics beyond the 22 AGB-DE topics

**Why.** The topic judge (notebook 05, `docs/results.md` section 4) flags about a third of the clauses from the 45 collected shops as outside the 22 AGB-DE topics, against 5% on AGB-DE test. The gap is in services and subscriptions. gbert cannot show it: it must pick one of the 22 topics and often does so with high confidence. Termination and contract term is the clearly supported candidate. The other candidates rest on few shops (see results, section 4).

**Goal.** gbert gives the right topic for the main uncovered clause types, starting with termination, while the 22 existing topics score as before. For clauses that still fit nothing, the app says so instead of showing a wrong topic.

**Principles.**
- **The 22 topics stay as they are.** AGB-DE test keeps measuring them, so results stay comparable with notebooks 03-05.
- **One topic per clause, as in training.** Only 1% of AGB-DE clauses have more than one topic.
- **Labels are made by a person.** The judge may suggest labels, but every label used for training or evaluation is confirmed by reading the clause.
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

**One source: the merged set.** Training and testing of the extended model both use `data/merged/clauses.csv` (AGB-DE + collected).
- New labels are joined to it by clause `id`.
- AGB-DE clauses keep their gold topic and their existing contract split (dev/test).
- Collected clauses get a **shop-level split**: evaluation shops or training shops, by `site`. It is recorded next to the labels in `data/labels/shop_split.csv` (`site`, `split`), so the split can be reproduced. In `clauses.csv` the collected clauses are all `train_only` today; the shop split replaces that for the extended model.

**What gets labelled.**
- **Positives:** for each new topic, 30-50 clauses from as many shops as possible, at most about 5 per shop so no single shop's wording dominates.
- **Hard negatives:** about 100 clauses from the collected shops that belong to an existing topic, above all the ones that look like a new topic (withdrawal, conclusionOfContract, personalData). Without them the model learns "collected-shop wording = new topic", because AGB-DE would be its only source of old-topic examples.
- **Evaluation shops:** pick about 8 of the 45 shops in advance, across sectors, and label all of their clauses fully. They are never used for training. A proposal with 8 shops (556 clauses) is in the [codebook](codebook.md#evaluation-shops-proposal-the-user-decides).

**How.**
- One CSV, `data/labels/new_topics.csv`, with columns `id`, `topic` and `note`, next to `data/labels/shop_split.csv`. Both are committed, because they hold clause ids and shop names only, never clause text: the collected AGB texts stay out of the repo.
- A small labelling notebook shows the clause, gbert's topic and the judge's suggestion, and writes the CSV.
- **Optional pre-labels.** A second judge run with the new topics as options, on the collected shops only (public text). It takes about an hour on the free tier, and it only sorts the clauses so that likely candidates come first.

**Done when:** the minimum counts are reached and the evaluation shops are fully labelled. Then a check table goes into the notebook: clauses per topic and shop, train against evaluation.

## Step 3: Train the new rows on the frozen encoder

1. Compute gbert's clause vectors once for every clause in the merged set (AGB-DE dev and test, and the collected shops). This takes about 6 minutes per 3,000 clauses on CPU, and the vectors are cached.
2. Extend the classifier from 22 to 22 + k outputs: the old 22 rows are copied unchanged, and the new rows are trained on the training vectors: AGB-DE dev plus the labelled collected clauses of the training shops, all taken from the merged set by `id` and split. Evaluation uses AGB-DE test and the evaluation shops. There are two variants to compare:
   - **(a) Only the new rows train.** The old rows stay frozen, so AGB-DE predictions can change only where a new topic wins.
   - **(b) The whole head trains**, starting from the old head.
3. Class weights, as in fine-tuning: the new topics have few examples.

**Done when:**
- AGB-DE test macro-F1 over the 22 topics drops by at most 0.5 points (now 80.0%);
- the new topics score well on the evaluation shops: target F1 0.7 or more for termination;
- a table compares old and new models on both test sets.

Two fallbacks if these targets are missed: unfreeze the last encoder layers (on Colab), or label more clauses.

## Step 4: "Not classified" for what still fits nothing

Some clauses will still fit no topic. The app should say "no topic fits" rather than show a confident wrong topic. Options, measured on the evaluation shops:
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
- Training and testing use the merged set (`data/merged/clauses.csv`).
- AGB-DE conflicts are relabelled with the new topics (step 3b), not kept.
- Availability, including uptime promises, goes to liability. The special termination right after a price or terms change goes to termination, unless the clause is mainly the change procedure.

Still open:
1. Whether to run the judge again with the new topics as pre-labels (step 2).
2. Which shops are the evaluation shops. Proposed in the codebook: joyn.de, mcfit.com, sofatutor.com, blinkist.com, kleinanzeigen.de, hellofresh.de, zalando.de, tui.com.
3. Whether to label in the notebook or in a spreadsheet.
4. Whether the hard negatives (step 2) come mainly from the merged candidates (account, availability, booking changes, marketplace role). Proposed: yes.
