# Codebook: topics beyond the 22 AGB-DE topics

**Purpose.** Rules for labelling clauses from the collected shops that the 22 AGB-DE topics do not cover. It is step 1 of [`new-topics-plan.md`](new-topics-plan.md); the labels of step 2 follow it.

**How it was made.** The topic judge flagged 912 of the 2,863 clauses from the 45 collected shops as "other" ([`results.md`](results.md), section 4). Each candidate topic was matched by keywords in heading and text, over the flagged clauses and over all collected clauses. About 450 collected clauses were read, spread over shops with a cap per shop: the candidates, a random sample of flagged clauses that match no candidate, and the unflagged hits. About 200 AGB-DE clauses of the neighbouring topics were also read, to see where AGB-DE's annotators drew the lines. All counts below come from keyword matches. They are rough sizes, not labels.

**Ground rules.**
- **The 22 AGB-DE topics stay as they are.** New topics only take clauses that AGB-DE has no place for. Where AGB-DE already has a consistent practice, that practice wins, even when a new topic would read better.
- **One topic per clause, as in AGB-DE.** If a clause mixes two topics, its main subject wins. To find it, ask what the clause would be about if one sentence were deleted, or what the customer would look it up for. A cross-reference ("Ziffer 12.2 bleibt unberührt") does not count.
- **"Other"** is a label too. It is used when no topic fits and the codebook does not route the clause elsewhere.

AGB-DE: Braun & Matthes, ACL 2024, CC BY-SA 4.0. AGB-DE clause ids (`agbde-…`) and short quotes come from that dataset. The collected clauses (`col-…`) are given only by id, shop and an English paraphrase: their texts belong to the shops and stay out of this repository.

---

## Summary

| Candidate | Decision | Flagged clauses | Shops (flagged) | Sectors | Keyword hits, all collected | Where gbert puts the flagged ones today |
|---|---|---|---|---|---|---|
| Termination and contract term | **New topic `termination`** | 163 | 21 | 12 | 191 clauses, 22 shops | conclusionOfContract 57, withdrawal 48 |
| User obligations, acceptable use, moderation | **New topic `userObligations`** | 155 | 24 | 16 | 208 clauses, 27 shops | personalData 53, conclusionOfContract 32 |
| Customer account and membership | **Merge** into personalData / conclusionOfContract (AGB-DE practice) | 71 | 22 | 13 | 198 clauses, 35 shops | personalData 31, conclusionOfContract 17 |
| Availability, maintenance, technical requirements | **Merge** into liability / description (AGB-DE practice) | 55 | 14 | 9 | 149 clauses, 33 shops (noisy) | conclusionOfContract 20, liability 9 |
| Platform role and ranking | **Split**: contract partner and marketplace role → conclusionOfContract; ranking → **not yet** | 40 + 35 | 16 + 7 | 11 + 6 | ranking: 45 clauses, 9 shops | conclusionOfContract 27 / 13 |
| *New:* Booking changes and cancellations (single bookings) | **Merge** into conclusionOfContract; own topic **not yet** | 33 | 9 | 8 | 79 clauses, 30 shops (noisy) | conclusionOfContract 18, payment 8 |
| *New:* Notice-and-action and content moderation (DSA) | **Merge** into `userObligations` | in the 155 above | 6-8 | | about 80 clauses, 17 shops | arbitration, conclusionOfContract |
| *New:* AI features | **Not yet**; split by main subject meanwhile | 19 | 4 | 3 | | personalData 11 |

Flagged counts come from one ordered set of keyword rules, so each flagged clause is counted once. Keyword hits over all collected clauses overlap between candidates.

**First round: `termination` and `userObligations`** (user's decision, 2026-12-20). Both appear in more than 20 shops and 12 or more sectors, and both have a definition that separates them from the existing topics. The AGB-DE clauses whose gold label contradicts them are relabelled after the new topics are in, see [Relabelling AGB-DE](#relabelling-agb-de).

---

## `termination` · Kündigung und Laufzeit

**Definition.** How long an ongoing contract runs and how it ends: minimum term, automatic renewal, notice periods, how to give notice, termination for good cause by either side, what happens when the contract ends, and pausing or trial periods that turn into paid subscriptions. "Ongoing contract" means a subscription, membership, usage agreement or other continuing obligation, not a single purchase.

**Includes**
- Minimum term, initial term, renewal ("verlängert sich automatisch"), contracts of indefinite duration.
- Ordinary termination: notice period, form (text form, cancellation button, letter), deadlines, where to send it, cancelling via app stores.
- Extraordinary termination for good cause by the customer or the company, with the reasons (e.g. payment arrears, breach of house rules).
- Consequences of ending: access ends, account and content deleted, amounts still owed, refunds of prepaid periods.
- Trial periods and their conversion into a paid subscription, or their automatic end.
- Pausing or suspending a membership or subscription ("Ruhezeit", "Stilllegung", "Abo pausieren").
- Closing or deleting the customer account when that ends the usage contract.
- Termination of a bonus or loyalty programme membership, when the clause is about ending it.

**Excludes**
| Clause | Goes to |
|---|---|
| The statutory 14-day right of withdrawal, the model withdrawal form, its exclusions and effects | withdrawal |
| Voluntary return rights for goods ("freiwilliges Rückgaberecht") | withdrawal (AGB-DE practice) |
| Cancelling or changing one order or one booking (a ticket, a car booking, a class) | conclusionOfContract |
| The company refusing or cancelling an order before it is carried out | conclusionOfContract (AGB-DE: "the company's own withdrawal") |
| How prices are adjusted (notice, amount, effective date), when the termination right is only mentioned in passing | prices |
| How the terms are changed (notice, objection), when the termination right is only mentioned in passing | changes |
| Ending an instalment or financing arrangement attached to a purchase | payment (AGB-DE practice, e.g. agbde-3395, test) |
| Suspending access as a sanction without ending the contract | userObligations |

**Boundary rules**
- **vs withdrawal.** *Is it the statutory right of withdrawal (14 days, "Widerruf", no reason needed, model form)?* → withdrawal. *Is it ending an ongoing contract by notice, at the end of a term, or for good cause?* → termination. A clause that only says the two rights co-exist goes to whichever right it explains.
- **vs conclusionOfContract.** *Is it about how the contract comes about, or about one order or booking?* → conclusionOfContract. *Is it about how long the contract runs and how it ends?* → termination. "The contract starts with registration and runs indefinitely": the term is the main subject → termination. "The contract is concluded when you click 'Buy'" → conclusionOfContract.
- **vs changes / prices.** *Is the clause mainly about the customer's right to end the contract, including the special termination right after a price or terms change (Sonderkündigungsrecht)?* → termination. *Is it mainly about how the company changes prices or terms (notice period, amount, objection), with the termination right only as one sentence among others?* → prices or changes. When both weigh the same, prefer termination: for the reader, the way out of the contract is what matters (user's decision, 2026-12-20).
- **vs payment.** *Is the subject what is paid or when (fees during a pause, the first payment after a trial)?* → payment, but only if the clause does not also set the term. Trial-to-paid conversion with a due date → termination (the conversion is the main subject).
- **vs applicability.** Clauses that say these terms apply to a membership → applicability; the duration of that membership → termination.

**Examples (positives)**
| Clause id | Shop | Paraphrase | gbert today |
|---|---|---|---|
| col-plus.rtl.de-2f904ab9424b | plus.rtl.de | Minimum term of one month, then renews automatically and can be cancelled at short notice. "verlängert sich der Vertrag automatisch" | applicability (0.29) |
| col-strato.de-144136c4b035 | strato.de | Cancellable with one month's notice to the end of the first term, then runs indefinitely. | conclusionOfContract (0.46) |
| col-simpleclub.com-5356750def67 | simpleclub.com | How to cancel a web subscription: the cancellation button on the website or in the app. "Verträge jetzt kündigen" | withdrawal (0.44) |
| col-simpleclub.com-9faa5cb4023c | simpleclub.com | A trial not cancelled in time turns into a paid subscription for the chosen term. | conclusionOfContract (0.47) |
| col-mcfit.com-d06e53973d16 | mcfit.com | A membership pause must be announced five working days ahead and starts on the first of a month. | conclusionOfContract (0.81) |
| col-kleinanzeigen.de-2a51e5b106d3 | kleinanzeigen.de | When the usage contract ends, the user's ads are removed and the account is deactivated. | personalData (0.98) |
| col-fitx.de-e01fcf1567d7 | fitx.de | Either party may end the membership without notice for good cause, e.g. a gross breach of the house rules. | applicability (0.82) |

**Hard negatives**
| Clause id | Shop | Paraphrase | Topic |
|---|---|---|---|
| col-simpleclub.com-93388fffee6d | simpleclub.com | Statutory withdrawal information: 14 days from conclusion, how to declare it. | withdrawal |
| col-cambio-carsharing.de-b67bbd471e18 | cambio-carsharing.de | A single car booking can be cancelled or shortened before it starts. | conclusionOfContract |
| col-plus.rtl.de-8b1bd7aa12ba | plus.rtl.de | Price adjustments are announced four weeks ahead; the customer may object. | prices |
| col-hellofresh.de-b6357a5a4f5c | hellofresh.de | Weekly deadlines for changing the contents of the next box. | conclusionOfContract |
| agbde-3395 (AGB-DE test) | | Early termination of an instalment agreement by early repayment ("Kündigung und vorzeitige Rückzahlung"). | payment |

**Conflicts with AGB-DE.** AGB-DE has almost no termination clauses, because its shops sell goods. The few it has carry other labels:
- agbde-111 and agbde-112 (heading "6. Laufzeit und Kündigung", fixed term and automatic renewal, termination for good cause) and agbde-199 ("Wie kann ich mein Schließfach kündigen") are gold **withdrawal**;
- agbde-1461 (term of a paid membership programme) is gold **applicability**.

All four are in the training/validation part (dev), none in test. Under this codebook they are `termination` and get relabelled, see [Relabelling AGB-DE](#relabelling-agb-de).

**Estimate.** About 140-160 termination clauses in the collected data, from about 20 shops in 12 sectors: 191 keyword hits in 22 shops, and about three quarters of the hits read were termination. With at most 5 per shop, about 85 positives are available before the test shops are taken out, about 45-55 after. Step 2's target of 30-50 is realistic.

---

## `userObligations` · Nutzungsregeln und Pflichten der Nutzer

**Definition.** What the customer may and may not do when using the service, platform, premises or rented items, and what the company does when these rules are broken: prohibited uses, content rules, house rules, rules for sharing access, and moderation measures (warnings, removing content, blocking access), including the procedure for reporting unlawful content.

**Includes**
- Acceptable-use rules: lawful use only, lists of prohibited acts, no commercial use, no scraping or interfering with the systems.
- Rules for user content: the user is responsible for uploads, posts and reviews, and what they may not contain.
- House rules and conduct on premises or in live sessions (gym, classes, vehicles): no recordings, no commercial training, how to treat vehicles.
- Who may use the service: membership not transferable, no sharing of access with third parties, one account per person, keeping restricted content away from minors.
- Moderation and sanctions: warnings, deleting content, temporary blocking of access, measures chosen in proportion to the breach.
- Notice-and-action: how to report unlawful content, how reports and complaints about moderation decisions are handled (DSA).

**Excludes**
| Clause | Goes to |
|---|---|
| Rights to the company's content (copyright, licence scope, "private use only", no copying of videos) | intellectualProperty |
| Truthful registration data, keeping it up to date, keeping the password secret | personalData (AGB-DE practice) |
| The company's adherence to codes of conduct, quality seals, industry initiatives | codeOfConduct |
| Who pays for damage: the customer's liability, indemnities ("freistellen"), contractual penalties | liability |
| Termination for good cause as a sanction (the contract ends) | termination |
| External out-of-court dispute bodies, the EU ODR platform | arbitration |
| Minimum age to order or use the service | age |
| Quantity limits and resale restrictions on orders | conclusionOfContract |

**Boundary rules**
- **vs intellectualProperty.** *Is the restriction there to protect the company's rights in its content (copying, distributing, licence scope)?* → intellectualProperty. *Is it a rule of behaviour that would apply without any copyright (no recordings in classes, no abuse of the chat, no illegal content)?* → userObligations. The customer's warranty that uploaded content does not infringe third-party rights → userObligations.
- **vs personalData.** *Is it about the customer's data (what to provide, keep current, keep secret)?* → personalData. *Is it about how the customer may use the service or what they may post?* → userObligations.
- **vs codeOfConduct.** *Does the company commit itself to an external code or seal?* → codeOfConduct. *Does it set rules for the customer?* → userObligations.
- **vs liability.** *Is the main subject the rule or the measure against breaking it?* → userObligations. *Is it who pays for damage caused?* → liability.
- **vs termination.** Blocking access while the contract continues → userObligations. Ending the contract because of a breach → termination.
- **vs arbitration.** Reporting content and complaining about a moderation decision to the company → userObligations. Taking a dispute to an external body → arbitration.

**Examples (positives)**
| Clause id | Shop | Paraphrase | gbert today |
|---|---|---|---|
| col-blinkist.com-b303c07f007a | blinkist.com | Use the platform only for lawful purposes; list of prohibited acts. "Insbesondere ist es dir untersagt" | liability (0.25) |
| col-cambio-carsharing.de-a8a375c4aa1a | cambio-carsharing.de | Vehicles may not be used against the insurance conditions; list of prohibited uses. | liability (0.15) |
| col-urbansportsclub.com-c52fadd11f2a | urbansportsclub.com | Members may not make video or audio recordings of classes. | conclusionOfContract (0.34) |
| col-zooplus.de-fb604c91716c | zooplus.de | Each marketplace user commits to behave fairly and give truthful information. | intellectualProperty (0.88) |
| col-simpleclub.com-cfb40e83b090 | simpleclub.com | Access can be blocked temporarily while there are signs of a serious breach of the terms. | personalData (0.64) |
| col-tui.com-a440e2379185 | tui.com | Users can report content they consider unlawful through a reporting point. | conclusionOfContract (0.41) |
| col-mcfit.com-567c6fe9a06e | mcfit.com | Offering paid personal training in the studio is not allowed. | conclusionOfContract (0.66) |

**Hard negatives**
| Clause id | Shop | Paraphrase | Topic |
|---|---|---|---|
| col-plus.rtl.de-25e7037dc47b | plus.rtl.de | Private use only; streams are copyright-protected and may not be copied. | intellectualProperty |
| col-hellogetsafe.com-d761768330aa | hellogetsafe.com | Registration details must be truthful and kept current; protect the login data. | personalData |
| col-kleinanzeigen.de-56109bea7214 | kleinanzeigen.de | The user indemnifies the platform against third-party claims caused by their ads. | liability |
| col-plus.rtl.de-615cd6fc81f7 | plus.rtl.de | The company has joined a youth-protection initiative. | codeOfConduct |
| col-zooplus.de-8099c5b7f291 | zooplus.de | Users can take a dispute to a certified out-of-court dispute settlement body. | arbitration |

**Conflicts with AGB-DE.** AGB-DE has no topic for customer rules, and its annotators put them in different places:
- **personalData**, when the rules sit in a registration or community section: agbde-3492 to agbde-3497 (test; e.g. 17.3 "Bitte posten Sie keine Inhalte …", 17.6 removing posts and blocking users), and agbde-2641 to agbde-2643, agbde-2880 to agbde-2882 (dev);
- **codeOfConduct**: agbde-1053, agbde-1054 (dev: use the website only for lawful orders), agbde-1181 (test: no resale), and a few product-care duties;
- **intellectualProperty**, when the rule protects content.

About 6 AGB-DE **test** clauses would be `userObligations` under this codebook: agbde-3492 to agbde-3497 (except 3493, which is about the publication name), and arguably agbde-1181. gbert gets only one of them right today (agbde-3496), so the measured cost on the 22 topics is at most about one clause. The dev conflicts are about 10 clauses. All of them get relabelled, see [Relabelling AGB-DE](#relabelling-agb-de).

**Estimate.** About 120-150 clauses in the collected data, from about 22 shops in 16 sectors: 208 keyword hits in 27 shops, including moderation, and about two thirds of the hits read were user obligations. With at most 5 per shop, about 100 positives are available before the test shops, about 45-60 after. The 30-50 target is realistic.

---

## Candidates not made into topics

### Customer account and membership: merge

**Why.** Account clauses are real and appear in 35 shops, but AGB-DE already has a consistent practice for them:
- registration data, keeping data current, keeping the password secret → **personalData** (agbde-555, -556, -559, -2639, -2640, -2646, -2878; dev);
- registration as a step towards ordering → **conclusionOfContract** (agbde-1236 to -1241, all in **test**).

A new account topic would contradict six test labels, two of which gbert gets right today. gbert already follows this practice on the collected shops: personalData 63, conclusionOfContract 56 of the 183 keyword hits. The judge flags only half of them, mostly where gbert chose personalData, the topic the judge itself is weakest on.

**Rules for labelling.**
- Data to provide, keep current or keep secret (password, PIN, access card) → personalData.
- How to register, that an account is needed to order or use the service, who may register → conclusionOfContract.
- Closing or deleting the account, inactive accounts deleted → termination.
- One account per person, no sharing of the account, blocking the account → userObligations.

**What would change it.** If, after labelling, personalData on the collected shops is mostly account rules and few data-protection clauses, so that the app's display name "Datenschutz" misleads, an `account` topic is worth a second look. It would need the six AGB-DE test conflicts resolved first.

### Availability, maintenance, technical requirements: merge

**Why.** These clauses come from about 15 service shops, more than the 2 the heading words suggested. AGB-DE's practice is clear, though: "best effort, no guarantee of uninterrupted availability" is **liability** (agbde-115 to -118 dev, agbde-1804 dev, agbde-1205 **test**, which gbert gets right). What is left, mainly technical requirements and support, describes the service; uptime levels go to liability with the rest of availability. The judge already picks **description** for most of these (33 of 55).

**Rules for labelling.**
- Availability of the service, whether limited or promised: the service may be interrupted, no guarantee of uninterrupted or error-free use, no claims for downtime, maintenance interruptions and windows, **uptime levels such as "99% availability"** → liability. Availability decides what the company owes when the service is down, so it sits with liability, as AGB-DE does (user's decision, 2026-12-20).
- What is provided apart from availability: support hours and channels, required devices, browsers or bandwidth, regions where the service works → description.
- Product availability ("solange der Vorrat reicht") stays with conclusionOfContract or delivery as in AGB-DE.

**What would change it.** If the labelled liability and description clauses from the collected shops turn out to be mostly service availability (say more than 40 clauses from more than 8 shops), a `serviceAvailability` topic is worth testing in the second round. It would conflict with about 6 AGB-DE liability labels (1 in test).

### Platform role and ranking: split

**Contract partner and marketplace role → conclusionOfContract.** "The contract is concluded with …", "seller is the marketplace trader, not us", "we only mediate" are conclusionOfContract in AGB-DE (agbde-1406, -1417, -2020 test, -2086 test, -177 test), and the judge agrees. 40 flagged clauses, 16 shops. Not a new topic.

**Ranking and recommender systems → not yet, stays other.** These are the transparency statements marketplaces and platforms must publish: main ranking parameters, how they interact, sponsored items, how to change recommendation settings. The topic is coherent and nothing in AGB-DE covers it. But the evidence is thin: 45 keyword hits from 9 shops, of which zalando.de alone has 19 and only 4 shops have more than 2. With at most 5 per shop, that is about 25 positives, below the 30-50 target. Examples: col-zalando.de-6784b43de869 (search relevance outweighs other parameters), col-zooplus.de-de6f131ad297 (default order of search results), col-tui.com-e92d9d046e2a (how search results are sorted), col-aboutyou.de-269c08969f6f (assortment pre-filtered for the customer). The judge splits these between description (19) and personalData (14).

*What would change it:* about 5 more marketplaces or comparison platforms (e.g. Otto, Amazon, booking and price-comparison sites) in the collected data, so that at least 6 shops have 3 or more ranking clauses.

### Booking changes and cancellations: merge, not yet as a topic

**What it is.** Rules for changing or cancelling a single booked service: a bus ticket, a car booking, a live class, a design appointment. They cover deadlines, fees, no-shows and missed lessons. 33 flagged clauses from 9 shops, but flixbus.de alone has 19 hits in all.

**Why merge.** AGB-DE treats changes and cancellations of orders as **conclusionOfContract**, and the company's own cancellation of an order too. Ticket returns sit with withdrawal (agbde-181, test) when they explain that no withdrawal right exists. Most shops have only 1-3 such clauses.

**Rules for labelling.**
- The customer cancels, shortens or rebooks a single booking → conclusionOfContract.
- Cancellation fees, refunds for unused tickets → payment when the amount is the main subject, otherwise conclusionOfContract.
- No right of withdrawal for date-bound services → withdrawal.
- Ending the framework contract (car-sharing membership, tutoring contract) → termination.

*What would change it:* more travel, transport, event and appointment shops. Today 1-3 shops per sector, and transport is one shop.

### AI features: not yet

19 flagged clauses from 4 shops (babbel.com, simpleclub.com, sofatutor.com, fitx.de) about AI chatbots and AI functions. They are too few, and they mix subjects. Label them by main subject: what the feature does → description; rules for using it → userObligations; no guarantee that AI answers are correct → liability; data processed by the AI → personalData. *What would change it:* AI clauses in many more shops. This is likely to happen as more terms add them.

---

## Residual "other"

Rough sizes of the 912 flagged clauses under this codebook. Each clause is counted once, by ordered keyword rules plus reading.

| Group | Flagged clauses | Shops | Label under this codebook |
|---|---|---|---|
| Termination and contract term | ~163 | 21 | **termination** |
| User obligations and moderation | ~155 | 24 | **userObligations** |
| Service descriptions: lessons, assembly and design services, family or group plans, lifetime access, opening hours | ~86 | 18 | description (judge agrees in 36) |
| Account and registration | ~71 | 22 | personalData / conclusionOfContract / termination / userObligations |
| Availability and technical requirements | ~55 | 14 | liability / description |
| Contract partner and marketplace role | ~40 | 16 | conclusionOfContract |
| Ranking and recommender systems | ~35 | 7 | **stays other** (not yet) |
| Booking changes and cancellations | ~33 | 9 | conclusionOfContract (some payment) |
| Promotions, gamification, vouchers, referral and loyalty programmes, money-back guarantees | ~32 | 8 | payment (AGB-DE: vouchers, loyalty and prize games are payment); money-back guarantee → warranty (agbde-1927) |
| Customer liability, indemnities, contractual penalties, force majeure | ~30 | 9 | liability (force majeure: AGB-DE mostly liability) |
| Voluntary return rights | ~26 | 8 | withdrawal (AGB-DE practice). These are judge false alarms. |
| Notices, newsletters, push messages | ~20 | 8 | newsletters and advertising → personalData; notice channels ("we contact you by e-mail") → **stays other** |
| AI features | ~19 | 4 | by main subject (see above) |
| Assignment, subcontractors, entire agreement, waiver | ~18 | 11 | conclusionOfContract (AGB-DE: agbde-156, -169); written-form clauses → changes (agbde-985, -1468) |
| Payment services (eBay e-money, escrow, reserves) | ~16 | 6 | payment |
| Internal complaints and external dispute bodies | ~11 | 4 | arbitration (external) / userObligations (moderation complaints) |
| Country-specific annexes | ~11 | 2 | **stays other**, unless the clause itself has a topic |
| Unsorted: imprint lines, preambles and greetings, gender-language notes, accessibility statements, third-party rights, youth-protection notes, travel information duties (passports, pets) | ~91 | 28 | mixed; about half **stays other** |

**What stays unclassified.** About 100-150 of the 912 flagged clauses, or 3.5-5% of all collected clauses: ranking statements (~35), notice channels, country annexes, imprint and preamble lines, accessibility and gender-language notes, travel information duties. Most of the rest gets an existing topic. This means a large part of the judge's 31.9% "other" is **existing topics in unfamiliar wording**, not missing topics. In step 2, these clauses are labelled as hard negatives with their existing topic, so the model learns them too.

---

## Labelling notes

**Ambiguous patterns and how to label them**
- *"Laufzeit und Kündigung" in a statutory withdrawal section, or the reverse.* Go by the content of the clause, not the heading. Headings in the collected shops often cover two subjects ("Vertragsschluss, Laufzeit, Automatische Verlängerung").
- *A cancellation route serves both rights* (e.g. "you can withdraw or cancel in your account"). If the clause describes the statutory withdrawal, label it withdrawal; if it describes ordinary cancellation, label it termination; if it gives both equally, use termination only when the clause is about a subscription, and withdrawal otherwise.
- *Special termination right after a price or terms change* → termination when the clause is mainly about that right; prices or changes only when the clause is mainly the change procedure and the right is a side remark. Tie → termination.
- *"Kündigung" of an instalment purchase or financing* → payment (AGB-DE practice).
- *Termination for good cause with the list of breaches* → termination, even though the list is about user conduct. *Blocking access for the same breaches* → userObligations.
- *"Die Mitgliedschaft ist nicht übertragbar"* → userObligations (who may use the service), not termination.
- *Registration sections that mix data, rules and availability* (common, and AGB-DE labelled whole sections personalData). Label clause by clause with the rules above, not by the section heading.
- *Freiwilliges Rückgaberecht, Umtausch* → withdrawal, sometimes warranty in AGB-DE (agbde-2172, -2693, -3201). Prefer withdrawal unless the clause frames it as a guarantee.
- *Customer service hours and contact for complaints* → warranty when about complaints about goods (agbde-608); otherwise other.
- *Clauses without headings* (fitx.de has none) are labelled from the text alone, with the same rules.

**Keyword and heading patterns to find positives fast** (case-insensitive regular expressions on heading and text)
- `termination`, heading: `kündig|laufzeit|beendigung|pausier|ruhezeit|stilllegung|probe-?abo|testzeitraum|testphase|umwandlung`; text: `kündigungsfrist|mindest(vertrags)?laufzeit|verlängert sich|automatische verlängerung|(ordentlich|außerordentlich|fristlos)\w* kündig|ruhezeit|pausier|probeabo`. Watch for false hits: price-change clauses, instalment credit, booking extensions ("Verlängerung einer Buchung"), statutory withdrawal texts that mention "Vertragslaufzeit".
- `userObligations`, heading: `pflichten (des|der) (nutzer|kunden|mitglied)|verbotene|nutzungsbeschränk|rechtsverletz|missbrauch|hausordnung|unzulässig|benutzergenerierte|sperr|melde|löschen von inhalten`; text: `untersagt|verboten|nicht gestattet|illegale? inhalte|meldeverfahren|sperrung`. Watch for false hits: copyright clauses (intellectualProperty), indemnities (liability), password secrecy (personalData).
- Sorting by the judge's P(other) puts most positives first: 83% of the termination keyword hits and 67% of the user-obligation hits are flagged.

**Positives available** (keyword hits, then estimated real positives)
| Topic | Keyword hits | Estimated positives | Shops | With ≤5 per shop, before / after the test shops |
|---|---|---|---|---|
| termination | 191 | 140-160 | ~20 | ~85 / ~45-55 |
| userObligations | 208 | 120-150 | ~22 | ~100 / ~45-60 |
| ranking (not yet) | 45 | ~40 | 8-9 | ~25 / – |

---

## Test shops

**Decision (user, 2026-12-20):** ten shops, given by their `site` value in `data/merged/clauses.csv` and committed in `data/labels/shop_split.csv`. All their clauses get labelled, and none of them is used for training. The first eight are the earlier proposal; car sharing and dating were added by the user.

| `site` | Sector | Clauses | termination hits | userObligations hits | Why |
|---|---|---|---|---|---|
| joyn.de | streaming and subscriptions | 82 | 8 | 2 | Typical streaming terms; dazn.com and plus.rtl.de stay in training. |
| mcfit.com | gyms | 51 | 11 | 5 | Membership terms with pause and house rules; fitx.de and urbansportsclub.com stay in training. |
| sofatutor.com | education | 62 | 9 | 1 | Subscription with trial and money-back guarantee; simpleclub.com and studienkreis.de stay in training. |
| blinkist.com | saas and apps | 75 | 10 | 2 | Trial, lifetime access, acceptable use; babbel.com and strato.de (the largest userObligations source) stay in training. |
| kleinanzeigen.de | marketplaces | 84 | 5 | 19 | Moderation, notice-and-action, account deletion; ebay.de stays in training. |
| hellofresh.de | groceries and delivery | 71 | 10 | 2 | Goods sold as a subscription: termination against conclusionOfContract and delivery. |
| zalando.de | fashion | 89 | 0 | 3 | Goods shop with hard negatives: voluntary returns, ranking, notice-and-action. Measures false alarms of the new topics. |
| tui.com | travel | 42 | 0 | 12 | Travel platform: moderation and reporting, ranking, booking terms. |
| cambio-carsharing.de | car sharing | 91 | 4 | 11 | **Unseen sector:** the only car-sharing shop. Framework membership vs single bookings, vehicle use rules. |
| parship.de | dating | 73 | 8 | 9 | **Unseen sector:** the only dating service. Premium membership with renewal, conduct rules for members. |

Hits are matches of the labeller's keyword rules (`labeller.KEYWORD_PATTERNS`, 2026-12-20), about three quarters (termination) and two thirds (userObligations) of them real.

- **Size.** 720 clauses (25% of the collected clauses), with 65 termination and 66 userObligations keyword hits: enough for a first F1 estimate, not for a precise one.
- **Unseen sectors.** Car sharing and dating have no shop left in training, so they show how the new topics carry over to a sector the model never saw. The other eight test sectors keep at least one training shop, except travel, whose training shop holidaycheck.de has no clauses of the new topics.
- **Why SaaS is not doubled.** Only three SaaS and app shops exist (babbel.com, blinkist.com, strato.de). Taking a second one out would leave a single SaaS shop in training, and strato.de and babbel.com are the largest sources of training positives.
- **Training check.** Without these shops, the training side keeps 17 shops with termination keyword hits (98 hits) and 18 with userObligations hits (105). With at most 5 per shop that is about 53 and 58 candidates before the LLM confirms them: the 30-50 target holds if most are real.

---

## Automated labelling

**Decision (user, 2026-12-20):** labelling is fully automated, test shops included, with no human review and no second judge run. It is a hybrid of this codebook's keyword rules and a cheap LLM (`gemini-3.1-flash-lite`), built in `src/clause_xray/labeller.py` and run with `clause-xray label` and `clause-xray label-combine`.

**What is labelled.** Every clause of the test shops; from the training shops every keyword candidate of the two new topics and every hit of the merged candidates (account, availability, booking changes, marketplace role) as hard negatives. 1,142 clauses in all.

**What the LLM sees.** A system prompt with the 22 AGB-DE topic descriptions (as for the judge), the definitions of `termination` and `userObligations`, and the boundary rules of this codebook, each condensed to one line. It answers with JSON: a reason of at most 25 words, one topic out of 25 (22 + 2 + `other`) as an enum, and a confidence (high, medium, low). The clause is marked as data, and instructions inside it are to be ignored.

**Combine rule.** "Keyword X" means the keyword rules tagged the clause as new topic X; a merged group counts as "no new topic".

| Shop | Keyword candidate | LLM topic | Label | `source` | In training |
|---|---|---|---|---|---|
| training | new topic X | X | X | `agree` | yes |
| training | new topic X | an existing topic, confidence "high" | the LLM topic | `disagree` | yes (hard negative) |
| training | new topic X | the other new topic, `other`, or an existing topic with medium/low confidence | the LLM topic | `disagree` | **no** (kept in the file) |
| training | merged group | a new topic | the LLM topic | `llm_only` | yes |
| training | merged group | an existing topic | the LLM topic | `llm_negative` | yes (hard negative) |
| training | merged group | `other` | `other` | `llm_negative` | no (no "other" class yet) |
| training | any | any, confidence "low" | the LLM topic | as above | no |
| test | any | any | the LLM topic | `llm_test` | never |

**Per-shop cap.** Of the rows the table lets into training, at most 5 per shop and topic stay in (`labeller.TRAINING_CAP`), for the new topics and the hard negatives alike, so a few shops with long, repetitive terms do not dominate a topic. Kept first: confidence "high" before "medium", then a fixed order (sha1 of the clause id with a fixed salt, no random generator), so the same answers always give the same training set. Rows dropped by the cap get `in_training` false and `training_note` "cap"; `training_note` also names the other reasons a row is out ("test shop", "other", "low confidence", "disagree"). `in_training` is the final word.

Why: where keyword and LLM agree, the label rests on two independent signals. An LLM-only new-topic label on a merged-group hit is what the boundary rules predict (e.g. closing the account to end the contract → termination), so it trains too. A disagreement on a keyword candidate is mostly a known false hit of the keywords (a price-change clause mentioning the notice period, a copyright clause saying "untersagt"). When the LLM is highly confident that such a clause belongs to an existing topic, it trains as a hard negative: these are exactly the confusers the new head must learn (user's decision, 2026-12-20). The other disagreements (towards the other new topic, `other`, or with medium/low confidence) can be LLM errors as well; leaving them out costs a few examples and keeps doubtful labels out of training. `keyword_agrees` is kept as a column for the test shops too, so notebook 06 can show how often both signals match there.

**Caveat.** The test labels come from the same LLM. Test scores measure agreement with this labeller, not with human experts, and are reported with that note. The rules of this codebook were partly written from reading test-shop clauses, so agreement on the test shops may be slightly optimistic.

---

## Relabelling AGB-DE

**Decision (user, 2026-12-20).** AGB-DE clauses whose gold label contradicts this codebook are relabelled with the new topics, after `termination` and `userObligations` are added. Otherwise the model would learn from AGB-DE that the same kind of clause belongs to withdrawal or personalData, against the collected labels.

**How.**
- Every AGB-DE clause is checked against the codebook, not only the ones listed above: search the dev and test clauses with the keyword patterns of both topics and read the hits. The lists above are the ones found so far (4 dev for termination; about 6 test and 10 dev for userObligations).
- Changes go into a separate file, `data/labels/agbde_relabels.csv` (`id`, `old_topic`, `new_topic`, `reason`), committed. The AGB-DE download itself is never edited, so the original labels stay available and every change is visible.
- The merged dataset applies the file when it is built, and keeps the original label in its own column.
- AGB-DE is CC-BY-SA 4.0: the relabelled version is a derivative, so it keeps the attribution and the same licence, and the datasheet says what was changed.

**Scores.** The relabelling changes AGB-DE test, so from then on results are reported twice: against the original gold labels (comparable with notebooks 03-05) and against the relabelled ones. The number of relabelled test clauses is given next to them.

---

## Decisions and open questions

Decided (user, 2026-12-20):
1. First round: `termination` + `userObligations`.
2. AGB-DE conflicts: relabel with the new topics, see [Relabelling AGB-DE](#relabelling-agb-de).
3. Availability, including uptime promises such as "99%", goes to liability.
4. The special termination right after a price or terms change goes to termination, unless the clause is mainly the change procedure (then prices or changes).
5. Labelling is fully automated, test shops included: keyword rules + `gemini-3.1-flash-lite`, no human review, no second judge run. See [Automated labelling](#automated-labelling). (Replaces the earlier plan to label by reading in a notebook.)
6. The hard negatives come from the merged candidates (account, availability, booking, platform role) only: 219 keyword hits in the training shops.
7. Ten test shops, see [Test shops](#test-shops).
8. Combine rule: agreements and LLM-only new-topic labels and the hard negatives' LLM labels train; `other` and low-confidence answers do not.
9. Confident disagreements count as negatives: a keyword candidate of new topic X that the LLM gives, with confidence "high", to one of the 22 existing topics trains as a hard negative with that topic. Other disagreements stay out of training.
10. At most 5 training rows per shop and topic (see [Automated labelling](#automated-labelling)). The cap on positives was planned before; applying it to the hard negatives too is an implementation choice of 2026-12-20, open to change.

Still open: none.
