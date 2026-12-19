"""Offline tests for the collected-clause filter (collect/filter.py).

No network and no collected data: every test builds a small in-memory frame. Texts are
invented in AGB style; none is copied from a collected document.
"""

import pandas as pd
import pytest

from clause_xray.collect import filter as cf

CLAUSE = "Der Kunde kann die Ware innerhalb von vierzehn Tagen ohne Angabe von Gründen zurücksenden."
CLAUSE_2 = "Für alle Streitigkeiten aus diesem Vertrag gilt das Recht der Bundesrepublik Deutschland."
CLAUSE_3 = "Die Lieferung erfolgt innerhalb Deutschlands in der Regel binnen drei bis fünf Werktagen."


def frame(rows: list[dict]) -> pd.DataFrame:
    """Collector-shaped frame; flags default to False."""
    base = {
        "contract": "a.de",
        "title": "§ 1 Allgemeines",
        "near_copy_of_test": False,
        "copy_in_agbde": False,
    }
    return pd.DataFrame([{**base, **r} for r in rows])


# ---------------------------------------------------------------------------
# Row rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Telefon: [TELEFON]",
        "Musterweg 12",  # fewer than 5 words
        "____________",
        "c. nicht autorisierte Werbung darstellen;",  # list item torn from its list
        "und schon kannst Du sofort bezahlen.",  # continues the previous row
    ],
)
def test_fragments(text):
    assert cf.is_fragment(text)


@pytest.mark.parametrize(
    "text",
    [
        CLAUSE,
        "Es gilt die gesetzliche Mängelgewährleistung.",
        "4.1 Verbrauchern steht grundsätzlich ein Widerrufsrecht zu.",
    ],
)
def test_real_clauses_are_not_fragments(text):
    assert not cf.is_fragment(text)


def test_contact_lines_only_when_short():
    assert cf.is_contact("Muster GmbH, Musterstraße 1, 12345 Berlin")
    assert cf.is_contact("Amtsgericht Musterstadt HRB 12345 B")
    assert cf.is_contact("Geschäftsführer: Max Muster, Erika Muster")
    assert cf.is_contact("Vorstand: Max Muster")
    # Amounts are not postcodes, and officers named in a sentence are contract text.
    assert not cf.is_contact("Die Haftung ist auf 10000 euro je Schadensfall begrenzt.")
    assert not cf.is_contact("Die Haftung ist auf 10000 Euro je Schadensfall begrenzt.")
    assert not cf.is_contact("Der Vorstand kann die Beiträge einmal jährlich anpassen.")
    assert not cf.is_contact("Über Ausnahmen entscheidet die Geschäftsführung im Einzelfall.")
    # A full sentence that names the seller's address is a contractParties clause: keep it.
    long = (
        "1.1 Die Website [URL] ist ein Angebot der Muster GmbH, Musterstraße 1, 12345 Berlin, "
        "nachstehend Verkäufer genannt, und richtet sich an Verbraucher und Unternehmer."
    )
    assert not cf.is_contact(long)


def test_form_and_navigation():
    assert cf.is_form_or_nav("- Bestellt am ()/erhalten am ()")
    assert cf.is_form_or_nav(
        "Unterschrift des/der Verbraucher(s) (nur bei Mitteilung auf Papier)"
    )
    assert cf.is_form_or_nav("nach oben")
    # "zurück zu treten" and "ausdrucken" inside a sentence are legal text, not navigation.
    assert not cf.is_form_or_nav(
        "Der Fahrgast hat das Recht, binnen 14 Tagen vom Vertrag zurück zu treten."
    )
    assert not cf.is_form_or_nav("Sie können den Vertragstext jederzeit ausdrucken.")


def test_headings():
    assert cf.is_heading("(5) Sonderbedingungen für Geschäftskunden")
    assert cf.is_heading("§ 3 Lieferung", title="§3 Lieferung")
    assert not cf.is_heading(CLAUSE)
    assert not cf.is_heading("Im Übrigen gelten die gesetzlichen Vorschriften.")


# ---------------------------------------------------------------------------
# filter_clauses
# ---------------------------------------------------------------------------


def test_reasons_and_order():
    df = frame(
        [
            {"text": CLAUSE},
            {"text": "Telefon: [TELEFON]", "near_copy_of_test": True},  # test copy wins
            {"text": "1. " + CLAUSE},  # renumbered exact duplicate
            {"text": CLAUSE_2, "copy_in_agbde": True},
            {"text": "Musterweg 12"},
        ]
    )
    out = cf.filter_clauses(df)
    assert out["drop_reason"].tolist() == [
        None,
        "near-copy of AGB-DE test",
        "exact duplicate in collection",
        "near-copy of AGB-DE dev",
        "too short / fragment",
    ]


def test_duplicate_keeps_first_live_copy():
    # The first copy is dropped as a test copy, so the second one is the copy to keep.
    df = frame(
        [
            {"text": CLAUSE, "near_copy_of_test": True, "contract": "x.de"},
            {"text": CLAUSE},
        ]
    )
    out = cf.filter_clauses(df)
    assert out["drop_reason"].tolist() == ["near-copy of AGB-DE test", None]


def test_template_copy_across_documents():
    near = CLAUSE.replace("Ware", "bestellte Ware")
    df = frame(
        [
            {"text": CLAUSE},
            {"text": near, "contract": "b.de"},
            {"text": CLAUSE_2, "contract": "b.de"},
        ]
    )
    out = cf.filter_clauses(df)
    assert out["drop_reason"].tolist() == [
        None,
        "near-copy in collection (template)",
        None,
    ]


def test_document_that_copies_a_test_contract_is_dropped_whole():
    # 5 of 40 clauses (12.5%) are test copies: the document is a version of a test contract.
    rows = [
        {"text": f"{CLAUSE_3} Variante {i}.", "contract": "t.de"} for i in range(35)
    ]
    rows += [
        {"text": f"{CLAUSE} Fall {i}.", "contract": "t.de", "near_copy_of_test": True}
        for i in range(5)
    ]
    # One shared test clause in a short document is template text, not a test contract.
    rows += [
        {"text": CLAUSE_2, "contract": "ok.de"},
        {"text": CLAUSE, "contract": "ok.de", "near_copy_of_test": True},
    ]
    out = cf.filter_clauses(frame(rows))
    t = out.loc[out["contract"] == "t.de", "drop_reason"]
    assert t.iloc[:35].eq("document is a version of an AGB-DE test contract").all()
    assert t.iloc[35:].eq("near-copy of AGB-DE test").all()
    assert out.loc[out["contract"] == "ok.de", "drop_reason"].tolist() == [
        None,
        "near-copy of AGB-DE test",
    ]


def test_close_to_test_needs_test_texts():
    df = frame([{"text": CLAUSE}, {"text": CLAUSE_2, "contract": "b.de"}])
    assert cf.filter_clauses(df)["drop_reason"].isna().all()
    out = cf.filter_clauses(df, test_texts=[CLAUSE.replace("vierzehn", "14")])
    assert out["drop_reason"].tolist() == [
        "close to AGB-DE test (similarity >= 0.8)",
        None,
    ]


def test_per_document_cap_is_seeded_and_exact():
    rows = [
        {
            "text": f"{CLAUSE_3} Regel Nummer {i} gilt hier besonders.",
            "contract": "big.de",
        }
        for i in range(10)
    ]
    # Near-copies of each other would be deduplicated first; make them distinct enough.
    rows = [
        {**r, "text": " ".join([w + str(i) for w in r["text"].split()])}
        for i, r in enumerate(rows)
    ]
    a = cf.filter_clauses(frame(rows), max_per_doc=4, seed=1)
    b = cf.filter_clauses(frame(rows), max_per_doc=4, seed=1)
    assert a["drop_reason"].isna().sum() == 4
    assert a["drop_reason"].equals(b["drop_reason"])


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="near_copy_of_test"):
        cf.filter_clauses(
            pd.DataFrame(
                {
                    "contract": ["a"],
                    "title": [""],
                    "text": [CLAUSE],
                    "copy_in_agbde": [False],
                }
            )
        )


def test_step_table_adds_up():
    df = frame([{"text": CLAUSE}, {"text": "Musterweg 12"}, {"text": "1. " + CLAUSE}])
    t = cf.step_table(cf.filter_clauses(df))
    assert t["Clauses dropped"].sum() == 2
    assert t["Clauses left"].iloc[-1] == 1
    assert list(t.index[1:]) == list(cf.REASONS)


# ---------------------------------------------------------------------------
# Dev-fold leakage (rule 1b)
# ---------------------------------------------------------------------------

# Invented clauses of two AGB-DE "dev contracts": 1 (fold 0) and 2 (fold 3).
DEV_1 = [
    "Der Mindestbestellwert beträgt zwanzig Euro pro Bestellung im Onlineshop.",
    "Gutscheine können nur vor Abschluss des Bestellvorgangs eingelöst werden.",
    "Die Ware bleibt bis zur vollständigen Bezahlung unser Eigentum.",
    "Rechnungen sind innerhalb von vierzehn Tagen ohne Abzug zu bezahlen.",
    "Teillieferungen sind zulässig, soweit sie dem Kunden zumutbar sind.",
    "Wir versenden Sperrgut ausschließlich per Spedition an die Bordsteinkante.",
]
DEV_2 = [
    "Die Montage der Möbel ist nur gegen gesonderte Vergütung möglich.",
    "Farbabweichungen bei Holzoberflächen stellen keinen Mangel der Ware dar.",
    "Kundenkonten ohne Bestellung werden nach drei Jahren gelöscht.",
    "Treuepunkte verfallen zwölf Monate nach ihrer Gutschrift ersatzlos.",
    "Bei Zahlung per Vorkasse gewähren wir zwei Prozent Skonto.",
]


def dev_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": DEV_1 + DEV_2,
            "contract": [1] * len(DEV_1) + [2] * len(DEV_2),
            "fold": [0] * len(DEV_1) + [3] * len(DEV_2),
        }
    )


def filler(doc: str, n: int) -> list[dict]:
    """``n`` distinct clauses that resemble neither AGB-DE nor each other."""
    return [
        {"text": " ".join(w + str(i) for w in CLAUSE_3.split()), "contract": doc}
        for i in range(n)
    ]


def test_version_of_a_dev_contract_is_linked_to_its_fold():
    rows = filler("v.de", 34)
    rows += [{"text": t, "contract": "v.de"} for t in DEV_1[:5]]  # 5 of 40 = 12.5%
    # A reworded clause of contract 2 (fold 3): would leak into fold 3's training data.
    rows += [{"text": DEV_2[0].replace("gesonderte", "eine gesonderte"), "contract": "v.de"}]
    out = cf.filter_clauses(frame(rows), dev=dev_frame())
    v = out[out["contract"] == "v.de"]
    assert v["linked_contract"].eq(1).all() and v["linked_fold"].eq(0).all()
    assert v["drop_reason"].iloc[:34].isna().all()
    assert v["drop_reason"].iloc[34:39].eq("near-copy of AGB-DE dev").all()
    assert v["drop_reason"].iloc[39] == cf.DROP_DEV_CLOSE


def test_reworded_dev_clause_in_its_own_fold_is_kept():
    rows = filler("v.de", 34)
    rows += [{"text": t, "contract": "v.de"} for t in DEV_1[:5]]
    # Close to contract 1 (the linked one, fold 0) but below the near-copy threshold.
    reworded = DEV_1[5].replace("Spedition", "Spedition oder Paketdienst")
    sim = cf.similarity_by_group([reworded], DEV_1 + DEV_2)["all"].iloc[0]
    assert cf.DEV_CLOSE_SIMILARITY <= sim < 0.9
    rows += [{"text": reworded, "contract": "v.de"}]
    out = cf.filter_clauses(frame(rows), dev=dev_frame())
    assert pd.isna(out["drop_reason"].iloc[39])
    assert out["linked_fold"].iloc[39] == 0


def test_version_of_dev_contracts_in_two_folds_is_dropped_whole():
    rows = filler("w.de", 30)
    rows += [{"text": t, "contract": "w.de"} for t in DEV_1[:5] + DEV_2[:5]]
    out = cf.filter_clauses(frame(rows), dev=dev_frame())
    assert out["drop_reason"].iloc[:30].eq(cf.DROP_DEV_AMBIGUOUS).all()
    assert out["linked_fold"].isna().all()


def test_unlinked_row_close_to_a_dev_clause_is_dropped():
    rows = filler("u.de", 10)
    rows += [{"text": DEV_2[1].replace("Holzoberflächen", "Massivholzoberflächen"), "contract": "u.de"}]
    out = cf.filter_clauses(frame(rows), dev=dev_frame())
    assert out["drop_reason"].iloc[:10].isna().all()
    assert out["drop_reason"].iloc[10] == cf.DROP_DEV_CLOSE
    assert out["linked_fold"].isna().all()


def test_text_shared_by_many_dev_contracts_does_not_link():
    # The same 5 clauses in three dev contracts: template text, not one contract's version.
    dev = pd.DataFrame(
        {
            "text": DEV_1[:5] * 3,
            "contract": [1] * 5 + [2] * 5 + [3] * 5,
            "fold": [0] * 5 + [0] * 5 + [1] * 5,
        }
    )
    rows = filler("g.de", 35) + [{"text": t, "contract": "g.de"} for t in DEV_1[:5]]
    out = cf.filter_clauses(frame(rows), dev=dev)
    assert out["linked_fold"].isna().all()
    assert out["drop_reason"].iloc[:35].isna().all()


def test_similarity_does_not_depend_on_the_batch():
    # The IDF comes from the reference only, so a clause scores the same alone or in a batch
    # (the filter scores all collected rows, the merged sanity check only the kept ones).
    ref = DEV_1 + DEV_2
    q = DEV_2[0].replace("gesonderte", "eine gesonderte")
    alone = cf.similarity_by_group([q], ref)["all"].iloc[0]
    batch = cf.similarity_by_group([q, CLAUSE, CLAUSE_2] * 20, ref)["all"].iloc[0]
    assert alone == pytest.approx(batch)
    assert cf.similarity_by_group([""], ref)["all"].iloc[0] == 0
