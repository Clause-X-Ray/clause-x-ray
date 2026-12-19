"""Offline tests for the AGB collector: fetch policy, link finding, AGB check, splitting, dedup.

No network: every test works on strings or small in-memory frames.
"""

import pandas as pd
import pytest

from clause_xray.collect import dedup, extract, find, policy
from clause_xray.collect.pipeline import load_sources

# ---------------------------------------------------------------------------
# robots.txt
# ---------------------------------------------------------------------------

ROBOTS = """
User-agent: *
Disallow: /checkout/
Disallow: /account

User-agent: clause-xray-research
Disallow: /intern/
"""


def test_robots_applies_rules_for_our_agent():
    ok, _ = policy.robots_decision(200, ROBOTS, "https://shop.de/agb")
    assert ok
    ok, why = policy.robots_decision(200, ROBOTS, "https://shop.de/intern/agb")
    assert not ok and "disallowed" in why


def test_robots_star_group_applies_when_no_own_group():
    robots = "User-agent: *\nDisallow: /agb\n"
    assert not policy.robots_decision(200, robots, "https://shop.de/agb")[0]
    assert policy.robots_decision(200, robots, "https://shop.de/")[0]


def test_robots_disallow_all():
    assert not policy.robots_decision(200, "User-agent: *\nDisallow: /\n", "https://x.de/agb")[0]


def test_robots_status_codes():
    assert policy.robots_decision(404, "", "https://x.de/agb")[0]  # no robots.txt: allowed
    assert not policy.robots_decision(403, "", "https://x.de/agb")[0]  # refused: stay out
    assert not policy.robots_decision(503, "", "https://x.de/agb")[0]  # unreachable: stay out
    assert not policy.robots_decision(None, None, "https://x.de/agb")[0]
    # Rate-limited robots.txt: its rules are unknown, so stay out (not "no robots.txt").
    assert not policy.robots_decision(429, "", "https://x.de/agb")[0]
    assert not policy.robots_decision(301, "", "https://x.de/agb")[0]


def allowed(robots: str, path: str) -> bool:
    return policy.robots_allowed(robots, "https://shop.de" + path)


def test_robots_longest_match_wins_not_file_order():
    # urllib.robotparser took the first matching line, so "Allow: /" allowed /agb.
    robots = "User-agent: *\nAllow: /\nDisallow: /agb\n"
    assert not allowed(robots, "/agb")
    assert allowed(robots, "/impressum")
    robots = "User-agent: *\nDisallow: /agb\nAllow: /agb/kunden\n"
    assert allowed(robots, "/agb/kunden")
    assert not allowed(robots, "/agb/haendler")
    # Equal length: the least restrictive rule (allow) wins.
    assert allowed("User-agent: *\nDisallow: /agb\nAllow: /agb\n", "/agb")


def test_robots_wildcards_and_end_anchor():
    robots = "User-agent: *\nDisallow: /*agb\nDisallow: /*.pdf$\n"
    assert not allowed(robots, "/de/agb")
    assert not allowed(robots, "/service/agb-shop")
    assert not allowed(robots, "/files/agb.pdf")
    assert not allowed(robots, "/files/agb.pdf?v=2")  # "/*agb" still matches
    assert allowed("User-agent: *\nDisallow: /*.pdf$\n", "/files/x.pdf?v=2")
    assert allowed(robots, "/impressum")
    # Query strings count, percent-encoding is decoded.
    assert not allowed("User-agent: *\nDisallow: /*?print\n", "/agb?print=1")
    assert not allowed("User-agent: *\nDisallow: /geschäftsbedingungen\n", "/gesch%C3%A4ftsbedingungen")


def test_robots_agent_groups():
    # Our own group replaces the * group entirely, even if it allows more.
    robots = "User-agent: *\nDisallow: /\n\nUser-agent: Clause-Xray-Research/1.0\nDisallow: /intern\n"
    assert allowed(robots, "/agb")
    assert not allowed(robots, "/intern/x")
    # Several user-agent lines share one group; groups for the same agent are merged.
    robots = "User-agent: foo\nUser-agent: *\nDisallow: /a\n\nUser-agent: *\nDisallow: /b\n"
    assert not allowed(robots, "/a") and not allowed(robots, "/b")
    # Empty Disallow, comments, unknown records and robots.txt itself.
    robots = "# hi\nUser-agent: *  # all\nCrawl-delay: 5\nDisallow:\nSitemap: /s.xml\n"
    assert allowed(robots, "/agb")
    assert allowed("User-agent: *\nDisallow: /\n", "/robots.txt")
    assert allowed("", "/agb")


# ---------------------------------------------------------------------------
# TDM reservation
# ---------------------------------------------------------------------------


def test_tdm_header():
    assert policy.tdm_header_reserved({"TDM-Reservation": "1"})
    assert policy.tdm_header_reserved({"tdm-reservation": " 1 "})
    assert not policy.tdm_header_reserved({"TDM-Reservation": "0"})
    assert not policy.tdm_header_reserved({"Content-Type": "text/html"})


def test_tdm_meta_any_attribute_order():
    assert policy.tdm_meta_reserved('<head><meta name="tdm-reservation" content="1"></head>')
    assert policy.tdm_meta_reserved("<meta content='1' NAME='TDM-Reservation' />")
    assert not policy.tdm_meta_reserved('<meta name="tdm-reservation" content="0">')
    assert not policy.tdm_meta_reserved('<meta name="robots" content="1">')


def test_tdmrep_first_matching_rule_decides():
    rules = '[{"location": "/agb", "tdm-reservation": 0}, {"location": "/*", "tdm-reservation": 1}]'
    assert not policy.tdmrep_reserved(rules, "https://x.de/agb")
    assert policy.tdmrep_reserved(rules, "https://x.de/produkte/1")


def test_tdmrep_patterns_and_bad_files():
    assert policy.tdmrep_reserved('[{"location": "/legal/*", "tdm-reservation": 1}]', "https://x.de/legal/agb")
    assert not policy.tdmrep_reserved('[{"location": "/legal/*", "tdm-reservation": 1}]', "https://x.de/agb")
    assert not policy.tdmrep_reserved('[{"location": "/agb$", "tdm-reservation": 1}]', "https://x.de/agb.html")
    assert not policy.tdmrep_reserved(None, "https://x.de/agb")
    assert policy.tdmrep_reserved("{not json", "https://x.de/agb")  # unparsable: stay out


def test_tdm_text_statements():
    assert policy.tdm_text_reason(
        "Wir behalten uns die Nutzung unserer Inhalte für Text und Data Mining im Sinne des § 44b UrhG ausdrücklich vor."
    )
    assert policy.tdm_text_reason("Nutzungsvorbehalt gemäß § 44b Abs. 3 UrhG: Text- und Data-Mining ist untersagt.")
    assert policy.tdm_text_reason("We reserve all rights for text and data mining (Art. 4 DSM Directive).")


def test_tdm_text_ignores_unrelated_text():
    assert policy.tdm_text_reason("Die Haftung ist ausgeschlossen, soweit gesetzlich zulässig.") is None
    assert policy.tdm_text_reason("") is None


# ---------------------------------------------------------------------------
# Finding the AGB link
# ---------------------------------------------------------------------------

HOME = """
<html><body>
<a href="/produkt/magb-lampe">Lampe</a>
<footer>
  <a href="/datenschutz">Datenschutz</a>
  <a href="/nutzungsbedingungen">Nutzungsbedingungen</a>
  <a href="/agb-haendler">AGB für Händler</a>
  <a href="/service/agb#top">AGB</a>
  <a href="/agb.pdf">AGB (PDF)</a>
  <a href="https://other-site.de/agb">AGB Partner</a>
  <a href="https://hilfe.shop.de/geschaeftsbedingungen">Allgemeine Geschäftsbedingungen</a>
</footer></body></html>
"""


def test_find_agb_links_ranks_and_filters():
    links = find.find_agb_links(HOME, "https://www.shop.de/")
    assert links[0] == "https://www.shop.de/service/agb"  # fragment dropped, exact "AGB" text
    assert "https://hilfe.shop.de/geschaeftsbedingungen" in links  # same site, subdomain
    assert links.index("https://www.shop.de/nutzungsbedingungen") > 1  # weaker text
    joined = " ".join(links)
    assert "haendler" not in joined and ".pdf" not in joined and "other-site" not in joined
    assert "magb-lampe" not in joined and "datenschutz" not in joined


def test_agb_candidates_add_fallbacks_and_limit():
    assert find.agb_candidates("<html><body>Nichts</body></html>", "https://shop.de/") == [
        "https://shop.de/agb",
        "https://shop.de/agb.html",
    ]
    assert len(find.agb_candidates(HOME, "https://www.shop.de/")) == find.MAX_CANDIDATES


# ---------------------------------------------------------------------------
# Is it a German AGB?
# ---------------------------------------------------------------------------

AGB_BLOCK = (
    "# Allgemeine Geschäftsbedingungen\n\n"
    "## § 1 Geltungsbereich\n\n"
    "Diese Allgemeinen Geschäftsbedingungen gelten für alle Verträge, die über den Online-Shop "
    "geschlossen werden. Abweichende Bedingungen des Kunden werden nicht anerkannt.\n\n"
    "## § 2 Vertragsschluss\n\n"
    "Die Darstellung der Produkte im Online-Shop stellt kein rechtlich bindendes Angebot dar. "
    "Der Vertrag kommt erst mit unserer Auftragsbestätigung zustande. Wir nehmen das Angebot an, indem wir:\n"
    "- eine Auftragsbestätigung per E-Mail senden oder\n"
    "- die Ware ausliefern.\n\n"
    "Die Bestellung kann vor dem Absenden jederzeit korrigiert werden.\n\n"
    "## § 3 Zahlung und Lieferung\n\n"
    "Die Zahlung erfolgt per Vorkasse, PayPal oder auf Rechnung. Die Lieferung erfolgt innerhalb "
    "von drei bis fünf Werktagen an die angegebene Lieferadresse.\n\n"
    "## § 4 Widerrufsrecht\n\n"
    "Verbrauchern steht ein Widerrufsrecht nach Maßgabe der Widerrufsbelehrung zu.\n\n"
    "## § 5 Gewährleistung und Haftung\n\n"
    "Es gilt das gesetzliche Mängelhaftungsrecht. Wir haften unbeschränkt für Vorsatz und grobe "
    "Fahrlässigkeit sowie nach dem Produkthaftungsgesetz.\n\n"
)
AGB_TEXT = AGB_BLOCK * 3


def test_agb_reason_accepts_german_agb():
    assert extract.agb_reason(AGB_TEXT) is None


def test_agb_reason_rejects_short_english_and_privacy():
    assert extract.agb_reason("AGB")[0] == "not an AGB"
    english = (
        "These terms and conditions apply to all orders placed with us. You may cancel the "
        "contract within the period. We will be liable for any damage that is caused by us. "
    ) * 30
    assert extract.agb_reason(english)[0] == "not German"
    privacy = (
        "Datenschutzerklärung. Wir verarbeiten personenbezogene Daten nach der DSGVO. Der "
        "Datenschutz und Ihre personenbezogenen Daten sind uns wichtig. Zur Zahlung und "
        "Lieferung geben wir personenbezogene Daten weiter. Geltungsbereich, Haftung, Widerruf. "
    ) * 20
    kind, why = extract.agb_reason(privacy)
    assert kind == "not an AGB" and "privacy" in why


def test_personal_data_reason():
    assert extract.personal_data_reason(AGB_TEXT + " Kontakt: info@shop.de, Tel. 030 1234567") is None
    directory = " ".join(f"Filiale {i}: filiale{i}@shop.de, Tel. 030 55500{i:02d}" for i in range(12))
    assert extract.personal_data_reason(directory).startswith("personal data")


# ---------------------------------------------------------------------------
# Clause splitting
# ---------------------------------------------------------------------------


def test_heading_detection():
    assert extract.heading_text("## 1) Geltungsbereich") == "1) Geltungsbereich"
    assert extract.heading_text("**Allgemeine Geschäftsbedingungen**") == "Allgemeine Geschäftsbedingungen"
    assert extract.heading_text("§ 3 Haftung") == "§ 3 Haftung"
    assert extract.heading_text("IV. Gewährleistung") == "IV. Gewährleistung"
    # A numbered sentence is a clause, not a heading.
    assert extract.heading_text("3.1 Der Vertrag kommt mit der Auftragsbestätigung zustande.") is None
    assert extract.heading_text("Die Lieferung erfolgt innerhalb von drei Tagen") is None


def test_split_clauses_structure():
    clauses = extract.split_clauses(AGB_BLOCK)
    titles = [c["title"] for c in clauses]
    # The document title has no paragraph of its own, so it yields no clause.
    assert "Allgemeine Geschäftsbedingungen" not in titles
    assert titles[0] == "§ 1 Geltungsbereich"
    # The bullet list is part of the sentence that introduces it.
    vs = [c["text"] for c in clauses if c["title"] == "§ 2 Vertragsschluss"]
    assert len(vs) == 2
    assert "indem wir:\n- eine" in vs[0] and vs[0].endswith("die Ware ausliefern.")
    assert not any(c["text"].startswith("**") for c in clauses)


def test_split_clauses_skips_toc_and_keeps_numbered_paragraphs():
    text = (
        "# AGB\n\n## Inhaltsverzeichnis\n\n1. Geltungsbereich\n2. Vertragsschluss\n\n"
        "## 1) Geltungsbereich\n\n**1.1** Diese AGB gelten für alle Verträge mit Verbrauchern.\n\n"
        "**1.2** Für Gutscheine gelten diese AGB entsprechend.\n\nok\n"
    )
    clauses = extract.split_clauses(text)
    assert [c["title"] for c in clauses] == ["1) Geltungsbereich", "1) Geltungsbereich"]
    assert clauses[0]["text"].startswith("1.1 Diese AGB")  # bold markers removed
    # "ok" is shorter than MIN_CLAUSE_CHARS and dropped.


# ---------------------------------------------------------------------------
# Templates and duplicates
# ---------------------------------------------------------------------------

TEMPLATE = [
    "Die Darstellung der Produkte im Online-Shop stellt kein rechtlich bindendes Angebot dar.",
    "Der Vertrag kommt mit der Annahme durch den Verkäufer zustande, spätestens mit der Lieferung.",
    "Alle Preise verstehen sich inklusive der gesetzlichen Mehrwertsteuer und zuzüglich Versandkosten.",
    "Es gilt das gesetzliche Mängelhaftungsrecht für alle Waren aus unserem Sortiment.",
]


def test_cross_document_copies_ignores_copies_within_one_document():
    texts = [*TEMPLATE, "§ 7 " + TEMPLATE[0], "Unsere Gutscheine sind drei Jahre gültig und nicht übertragbar."]
    docs = ["a", "a", "a", "a", "b", "b"]
    mask, shared = dedup.cross_document_copies(texts, docs)
    # TEMPLATE[0] in a and its renumbered copy in b match each other; nothing else crosses.
    assert mask.tolist() == [True, False, False, False, True, False]
    assert shared == {("a", "b"): 1, ("b", "a"): 1}


def test_template_clusters():
    counts = {"a": 4, "b": 4, "c": 4, "d": 10}
    shared = {("a", "b"): 3, ("b", "a"): 3, ("c", "d"): 1, ("d", "c"): 1}
    cl = dedup.template_clusters(counts, shared)
    assert cl["a"] == cl["b"] == 0  # 3 of 4 clauses shared: one template
    assert len({cl["c"], cl["d"], cl["a"]}) == 3  # 1 of 4 shared is not enough


def test_document_template_table():
    clauses = pd.DataFrame(
        {
            "doc_id": ["a", "a", "a", "b"],
            "copy_in_collected": [True, False, False, False],
            "copy_in_agbde": [False, True, False, False],
        }
    )
    t = dedup.document_template_table(clauses)
    assert round(t.loc["a", "share_template"], 3) == round(2 / 3, 3)
    assert bool(t.loc["a", "mostly_template"]) and not bool(t.loc["b", "mostly_template"])


def test_load_sources_round_robin(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text(
        "company,domain,sector,how_found\nA1,a1.de,x,k\nA2,a2.de,x,k\nB1,b1.de,y,k\nA3,A3.de,x,k\nA2 again,a2.de,x,k\n",
        encoding="utf-8",
    )
    src = load_sources(p)
    assert src["domain"].tolist() == ["a1.de", "b1.de", "a2.de", "a3.de"]


def test_split_clauses_joins_hard_wrapped_lines():
    # Some pages break lines inside a sentence; a wrapped "14 Tagen ..." must not become a heading.
    text = (
        "## 4. Widerruf\n\nDer Kunde kann den Vertrag innerhalb von\n"
        "14 Tagen nach Erhalt der Ware widerrufen. Die Frist beginnt\n"
        "mit dem Erhalt der Ware.\n\nDie Rücksendung ist kostenlos für den Kunden.\n"
    )
    clauses = extract.split_clauses(text)
    assert len(clauses) == 2
    assert clauses[0]["title"] == "4. Widerruf"
    assert clauses[0]["text"] == (
        "Der Kunde kann den Vertrag innerhalb von 14 Tagen nach Erhalt der Ware widerrufen. "
        "Die Frist beginnt mit dem Erhalt der Ware."
    )


def test_agb_link_to_homepage_is_ignored():
    html = '<a href="/">AGB</a><a href="/agb-seite">AGB</a>'
    assert find.find_agb_links(html, "https://shop.de/") == ["https://shop.de/agb-seite"]


def test_decode_html():
    from clause_xray.collect.fetch import decode_html

    utf8 = "<p>Gewährleistung</p>".encode()
    assert decode_html(utf8) == "<p>Gewährleistung</p>"  # no charset anywhere: valid UTF-8
    assert decode_html("<p>Gewähr</p>".encode("cp1252")) == "<p>Gewähr</p>"  # fallback
    assert decode_html(utf8, "text/html; charset=utf-8") == "<p>Gewährleistung</p>"
    latin = '<meta charset="iso-8859-1"><p>Mängel</p>'.encode("latin-1")
    assert "Mängel" in decode_html(latin)


def test_numbered_heading_without_space():
    assert extract.heading_text("20.Salvatorische Klausel") == "20.Salvatorische Klausel"
    assert extract.heading_text("3.1Grundsätzlich bieten wir Vorkasse an.") is None


def test_page_furniture_and_markdown_escapes_are_removed():
    text = (
        "## 1. Geltungsbereich\n\nZum Hauptinhalt springen\n\n"
        "We noticed your browser is set to English. Choose your preferred region to get the best experience.\n\n"
        "3\\. Diese <u>AGB</u> gelten für alle Bestellungen über den Shop.\n\n"
        "Zum Drucken klicken Sie hier, wenn Sie den Vertragstext speichern wollen, der hier "
        "ausführlich steht und länger als einhundertfünfzig Zeichen ist, sodass er bleibt, weil "
        "er Inhalt ist.\n"
    )
    texts = [c["text"] for c in extract.split_clauses(text)]
    assert texts[0] == "3. Diese AGB gelten für alle Bestellungen über den Shop."
    assert len(texts) == 2  # skip link and English banner dropped, long clause kept


# ---------------------------------------------------------------------------
# Splitter fixes after the data review (invented texts, no collected content)
# ---------------------------------------------------------------------------


def test_section_headings_hidden_in_spans_are_promoted():
    # Accordion headings in <span>s are dropped by trafilatura; promoted, they become <h3>.
    html = (
        "<div><button><span>§ 2 Kundenkonto</span></button>"
        "<p>(1) Der Kunde legt ein Konto an.</p></div>"
        "<p>§ 3 Die Haftung richtet sich nach dem Gesetz.</p>"  # a sentence: left alone
    )
    import lxml.html

    doc = lxml.html.fromstring(extract.promote_section_headings(html))
    assert [h.text_content() for h in doc.iter("h3")] == ["§ 2 Kundenkonto"]
    assert extract.promote_section_headings("<p>kein Abschnitt</p>") == "<p>kein Abschnitt</p>"


def test_missing_space_after_number_is_inserted():
    text = (
        "## 1. Allgemeines\n\n**1.1**Diese Bedingungen gelten für alle Bestellungen im Shop.\n\n"
        "1.2Verträge schließen wir nur in deutscher Sprache mit dem Kunden.\n\n"
        "Die Lieferung erfolgt am 1.1.2027 oder später an die angegebene Adresse.\n"
    )
    texts = [c["text"] for c in extract.split_clauses(text)]
    assert texts[0].startswith("1.1 Diese Bedingungen")
    assert texts[1].startswith("1.2 Verträge")
    assert "1.1.2027" in texts[2]  # a date is not a section number


def test_leading_page_furniture_is_removed():
    text = (
        "## Vertragsschluss\n\nnach oben\nDer Vertrag kommt mit der Bestätigung per E-Mail zustande.\n\n"
        "```\n\n## Preise\n\nnach oben Alle Preise enthalten die gesetzliche Mehrwertsteuer.\n"
    )
    clauses = extract.split_clauses(text)
    assert [c["text"] for c in clauses] == [
        "Der Vertrag kommt mit der Bestätigung per E-Mail zustande.",
        "Alle Preise enthalten die gesetzliche Mehrwertsteuer.",
    ]
    assert [c["title"] for c in clauses] == ["Vertragsschluss", "Preise"]


FORM = (
    "Muster-Widerrufsformular\n\n"
    "(Wenn Sie den Vertrag widerrufen wollen, dann füllen Sie bitte dieses Formular aus und senden Sie es zurück.)\n\n"
    "An:\nBeispiel GmbH,\nMusterweg 1,\n12345 Musterstadt\n\n"
    "Hiermit widerrufe(n) ich/wir (*) den von mir/uns (*)\n"
    "abgeschlossenen Vertrag über den Kauf der folgenden Waren (*)\n\n"
    "- Bestellt am (*)/erhalten am (*)\n- Name des/der Verbraucher(s)\n- Datum\n\n"
    "(*) Unzutreffendes streichen.\n\n"
)


def test_model_withdrawal_form_is_one_clause():
    text = (
        "## 5. Widerrufsrecht\n\nSie können den Vertrag binnen vierzehn Tagen widerrufen.\n\n"
        + FORM
        + "## 6. Haftung\n\nWir haften nach den gesetzlichen Vorschriften.\n"
    )
    clauses = extract.split_clauses(text)
    texts = [c["text"] for c in clauses]
    assert len(clauses) == 3
    form = texts[1]
    assert form.startswith("Muster-Widerrufsformular (Wenn Sie")
    assert "Bestellt am" in form and form.endswith("Unzutreffendes streichen.")
    assert clauses[1]["title"] == "5. Widerrufsrecht"
    assert clauses[2] == {"title": "6. Haftung", "text": "Wir haften nach den gesetzlichen Vorschriften."}


def test_model_withdrawal_form_without_end_line_stops_at_prose():
    form = FORM.replace("(*) Unzutreffendes streichen.\n\n", "")
    prose = (
        "Die Kosten der Rücksendung trägt der Kunde, sofern die gelieferte Ware der bestellten "
        "entspricht und der Preis der zurückzusendenden Sache einen Betrag von vierzig Euro nicht "
        "übersteigt oder der Kunde bei einem höheren Preis der Sache zum Zeitpunkt des Widerrufs "
        "noch nicht die Gegenleistung oder eine vertraglich vereinbarte Teilzahlung erbracht hat, "
        "andernfalls ist die Rücksendung für ihn kostenfrei und wird von uns vollständig übernommen."
    )
    clauses = extract.split_clauses("## Widerruf\n\n" + form + prose + "\n")
    assert len(clauses) == 2 and clauses[1]["text"] == prose


def test_title_numbers_follow_the_text():
    # Every heading is its own one-item list, so markdown numbers them all "1.".
    text = (
        "1. **Geltung**\n\n1.1 Diese Bedingungen gelten für alle Verträge mit Kunden.\n\n"
        "1. **Konto**\n\n2.1 Der Kunde kann ein Kundenkonto kostenlos anlegen.\n\n"
        "1. **Verfügbarkeit**\n\nWir bemühen uns um eine hohe Verfügbarkeit des Dienstes.\n\n"
        "1. **Haftung**\n\n4.1 Wir haften unbeschränkt bei Vorsatz und grober Fahrlässigkeit.\n"
    )
    titles = [c["title"] for c in extract.split_clauses(text)]
    assert titles == ["1. Geltung", "2. Konto", "3. Verfügbarkeit", "4. Haftung"]
    # A sub-section heading "3.2 Laufzeit" is not a "3." heading and is left exactly as written.
    sub = "## 3.2 Laufzeit\n\nDer Vertrag läuft einen Monat und verlängert sich danach.\n"
    assert extract.split_clauses(sub)[0]["title"] == "3.2 Laufzeit"
    assert extract.heading_text("## ### 6. Widerruf") == "6. Widerruf"


def test_numbering_restart_blanks_a_stale_title():
    # A heading between (2) and the next (1) was lost: the old title must not carry over.
    text = (
        "## § 1 Geltung\n\n(1) Diese Bedingungen gelten für alle Verträge mit Kunden.\n\n"
        "(2) Abweichende Bedingungen des Kunden gelten nicht, auch wenn wir nicht widersprechen.\n\n"
        "(1) Die Darstellung der Waren im Shop ist kein bindendes Angebot an den Kunden.\n"
    )
    titles = [c["title"] for c in extract.split_clauses(text)]
    assert titles == ["§ 1 Geltung", "§ 1 Geltung", ""]


# Statutory model text (Anlage 1 zu Art. 246a § 1 Abs. 2 EGBGB, "Folgen des Widerrufs").
FOLGEN = (
    "Wenn Sie diesen Vertrag widerrufen, haben wir Ihnen alle Zahlungen, die wir von Ihnen "
    "erhalten haben, einschließlich der Lieferkosten (mit Ausnahme der zusätzlichen Kosten, die "
    "sich daraus ergeben, dass Sie eine andere Art der Lieferung als die von uns angebotene, "
    "günstigste Standardlieferung gewählt haben), unverzüglich und spätestens binnen vierzehn "
    "Tagen ab dem Tag zurückzuzahlen, an dem die Mitteilung über Ihren Widerruf dieses Vertrags "
    "bei uns eingegangen ist."
)
RUECKSENDUNG = (
    "Sie haben die Waren unverzüglich und in jedem Fall spätestens binnen vierzehn Tagen ab dem "
    "Tag, an dem Sie uns über den Widerruf dieses Vertrags unterrichten, an uns zurückzusenden "
    "oder zu übergeben."
)


def test_folgen_des_widerrufs_is_not_a_withdrawal_form():
    # "Wenn Sie diesen Vertrag widerrufen, haben wir ..." used to start a form block; the
    # next statutory paragraph and the headings that mention "Widerruf" were swallowed into
    # it, so later clauses got wrong rows and titles.
    text = (
        "## 7. Widerrufsrecht\n\n**Folgen des Widerrufs**\n\n" + FOLGEN + "\n\n" + RUECKSENDUNG
        + "\n\n## 8. Ausschluss des Widerrufsrechts\n\n"
        "Das Widerrufsrecht besteht nicht bei Waren, die nach Kundenspezifikation angefertigt werden.\n\n"
        "## 9. Gewährleistung\n\nEs gilt das gesetzliche Mängelhaftungsrecht.\n"
    )
    clauses = extract.split_clauses(text)
    assert [c["title"] for c in clauses] == [
        "Folgen des Widerrufs",
        "Folgen des Widerrufs",
        "8. Ausschluss des Widerrufsrechts",
        "9. Gewährleistung",
    ]
    assert clauses[0]["text"] == FOLGEN and clauses[1]["text"] == RUECKSENDUNG


def test_withdrawal_form_never_swallows_a_heading():
    # A form without the "Unzutreffendes streichen" end line, followed by a heading that
    # mentions "Widerruf": the heading ends the form and titles the next clause.
    form = FORM.replace("(*) Unzutreffendes streichen.\n\n", "")
    text = (
        "## Widerruf\n\n# " + form
        + "## 10. Widerrufsfolgen bei Dienstleistungen\n\n"
        "Bereits erbrachte Dienstleistungen sind anteilig zu bezahlen.\n"
    )
    clauses = extract.split_clauses(text)
    assert len(clauses) == 2
    assert clauses[0]["text"].startswith("Muster-Widerrufsformular (Wenn Sie")  # no "#"
    assert "Widerrufsfolgen" not in clauses[0]["text"]
    assert clauses[1]["title"] == "10. Widerrufsfolgen bei Dienstleistungen"


def test_withdrawal_form_in_bold_lines_stays_one_clause():
    # Every line of the form in bold: bold alone does not make a line a heading here.
    bold = "\n".join(f"**{line}**" if line.strip() else line for line in FORM.splitlines())
    text = "## Widerruf\n\n" + bold + "\n## 6. Haftung\n\nWir haften nach den gesetzlichen Vorschriften.\n"
    clauses = extract.split_clauses(text)
    assert len(clauses) == 2
    assert clauses[0]["text"].startswith("Muster-Widerrufsformular (Wenn Sie")
    assert clauses[0]["text"].endswith("Unzutreffendes streichen.")
    assert clauses[1]["title"] == "6. Haftung"


def test_is_noise_keeps_short_german_clauses():
    for t in [
        "Verträge in unserem Onlineshop werden ausschließlich in deutscher Sprache geschlossen.",
        "A. Widerrufsbelehrung (Dienstleistungen)",
        "Sie können den Vertragstext vor dem Absenden der Bestellung ausdrucken.",
        "Indem Sie unsere Seite besuchen, stimmen Sie der Nutzung von Cookies zu.",
        "Das Dokument können Sie drucken oder als PDF herunterladen.",
    ]:
        assert not extract.is_noise(t), t
    for t in [
        "Drucken",
        "Zum Inhalt springen",
        "Direkt zum Hauptinhalt",
        "Cookie-Einstellungen",
        "nach oben",
        "Please note that this page is available in German only and will not be translated.",
    ]:
        assert extract.is_noise(t), t


def test_is_noise_drops_no_agbde_clause():
    # AGB-DE is real AGB text: the noise filter must not drop a single clause of it.
    from clause_xray import data

    if not data.DEFAULT_CSV.exists():
        pytest.skip("AGB-DE not downloaded (run: uv run clause-xray download)")
    texts = data.load()["text"].astype(str)
    dropped = texts[texts.map(extract.is_noise)]
    assert len(dropped) == 0, dropped.str[:80].tolist()


def test_date_is_not_a_sub_section_number():
    text = (
        "## 3. Preise\n\n15.03.2024 Die Preise wurden zuletzt an diesem Tag angepasst.\n\n"
        "3.1 Alle Preise enthalten die gesetzliche Mehrwertsteuer.\n"
    )
    assert extract.split_clauses(text)[0]["title"] == "3. Preise"
