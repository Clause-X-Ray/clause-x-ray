"""Is an uploaded text probably German? A small, dependency-free check for the app.

Where this fits: :func:`analyse.analyse` calls :func:`language_warning` on the whole
document and adds the result as ``language_warning`` to the response. The model was
fine-tuned on German AGB only (AGB-DE): on a French or Italian text it still returns a
topic for every clause, with numbers that look as confident as on German text but mean
little. The app does not reject such a text (the user may want to see the result anyway,
and a false alarm must not block anyone); it only says so above the result.

English is a special case: the clause splitter drops English paragraphs as page furniture
(``collect.extract.is_noise``, cookie banners and "Skip to content" on crawled pages), so
a purely English AGB has no clauses left. :mod:`analyse` then uses :func:`is_probably_german`
to explain the empty result ("only German AGB are supported") instead of the generic
"no clauses found".

Why stop words and not a language-detection library: a library adds a dependency (and
often model files) for one yes/no question about a long legal text. The collector already
decides "is this page German?" by the share of German and English stop words
(``collect.extract.language_scores``); the app reuses exactly that measure, so the crawler
and the app agree on what counts as German.
"""

from __future__ import annotations

from clause_xray.collect.extract import language_scores

# Below this many words the shares say too little (one heading, a sentence): no warning.
MIN_WORDS = 40
# Minimum share of German stop words for "probably German". Calibration on AGB-DE: whole
# contracts score 0.28-0.36 (median 0.33); of the 1,871 single clauses with 40+ words only
# 5 fall below 0.12. A French AGB scores about 0.04, an English one 0.00. 0.12 is also the
# collector's bar for "running German text" (``collect.extract.agb_reason``).
MIN_GERMAN_SHARE = 0.12

LANGUAGE_WARNING = (
    "Der Text scheint nicht auf Deutsch zu sein. Das Modell wurde nur mit deutschsprachigen "
    "AGB trainiert, die Zuordnungen unten sind daher wahrscheinlich unzuverlässig."
)


def is_probably_german(text: str) -> bool:
    """True unless ``text`` has enough words and looks like another language.

    "Looks like another language": fewer German stop words than :data:`MIN_GERMAN_SHARE`, or
    more English than German ones. Texts under :data:`MIN_WORDS` words count as German:
    with a handful of words a single English product name could tip the shares.
    """
    if len(text.split()) < MIN_WORDS:
        return True
    de, en = language_scores(text)
    return de >= MIN_GERMAN_SHARE and de >= en


def language_warning(text: str) -> str | None:
    """A German warning for the user if ``text`` is probably not German, else ``None``."""
    return None if is_probably_german(text) else LANGUAGE_WARNING
