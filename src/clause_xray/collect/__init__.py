"""Collector for publicly available German AGB (``clause-xray collect``).

Where this fits: AGB-DE has only 93 contracts, too few for the rare topics. This package
gathers more consumer AGB from company websites, to be labelled later (by an LLM) and used as
extra *training* data. AGB-DE's test contracts stay the only gold standard, so every collected
clause that near-copies an AGB-DE test clause is flagged and must never be trained on.

Modules, in pipeline order:
- :mod:`policy`   - may we fetch this URL? robots.txt and text-and-data-mining opt-outs (pure).
- :mod:`http`     - polite HTTP client: rate limit per host, retries, policy check per hop.
- :mod:`find`     - find the AGB link on a homepage (pure).
- :mod:`extract`  - HTML to text, "is this a German AGB?", split into clauses (pure).
- :mod:`dedup`    - template clusters across documents, overlap with AGB-DE test clauses.
- :mod:`pipeline` - runs the above over ``sources.csv`` and writes ``data/collected/``.
- :mod:`filter`   - which collected clauses are usable for training (test leaks, fragments, copies).

Collected texts are third-party content: they stay in ``data/collected/`` (gitignored).
"""
