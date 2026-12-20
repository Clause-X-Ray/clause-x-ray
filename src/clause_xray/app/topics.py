"""Topic groups, "Read first" groups and the completeness list shown by the app.

Where this fits: :mod:`analyse` uses these tables to turn per-clause predictions into the
overview; the API returns them with every result, so the frontend never repeats them.
Defined once, here, in the backend, because they are a modelling decision (which topics
exist, which ones count as expected in a shop AGB) and must change together with the model:
step 2 of ``docs/app-plan.md`` adds new topics, and then only this file and the model change.

The tables follow ``docs/app-plan.md`` (step 1) exactly.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TopicGroup:
    """A group of model topics shown as one entry in the overview."""

    id: str  # stable key for the frontend (filters, anchors)
    name: str  # shown to the user
    topics: tuple[str, ...]
    # Groups that matter most to a customer get a "Read first" entry with a jump link.
    read_first: bool = False


# Order = order in the overview: the "Read first" groups first, "Other" last.
GROUPS: tuple[TopicGroup, ...] = (
    TopicGroup("withdrawal", "Withdrawal", ("withdrawal",), read_first=True),
    TopicGroup(
        "payment",
        "Payment and prices",
        ("payment", "prices", "retentionOfTitle"),
        read_first=True,
    ),
    TopicGroup("delivery", "Delivery", ("delivery",), read_first=True),
    TopicGroup("warranty", "Warranty", ("warranty",), read_first=True),
    TopicGroup("liability", "Liability", ("liability",), read_first=True),
    TopicGroup("personalData", "Personal data", ("personalData",)),
    TopicGroup(
        "contract",
        "Contract formation",
        ("conclusionOfContract", "applicability", "textStorage", "contractLanguage"),
    ),
    TopicGroup(
        "law",
        "Law and disputes",
        ("applicableLaw", "placeOfJurisdiction", "arbitration"),
    ),
    TopicGroup(
        "other",
        "Other",
        (
            "age",
            "changes",
            "codeOfConduct",
            "description",
            "disposal",
            "intellectualProperty",
            "severability",
        ),
    ),
)

# Readable names for the 22 AGB-DE topic codes. Kept close to the codes on purpose: the
# dataset defines the topics, and a freer wording would promise more than the label means.
TOPIC_LABELS: dict[str, str] = {
    "age": "Age",
    "applicability": "Scope of the terms",
    "applicableLaw": "Applicable law",
    "arbitration": "Dispute resolution",
    "changes": "Changes to the terms",
    "codeOfConduct": "Code of conduct",
    "conclusionOfContract": "Conclusion of contract",
    "contractLanguage": "Contract language",
    "delivery": "Delivery",
    "description": "Description",
    "disposal": "Disposal",
    "intellectualProperty": "Intellectual property",
    "liability": "Liability",
    "payment": "Payment",
    "personalData": "Personal data",
    "placeOfJurisdiction": "Place of jurisdiction",
    "prices": "Prices",
    "retentionOfTitle": "Retention of title",
    "severability": "Severability",
    "textStorage": "Storage of the contract text",
    "warranty": "Warranty",
    "withdrawal": "Withdrawal",
}

# Completeness check: the 9 topics that at least 73% of the AGB-DE contracts contain
# (notebook 01). Only these are common enough that their absence is worth pointing out;
# the others are optional by nature (not every shop has a disposal clause).
EXPECTED_TOPICS: tuple[str, ...] = (
    "payment",
    "conclusionOfContract",
    "delivery",
    "warranty",
    "applicability",
    "retentionOfTitle",
    "withdrawal",
    "prices",
    "arbitration",
)

# Below this top-1 probability a clause is marked "unsure" and shows its runner-up topic,
# and it does not count as "found" for the completeness check. 50% is the plan's choice: a
# clause the model gives less than even odds is a guess the user should see as one.
UNSURE_THRESHOLD = 0.5

ALL_TOPICS: tuple[str, ...] = tuple(t for g in GROUPS for t in g.topics)
TOPIC_TO_GROUP: dict[str, str] = {t: g.id for g in GROUPS for t in g.topics}


def check_tables(model_labels: list[str] | tuple[str, ...]) -> None:
    """Raise ``ValueError`` unless the groups cover exactly the model's topics, once each.

    Called at app start: a model with a new or renamed topic must fail loudly there, not
    show clauses without a group in the UI.
    """
    if len(ALL_TOPICS) != len(set(ALL_TOPICS)):
        raise ValueError("a topic is listed in more than one group")
    missing = sorted(set(model_labels) - set(ALL_TOPICS))
    extra = sorted(set(ALL_TOPICS) - set(model_labels))
    if missing or extra:
        raise ValueError(
            "topic groups do not match the model: "
            f"model topics without a group: {missing or 'none'}; "
            f"grouped topics the model does not know: {extra or 'none'}"
        )
    if set(TOPIC_LABELS) != set(ALL_TOPICS):
        raise ValueError("TOPIC_LABELS must name every grouped topic")
    if not set(EXPECTED_TOPICS) <= set(ALL_TOPICS):
        raise ValueError("EXPECTED_TOPICS contains a topic the model does not know")
