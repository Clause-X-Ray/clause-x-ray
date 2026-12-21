// Topic groups, German topic names and the completeness list: port of
// src/clause_xray/app/topics.py for the browser version.
//
// In the server modes these tables come with every API result, so the frontend never
// repeats them. The browser version has no API: analyse.ts builds the same result itself and
// needs the tables here. They must stay identical to the Python ones (a modelling decision
// that changes together with the model); parity.test.ts compares them with the fixture
// written from topics.py, and checkTables() refuses a model whose labels do not match.
//
// English names (TOPIC_TEXT_EN, GROUP_NAMES_EN, end of this file) live here too, not in
// i18n/*.json: they belong to the same table and must cover exactly the same topics, which
// a test checks. They are display texts only, used in every mode (the API sends German names);
// the German tables above stay the reference.

import type { ClassifyResult } from "../api";

export interface TopicGroup {
  id: string;
  name: string;
  topics: string[];
  read_first: boolean;
}

export const GROUPS: TopicGroup[] = [
  { id: "withdrawal", name: "Widerruf", topics: ["withdrawal"], read_first: true },
  { id: "payment", name: "Zahlung und Preise", topics: ["payment", "prices", "retentionOfTitle"], read_first: true },
  { id: "delivery", name: "Lieferung", topics: ["delivery"], read_first: true },
  { id: "warranty", name: "Gewährleistung", topics: ["warranty"], read_first: true },
  { id: "liability", name: "Haftung", topics: ["liability"], read_first: true },
  { id: "personalData", name: "Personenbezogene Daten", topics: ["personalData"], read_first: false },
  {
    id: "contract",
    name: "Vertragsschluss und Geltung",
    topics: ["conclusionOfContract", "applicability", "textStorage", "contractLanguage"],
    read_first: false,
  },
  {
    id: "law",
    name: "Recht und Streitbeilegung",
    topics: ["applicableLaw", "placeOfJurisdiction", "arbitration"],
    read_first: false,
  },
  {
    id: "other",
    name: "Sonstiges",
    topics: ["age", "changes", "codeOfConduct", "description", "disposal", "intellectualProperty", "severability"],
    read_first: false,
  },
];

export const TOPIC_LABELS: Record<string, string> = {
  age: "Mindestalter",
  applicability: "Geltungsbereich",
  applicableLaw: "Anwendbares Recht",
  arbitration: "Streitbeilegung",
  changes: "Änderungen der AGB",
  codeOfConduct: "Verhaltenskodizes",
  conclusionOfContract: "Vertragsschluss",
  contractLanguage: "Vertragssprache",
  delivery: "Lieferung",
  description: "Beschreibung",
  disposal: "Entsorgung",
  intellectualProperty: "Geistiges Eigentum",
  liability: "Haftung",
  payment: "Zahlung",
  personalData: "Personenbezogene Daten",
  placeOfJurisdiction: "Gerichtsstand",
  prices: "Preise",
  retentionOfTitle: "Eigentumsvorbehalt",
  severability: "Salvatorische Klausel",
  textStorage: "Speicherung des Vertragstextes",
  warranty: "Gewährleistung",
  withdrawal: "Widerrufsrecht",
};

export const EXPECTED_TOPICS: string[] = [
  "payment",
  "conclusionOfContract",
  "delivery",
  "warranty",
  "applicability",
  "retentionOfTitle",
  "withdrawal",
  "prices",
  "arbitration",
];

/** Below this top-1 probability a clause is "unsure" (topics.UNSURE_THRESHOLD). */
export const UNSURE_THRESHOLD = 0.5;

export const ALL_TOPICS: string[] = GROUPS.flatMap((g) => g.topics);
export const TOPIC_TO_GROUP: Record<string, string> = Object.fromEntries(
  GROUPS.flatMap((g) => g.topics.map((t) => [t, g.id])),
);

/**
 * Throw unless the groups cover exactly the model's labels (topics.check_tables). Called
 * when the model is loaded: a model with a new topic must fail there, with a message, not
 * show clauses without a group.
 */
export function checkTables(modelLabels: string[]): void {
  const grouped = new Set(ALL_TOPICS);
  const model = new Set(modelLabels);
  const missing = [...model].filter((t) => !grouped.has(t)).sort();
  const extra = [...grouped].filter((t) => !model.has(t)).sort();
  if (missing.length || extra.length) {
    throw new Error(
      "topic groups do not match the model: " +
        `model topics without a group: ${missing.join(", ") || "none"}; ` +
        `grouped topics the model does not know: ${extra.join(", ") || "none"}`,
    );
  }
}

// ---- English display names ------------------------------------------------------------
//
// Used when the interface is English (i18n/index.ts). The model and the API keep working
// with the topic ids and the German names above; withTopicNames() swaps in the English
// names for display only.
//
// An empty string means "not translated yet": the German name is shown instead, the same
// fallback rule as for the interface texts (CONTRIBUTING.md, "Translating"). The
// descriptions are one line each, for the planned "Daten und Quellen" page
// (docs/app-plan.md, step 10) and for tooltips; nothing shows them yet.

export interface TopicText {
  /** Short display name, like the German one in TOPIC_LABELS (e.g. "Place of jurisdiction"). */
  name: string;
  /** One sentence: what clauses with this topic are about. */
  description: string;
}

const UNTRANSLATED: TopicText = { name: "", description: "" };

export const TOPIC_TEXT_EN: Record<string, TopicText> = {
  age: UNTRANSLATED,
  applicability: UNTRANSLATED,
  applicableLaw: UNTRANSLATED,
  arbitration: UNTRANSLATED,
  changes: UNTRANSLATED,
  codeOfConduct: UNTRANSLATED,
  conclusionOfContract: UNTRANSLATED,
  contractLanguage: UNTRANSLATED,
  delivery: UNTRANSLATED,
  description: UNTRANSLATED,
  disposal: UNTRANSLATED,
  intellectualProperty: UNTRANSLATED,
  liability: UNTRANSLATED,
  payment: UNTRANSLATED,
  personalData: UNTRANSLATED,
  placeOfJurisdiction: UNTRANSLATED,
  prices: UNTRANSLATED,
  retentionOfTitle: UNTRANSLATED,
  severability: UNTRANSLATED,
  textStorage: UNTRANSLATED,
  warranty: UNTRANSLATED,
  withdrawal: UNTRANSLATED,
};

/** English names of the topic groups (GROUPS), by group id; empty = German name. */
export const GROUP_NAMES_EN: Record<string, string> = {
  withdrawal: "",
  payment: "",
  delivery: "",
  warranty: "",
  liability: "",
  personalData: "",
  contract: "",
  law: "",
  other: "",
};

/** Display name of a topic in `lang`; `german` is the fallback (from the API or TOPIC_LABELS). */
export function topicName(topic: string, lang: string, german: string = TOPIC_LABELS[topic] ?? topic): string {
  return (lang === "en" && TOPIC_TEXT_EN[topic]?.name) || german;
}

/** Display name of a topic group in `lang`; `german` is the fallback. */
export function groupName(groupId: string, lang: string, german: string): string {
  return (lang === "en" && GROUP_NAMES_EN[groupId]) || german;
}

/**
 * The result with its topic and group names in `lang`, for display. Only the names change
 * (groups[].name, topic_labels, missing_topics[].label); ids, counts and clauses stay as the
 * model gave them. German returns the result unchanged.
 */
export function withTopicNames(result: ClassifyResult, lang: string): ClassifyResult {
  if (lang !== "en") return result;
  return {
    ...result,
    groups: result.groups.map((g) => ({ ...g, name: groupName(g.id, lang, g.name) })),
    topic_labels: Object.fromEntries(
      Object.entries(result.topic_labels).map(([t, german]) => [t, topicName(t, lang, german)]),
    ),
    missing_topics: result.missing_topics.map((m) => ({ ...m, label: topicName(m.topic, lang, m.label) })),
  };
}
