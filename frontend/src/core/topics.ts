// Topic groups, German topic names and the completeness list: port of
// src/clause_xray/app/topics.py for the browser version.
//
// In the server modes these tables come with every API result, so the frontend never
// repeats them. The browser version has no API: analyse.ts builds the same result itself and
// needs the tables here. They must stay identical to the Python ones (a modelling decision
// that changes together with the model); parity.test.ts compares them with the fixture
// written from topics.py, and checkTables() refuses a model whose labels do not match.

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
