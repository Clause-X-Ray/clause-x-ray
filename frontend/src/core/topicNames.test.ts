// English topic and group names (core/topics.ts): they cover exactly the model's topics and
// groups, an empty name falls back to German, and withTopicNames() only swaps names.
import { afterEach, describe, expect, it } from "vitest";

import type { ClassifyResult } from "../api";
import { ALL_TOPICS, GROUP_NAMES_EN, GROUPS, TOPIC_LABELS, TOPIC_TEXT_EN, topicName, withTopicNames } from "./topics";

const saved = { topic: TOPIC_TEXT_EN.withdrawal, group: GROUP_NAMES_EN.withdrawal };

afterEach(() => {
  TOPIC_TEXT_EN.withdrawal = saved.topic;
  GROUP_NAMES_EN.withdrawal = saved.group;
});

function result(): ClassifyResult {
  return {
    clauses: [],
    groups: GROUPS.map((g) => ({ ...g, count: 0, unsure_count: 0, first_clause_id: null })),
    missing_topics: [{ topic: "withdrawal", label: "Widerrufsrecht", group: "withdrawal", unsure_match_clause_id: null }],
    expected_topics: [],
    topic_labels: { ...TOPIC_LABELS },
    unsure_threshold: 0.5,
    stats: { clauses: 0, unsure: 0, characters: 0, seconds: 0 },
    model: { name: "m", device: "cpu" },
    language_warning: null,
    scope_warning: null,
  };
}

describe("English topic names", () => {
  it("cover exactly the 22 topics and the groups", () => {
    expect(Object.keys(TOPIC_TEXT_EN).sort()).toEqual([...ALL_TOPICS].sort());
    expect(Object.keys(GROUP_NAMES_EN).sort()).toEqual(GROUPS.map((g) => g.id).sort());
  });

  it("are one line each, where written", () => {
    for (const [topic, { name, description }] of Object.entries(TOPIC_TEXT_EN)) {
      expect(name, topic).not.toContain("\n");
      expect(description, topic).not.toContain("\n");
    }
  });

  it("fall back to German while empty", () => {
    TOPIC_TEXT_EN.withdrawal = { name: "", description: "" };
    expect(topicName("withdrawal", "en")).toBe("Widerrufsrecht");
    expect(topicName("withdrawal", "de")).toBe("Widerrufsrecht");
  });

  it("replace only the names, and only in English", () => {
    TOPIC_TEXT_EN.withdrawal = { name: "Right of withdrawal", description: "x" };
    GROUP_NAMES_EN.withdrawal = "Withdrawal";
    const de = result();
    expect(withTopicNames(de, "de")).toBe(de);

    const en = withTopicNames(de, "en");
    expect(en.topic_labels.withdrawal).toBe("Right of withdrawal");
    expect(en.missing_topics[0].label).toBe("Right of withdrawal");
    expect(en.groups.find((g) => g.id === "withdrawal")?.name).toBe("Withdrawal");
    // Untranslated ones keep German; ids and counts are untouched; the input is not changed.
    expect(en.topic_labels.payment).toBe(TOPIC_LABELS.payment);
    expect(en.groups.map((g) => g.id)).toEqual(de.groups.map((g) => g.id));
    expect(de.topic_labels.withdrawal).toBe("Widerrufsrecht");
  });
});
