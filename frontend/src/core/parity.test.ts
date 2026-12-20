// The TypeScript ports give the same answers as the Python implementation.
//
// __fixtures__/parity.json is written by scripts/write_parity_fixture.py from the Python
// functions (inputs: the strings of the Python tests, seeded random strings, a few
// hand-written cases; see src/clause_xray/app/parity.py). tests/test_parity.py keeps it up
// to date with the Python side; this file checks the TypeScript side against it.
import { describe, expect, it } from "vitest";

import fixture from "./__fixtures__/parity.json";
import {
  ALLOWED_SUFFIXES,
  InputError,
  LANGUAGE_WARNING,
  MAX_TEXT_CHARS,
  MAX_UPLOAD_BYTES,
  MIN_GERMAN_SHARE,
  MIN_WORDS,
  SCOPE_MIN_CLAUSES,
  SCOPE_UNSURE_SHARE,
  analyseText,
  checkFile,
  checkText,
  decodeTxt,
  isProbablyGerman,
  modelInput,
  pdfPagesToText,
  scopeWarning,
  type BrowserClassifier,
} from "./analyse";
import { cleanText, isLabelString, maskEntities } from "./clean";
import { MIN_CLAUSE_CHARS, headingText, isNoise, languageScores, splitClauses } from "./extract";
import { EXPECTED_TOPICS, GROUPS, TOPIC_LABELS, UNSURE_THRESHOLD } from "./topics";

type Outcome = { value?: unknown; error?: string };

function outcome(fn: () => unknown): Outcome {
  try {
    return { value: fn() ?? null };
  } catch (e) {
    if (e instanceof InputError) return { error: e.message };
    throw e;
  }
}

const texts: string[] = fixture.texts;
const lines: string[] = fixture.lines;

// JSON with sorted keys: the fixture is written with sort_keys, the ports build objects in
// their own key order.
function canonical(v: unknown): string {
  return JSON.stringify(v, (_k, x) =>
    x && typeof x === "object" && !Array.isArray(x)
      ? Object.fromEntries(Object.entries(x).sort(([a], [b]) => (a < b ? -1 : 1)))
      : x,
  );
}

// Every case of a section in one assertion would hide all but the first difference; a list
// of mismatches shows each failing input with its two answers.
function mismatches<T>(inputs: T[], expected: unknown[], actual: (input: T) => unknown) {
  return inputs.flatMap((input, i) => {
    const got = actual(input);
    return canonical(got) === canonical(expected[i]) ? [] : [{ input, expected: expected[i], got }];
  });
}

describe("constants and topic tables", () => {
  it("match the Python modules", () => {
    const c = fixture.constants;
    expect(MAX_TEXT_CHARS).toBe(c.MAX_TEXT_CHARS);
    expect(MAX_UPLOAD_BYTES).toBe(c.MAX_UPLOAD_BYTES);
    expect(ALLOWED_SUFFIXES).toEqual(c.ALLOWED_SUFFIXES);
    expect(SCOPE_UNSURE_SHARE).toBe(c.SCOPE_UNSURE_SHARE);
    expect(SCOPE_MIN_CLAUSES).toBe(c.SCOPE_MIN_CLAUSES);
    expect(UNSURE_THRESHOLD).toBe(c.UNSURE_THRESHOLD);
    expect(MIN_WORDS).toBe(c.MIN_WORDS);
    expect(MIN_GERMAN_SHARE).toBe(c.MIN_GERMAN_SHARE);
    expect(LANGUAGE_WARNING).toBe(c.LANGUAGE_WARNING);
    expect(MIN_CLAUSE_CHARS).toBe(c.MIN_CLAUSE_CHARS);
    expect(GROUPS).toEqual(c.GROUPS);
    expect(TOPIC_LABELS).toEqual(c.TOPIC_LABELS);
    expect(EXPECTED_TOPICS).toEqual(c.EXPECTED_TOPICS);
  });
});

describe("text functions", () => {
  // null in the fixture: the output equals the input.
  const orSame = (expected: (string | null)[]) => expected.map((e, i) => e ?? texts[i]);

  it("cleanText", () => {
    expect(mismatches(texts, orSame(fixture.clean_text), cleanText)).toEqual([]);
  });
  it("maskEntities", () => {
    expect(mismatches(texts, orSame(fixture.mask_entities), maskEntities)).toEqual([]);
  });
  it("languageScores", () => {
    expect(mismatches(texts, fixture.language_scores, languageScores)).toEqual([]);
  });
  it("isProbablyGerman", () => {
    expect(mismatches(texts, fixture.is_probably_german, isProbablyGerman)).toEqual([]);
  });
  it("splitClauses", () => {
    expect(mismatches(texts, fixture.split_clauses, splitClauses)).toEqual([]);
  });
  it("headingText", () => {
    expect(mismatches(lines, fixture.heading_text, headingText)).toEqual([]);
  });
  it("isNoise", () => {
    expect(mismatches(lines, fixture.is_noise, isNoise)).toEqual([]);
  });
  it("isLabelString", () => {
    const cases = fixture.is_label_string as [string, boolean][];
    expect(mismatches(cases.map(([t]) => t), cases.map(([, v]) => v), isLabelString)).toEqual([]);
  });
  it("modelInput", () => {
    const cases = fixture.model_input as [string, string, string][];
    for (const [title, text, expected] of cases) expect(modelInput(title, text)).toBe(expected);
  });
});

describe("files and limits", () => {
  it("decodeTxt", () => {
    for (const c of fixture.decode_txt as { name: string; bytes_b64: string; value?: string; error?: string }[]) {
      const data = Uint8Array.from(atob(c.bytes_b64), (ch) => ch.charCodeAt(0));
      const expected = c.error !== undefined ? { error: c.error } : { value: c.value };
      expect(outcome(() => decodeTxt(data)), c.name).toEqual(expected);
    }
  });
  it("pdfPagesToText", () => {
    const cases = fixture.pdf_pages_to_text as [string[], string][];
    expect(mismatches(cases.map(([p]) => p), cases.map(([, t]) => t), pdfPagesToText)).toEqual([]);
  });
  it("checkText", () => {
    for (const c of fixture.check_text as { length: number; char: string; value?: null; error?: string }[]) {
      const text = c.char.repeat(c.length);
      const expected = c.error !== undefined ? { error: c.error } : { value: null };
      expect(outcome(() => void checkText(text)), `${c.length} x ${JSON.stringify(c.char)}`).toEqual(expected);
    }
  });
  it("checkFile (suffix and empty file)", () => {
    for (const c of fixture.file_suffix as { name: string; error?: string }[]) {
      // The Python case passes empty bytes: an allowed suffix then fails as "empty".
      expect(outcome(() => checkFile(c.name, 0)), c.name).toEqual({ error: c.error });
    }
  });
  it("scopeWarning", () => {
    for (const [u, n, f, expected] of fixture.scope_warning as [number, number, boolean, unknown][]) {
      expect(scopeWarning(u, n, f)).toEqual(expected);
    }
  });
});

/** The fake classifier of parity.py (fake_probs), so the overview can be compared. */
function fakeProbs(n: number, nLabels: number): number[][] {
  const cycle = [0.91, 0.45, 0.62, 0.3, 0.5, 0.77];
  return Array.from({ length: n }, (_, i) => {
    const p = cycle[i % cycle.length];
    const q = 0.6 * (1 - p);
    const rest = (1 - p - q) / (nLabels - 2);
    const row = new Array<number>(nLabels).fill(rest);
    row[(7 * i) % nLabels] = p;
    row[(7 * i + 3) % nLabels] = q;
    return row;
  });
}

describe("analyseText (result overview)", () => {
  const classifier: BrowserClassifier = {
    name: "parity-fake",
    device: "none",
    labels: fixture.analyse_labels,
    predictProba: async (inputs) => fakeProbs(inputs.length, fixture.analyse_labels.length),
  };

  it("builds the same result as analyse.analyse", async () => {
    expect(fixture.analyse.length).toBeGreaterThan(10);
    for (const c of fixture.analyse as { text: number; result?: Record<string, unknown>; error?: string }[]) {
      const text = texts[c.text];
      let got: Record<string, unknown> | { error: string };
      try {
        const r = (await analyseText(text, classifier)) as unknown as Record<string, unknown>;
        const { model: _m, topic_labels: _l, expected_topics: _e, unsure_threshold: _u, ...rest } = r;
        const { seconds: _s, ...stats } = rest.stats as Record<string, number>;
        got = { ...rest, stats };
      } catch (e) {
        if (!(e instanceof InputError)) throw e;
        got = { error: e.message };
      }
      expect(got, text.slice(0, 80)).toEqual(c.error !== undefined ? { error: c.error } : c.result);
    }
  });
});
