// From a document to the result the UI shows, in the browser: port of
// src/clause_xray/app/analyse.py and app/language.py.
//
// Where this fits: in the browser build (VITE_CLAUSE_XRAY_DEPLOYMENT=browser) there is no API.
// browser/classify.ts reads the file (decodeTxt here, PDF text via pdf.js and
// pdfPagesToText here), then calls analyseText with a function that runs the model in the
// Web Worker. The steps, limits, messages and the shape of the result are the backend's, so
// ResultView renders both the same way:
//
//     text -> clauses (splitClauses) -> model input (modelInput) -> probabilities
//     probabilities -> clauses with topic, runner-up, "unsure" -> groups, completeness list,
//     language warning, scope warning
//
// The messages are German and shown to the user as they are, like the API's.
import type { ClassifyResult, Clause, Group, MissingTopic } from "../api";
import { isLabelString, maskEntities } from "./clean";
import { languageScores, splitClauses } from "./extract";
import { B, D, S, WS_CLASS, pyLen, pyRound, pyRstrip, pySplit, pySplitlines, pyStrip, re } from "./py";
import { EXPECTED_TOPICS, GROUPS, TOPIC_LABELS, TOPIC_TO_GROUP, UNSURE_THRESHOLD } from "./topics";

// ---------------------------------------------------------------------------
// Limits (same numbers as the backend; the fixture checks them)
// ---------------------------------------------------------------------------

export const MAX_TEXT_CHARS = 200_000;
export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
export const ALLOWED_SUFFIXES = [".txt", ".pdf"];
export const SCOPE_UNSURE_SHARE = 0.2;
export const SCOPE_MIN_CLAUSES = 10;

/** The input cannot be classified; `message` is shown to the user as is (German, "Sie"). */
export class InputError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "InputError";
  }
}

/** 200000 -> "200.000" (German thousands separators, as Python's de_int). */
export function deInt(n: number): string {
  return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ".");
}

export function checkText(text: string): string {
  if (!text || !pyStrip(text)) {
    throw new InputError(
      "Das Dokument ist leer. Fügen Sie den AGB-Text ein oder laden Sie eine .txt- oder " +
        ".pdf-Datei hoch.",
    );
  }
  const n = pyLen(text);
  if (n > MAX_TEXT_CHARS) {
    throw new InputError(
      `Das Dokument hat ${deInt(n)} Zeichen; die Grenze liegt bei ` +
        `${deInt(MAX_TEXT_CHARS)}. Laden Sie bitte nur eine AGB auf einmal hoch.`,
    );
  }
  return text;
}

/** The message for a file over MAX_UPLOAD_BYTES (server.py, too_large). */
export function tooLargeMessage(): string {
  return `Die Datei ist größer als ${Math.floor(MAX_UPLOAD_BYTES / (1024 * 1024))} MB.`;
}

/**
 * The file's suffix if it is allowed, else an InputError (extract_text's first checks).
 * `size` 0 is an empty file.
 */
export function checkFile(name: string, size: number): ".txt" | ".pdf" {
  const suffix = name.includes(".") ? "." + name.slice(name.lastIndexOf(".") + 1).toLowerCase() : "";
  if (!ALLOWED_SUFFIXES.includes(suffix)) {
    throw new InputError("Nur .txt- und .pdf-Dateien werden unterstützt.");
  }
  if (size === 0) throw new InputError("Die Datei ist leer.");
  return suffix as ".txt" | ".pdf";
}

// ---------------------------------------------------------------------------
// .txt decoding
// ---------------------------------------------------------------------------

const MAX_BAD_CHAR_SHARE = 0.01;
const UTF16_NUL_SHARE = 0.2;
// Bytes Windows-1252 leaves undefined. Python's cp1252 codec decodes them to U+FFFD (with
// errors="replace"); the WHATWG decoder maps them to C1 control characters instead. They are
// turned into U+FFFD here, so the bad-character check counts them as Python does.
const CP1252_UNDEFINED = /[\x81\x8d\x8f\x90\x9d]/g;

function count(data: Uint8Array, value: number, start = 0, step = 1): number {
  let n = 0;
  for (let i = start; i < data.length; i += step) if (data[i] === value) n++;
  return n;
}

/** Text of a .txt upload: UTF-16 (BOM or NUL pattern), UTF-8, else Windows-1252. */
export function decodeTxt(data: Uint8Array): string {
  let text: string;
  if ((data[0] === 0xff && data[1] === 0xfe) || (data[0] === 0xfe && data[1] === 0xff)) {
    // The BOM gives the byte order; the decoder drops it, as Python's "utf-16" does.
    text = new TextDecoder(data[0] === 0xff ? "utf-16le" : "utf-16be").decode(data);
  } else if (count(data, 0) >= UTF16_NUL_SHARE * data.length) {
    const odd = count(data, 0, 1, 2);
    const even = count(data, 0, 0, 2);
    // ignoreBOM: Python's "utf-16-le"/"utf-16-be" keep a BOM-like first character.
    text = new TextDecoder(odd >= even ? "utf-16le" : "utf-16be", { ignoreBOM: true }).decode(data);
  } else {
    try {
      text = new TextDecoder("utf-8", { fatal: true }).decode(data);
    } catch {
      text = new TextDecoder("windows-1252").decode(data).replace(CP1252_UNDEFINED, "\ufffd");
    }
  }
  let bad = 0;
  for (const c of text) if (c === "\x00" || c === "\ufffd") bad++;
  if (bad > Math.max(5, MAX_BAD_CHAR_SHARE * pyLen(text))) {
    throw new InputError(
      "Die Textdatei konnte nicht gelesen werden: Sie enthält keinen reinen Text in einer " +
        "bekannten Kodierung (UTF-8, UTF-16 oder Windows-1252). Speichern Sie die Datei als " +
        "UTF-8-Text oder fügen Sie den Text ein.",
    );
  }
  return text;
}

// ---------------------------------------------------------------------------
// PDF pages -> text (page furniture, page breaks, hyphenation)
// ---------------------------------------------------------------------------

const DASH_WS = `[-–—${WS_CLASS}]`;
const PAGE_LABEL = re(
  `^${DASH_WS}*(?:seite|page|s\\.)${S}*${D}+(?:${S}*(?:von|of|/)${S}*${D}+)?${DASH_WS}*(?=\\n?$)`,
  "i",
);
const BARE_PAGE_NUMBER = re(`^${DASH_WS}*${D}{1,3}(?:${S}*/${S}*${D}{1,3})?${DASH_WS}*(?=\\n?$)`);
const EDGE_LINES = 3;
const REPEAT_PAGE_SHARE = 0.5;
const REPEAT_MIN_PAGES = 3;
const REPEAT_MAX_CHARS = 150;
const HYPHEN_BREAK = re(
  `(?<=[a-zäöüß])[-\\u00ad]\\n(?=[a-zäöüß])(?!(?:und|oder|bzw|sowie|als|bis)${B})`,
  "g",
);
const DIGITS = re(`${D}+`, "g");

function furnitureKey(line: string): string {
  return pySplit(line).join(" ").replace(DIGITS, "#").toLowerCase();
}

/** Join the text of PDF pages into one text that looks like the training text. */
export function pdfPagesToText(pages: string[]): string {
  const pageLines = pages.map((page) => pySplitlines(page).map((ln) => pyRstrip(ln)));

  const edges = (lines: string[]): number[] => {
    const idx = lines.flatMap((ln, i) => (pyStrip(ln) ? [i] : []));
    const picked = new Set([...idx.slice(0, EDGE_LINES), ...idx.slice(Math.max(0, idx.length - EDGE_LINES))]);
    return [...picked].sort((a, b) => a - b);
  };

  let repeated = new Set<string>();
  if (pages.length >= REPEAT_MIN_PAGES) {
    const counts = new Map<string, number>();
    for (const lines of pageLines) {
      const keys = new Set(
        edges(lines)
          .filter((i) => pyLen(pyStrip(lines[i])) <= REPEAT_MAX_CHARS)
          .map((i) => furnitureKey(lines[i])),
      );
      for (const k of keys) counts.set(k, (counts.get(k) ?? 0) + 1);
    }
    const need = Math.max(REPEAT_MIN_PAGES, REPEAT_PAGE_SHARE * pages.length);
    repeated = new Set([...counts].filter(([, n]) => n >= need).map(([k]) => k));
  }

  const keptPages: string[] = [];
  for (const lines of pageLines) {
    const edge = new Set(edges(lines));
    const kept: string[] = [];
    lines.forEach((ln, i) => {
      const atEdge = edge.has(i);
      if ((atEdge && (repeated.has(furnitureKey(ln)) || BARE_PAGE_NUMBER.test(ln))) || PAGE_LABEL.test(pyStrip(ln))) {
        return;
      }
      kept.push(ln);
    });
    keptPages.push(pyStrip(kept.join("\n"), "\n"));
  }
  const text = keptPages.filter((p) => pyStrip(p)).join("\n");
  return text.replace(HYPHEN_BREAK, "");
}

// ---------------------------------------------------------------------------
// Language (app/language.py)
// ---------------------------------------------------------------------------

export const MIN_WORDS = 40;
export const MIN_GERMAN_SHARE = 0.12;
export const LANGUAGE_WARNING =
  "Der Text scheint nicht auf Deutsch zu sein. Das Modell wurde nur mit deutschsprachigen " +
  "AGB trainiert, die Zuordnungen unten sind daher wahrscheinlich unzuverlässig.";

export function isProbablyGerman(text: string): boolean {
  if (pySplit(text).length < MIN_WORDS) return true;
  const [de, en] = languageScores(text);
  return de >= MIN_GERMAN_SHARE && de >= en;
}

export function languageWarning(text: string): string | null {
  return isProbablyGerman(text) ? null : LANGUAGE_WARNING;
}

// ---------------------------------------------------------------------------
// Model input, scope warning, the result
// ---------------------------------------------------------------------------

/** Model input for one clause, built exactly as training built it (blank label titles, masks). */
export function modelInput(title: string, text: string): string {
  if (isLabelString(title)) title = "";
  return pyStrip(maskEntities(title) + "\n" + maskEntities(text));
}

export function scopeWarning(
  nUnsure: number,
  nClauses: number,
  languageFlagged = false,
): { unsure_share: number } | null {
  if (languageFlagged || nClauses < SCOPE_MIN_CLAUSES) return null;
  const share = nUnsure / nClauses;
  if (share < SCOPE_UNSURE_SHARE) return null;
  return { unsure_share: pyRound(share, 4) };
}

/** What analyseText needs from the model: labels and one probability row per input. */
export interface BrowserClassifier {
  name: string;
  device: string;
  labels: string[];
  predictProba(texts: string[]): Promise<number[][]>;
}

/** Indices of the two largest values (first occurrence wins a tie). */
function top2(row: number[]): [number, number] {
  let a = 0;
  for (let j = 1; j < row.length; j++) if (row[j] > row[a]) a = j;
  let b = a === 0 ? 1 : 0;
  for (let j = 0; j < row.length; j++) if (j !== a && row[j] > row[b]) b = j;
  return [a, b];
}

/**
 * Split `text` into clauses, classify them and build the overview: the same JSON shape as
 * the API's /api/classify (analyse.analyse), so ResultView needs no browser branch.
 */
export async function analyseText(
  text: string,
  classifier: BrowserClassifier,
  now: () => number = () => performance.now(),
): Promise<ClassifyResult> {
  const t0 = now();
  checkText(text);
  const parts = splitClauses(text);
  if (parts.length === 0) {
    if (!isProbablyGerman(text)) {
      throw new InputError(
        "Keine Klauseln gefunden: Der Text scheint nicht auf Deutsch zu sein. Derzeit " +
          "werden nur deutschsprachige AGB von Online-Shops unterstützt.",
      );
    }
    throw new InputError(
      "Keine Klauseln gefunden. Der Text sollte die Allgemeinen Geschäftsbedingungen (AGB) " +
        "eines Online-Shops sein, mit Überschriften und Absätzen.",
    );
  }
  const probs = await classifier.predictProba(parts.map((p) => modelInput(p.title, p.text)));
  const labels = classifier.labels;
  if (probs.length !== parts.length || probs.some((r) => r.length !== labels.length)) {
    throw new Error(`classifier returned ${probs.length} rows for ${parts.length} clauses`);
  }

  const clauses: Clause[] = parts.map((part, i) => {
    const [a, b] = top2(probs[i]);
    const topic = labels[a];
    const conf = probs[i][a];
    return {
      id: i,
      title: part.title,
      text: part.text,
      topic,
      group: TOPIC_TO_GROUP[topic],
      confidence: pyRound(conf, 4),
      topic_2: labels[b],
      confidence_2: pyRound(probs[i][b], 4),
      unsure: conf < UNSURE_THRESHOLD,
    };
  });

  const groups: Group[] = GROUPS.map((g) => {
    const members = clauses.filter((c) => c.group === g.id);
    return {
      id: g.id,
      name: g.name,
      topics: [...g.topics],
      read_first: g.read_first,
      count: members.length,
      unsure_count: members.filter((c) => c.unsure).length,
      first_clause_id: members.length ? members[0].id : null,
    };
  });

  const found = new Set(clauses.filter((c) => !c.unsure).map((c) => c.topic));
  const firstUnsure = new Map<string, number>();
  for (const c of clauses) if (c.unsure && !firstUnsure.has(c.topic)) firstUnsure.set(c.topic, c.id);
  const missing: MissingTopic[] = EXPECTED_TOPICS.filter((t) => !found.has(t)).map((t) => ({
    topic: t,
    label: TOPIC_LABELS[t],
    group: TOPIC_TO_GROUP[t],
    unsure_match_clause_id: firstUnsure.get(t) ?? null,
  }));

  const nUnsure = clauses.filter((c) => c.unsure).length;
  const warning = languageWarning(text);
  const scope = scopeWarning(nUnsure, clauses.length, warning !== null);
  const seconds = (now() - t0) / 1000;
  return {
    clauses,
    groups,
    missing_topics: missing,
    expected_topics: [...EXPECTED_TOPICS],
    topic_labels: { ...TOPIC_LABELS },
    unsure_threshold: UNSURE_THRESHOLD,
    stats: { clauses: clauses.length, unsure: nUnsure, characters: pyLen(text), seconds: pyRound(seconds, 3) },
    model: { name: classifier.name, device: classifier.device },
    language_warning: warning,
    scope_warning: scope,
  };
}
