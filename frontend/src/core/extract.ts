// Port of the clause splitter and the stop-word language measure from
// src/clause_xray/collect/extract.py: splitClauses, headingText, isNoise, languageScores.
//
// Where this fits: analyse.ts splits the uploaded text with splitClauses, exactly as the
// backend does with split_clauses, so the browser shows the same clauses with the same
// titles. The rules and the reasons for them are documented in the Python module; this file
// follows it line by line (same names, same order) so the two can be compared side by side.
// Regexes are built with the Python-compatible pieces from py.ts.
import { cleanText } from "./clean";
import {
  B,
  D,
  DOT,
  END,
  NS,
  NW,
  S,
  W,
  WS_CLASS,
  pyInt,
  pyIsUpperChar,
  pyLen,
  pyLstrip,
  pySlice,
  pySplit,
  pySplitlines,
  pyStrip,
  re,
} from "./py";

export const MIN_CLAUSE_CHARS = 20;

// ---------------------------------------------------------------------------
// Language: share of German and English stop words
// ---------------------------------------------------------------------------

const DE_STOP = new Set([
  "der", "die", "das", "und", "oder", "nicht", "ist", "zu", "von", "mit", "den", "des", "für",
  "auf", "im", "ein", "eine", "einer", "wird", "werden", "sie", "wir", "sich", "bei", "nach",
  "als", "auch", "dem", "durch", "vom", "zur", "zum", "über", "unter", "kann", "können",
  "sind", "haben",
]);
const EN_STOP = new Set([
  "the", "and", "or", "not", "is", "to", "of", "with", "for", "on", "be", "you", "we", "by",
  "at", "as", "from", "this", "that", "are", "have", "may", "can", "any", "such",
]);
const WORD = /[A-Za-zÄÖÜäöüß]+/gu;

/** [German share, English share] of stop words among all words. */
export function languageScores(text: string): [number, number] {
  const words = (text.match(WORD) ?? []).map((w) => w.toLowerCase());
  if (words.length === 0) return [0, 0];
  let de = 0;
  let en = 0;
  for (const w of words) {
    if (DE_STOP.has(w)) de++;
    if (EN_STOP.has(w)) en++;
  }
  return [de / words.length, en / words.length];
}

// ---------------------------------------------------------------------------
// Clause splitting
// ---------------------------------------------------------------------------

const MD_HEADING = re(`^#{1,6}${S}+(${DOT}*)${END}`);
const BOLD_LINE = re(`^\\*\\*(${DOT}+?)\\*\\*:?${END}`);
const NUMBERED_HEADING = re(
  `^(?:§${S}*${D}+[a-z]?\\.?${S}+|${D}{1,2}(?:\\.${D}{1,2})*(?:[.)]${S}*|${S}+)|[IVX]{1,5}\\.${S}*)(${NS}${DOT}*)${END}`,
);
const TERMINAL = re(`[.!?:;]["'“”‘’)]*${END}`);
const TRAILING_PUNCT = re(`[.;:,]${END}`);
const LIST_ITEM = re(`^(?:[-*•]|[a-z]\\))${S}+`);
const EMPHASIS = re(`\\*\\*|__|(?<!${W})\\*(?!${S})|(?<!${S})\\*(?!${W})`, "g");

const MD_ESCAPE = re(`\\\\(?=[^\\p{L}\\p{N}_${WS_CLASS}]|_)`, "g");
const CF_EMAIL = re(`\\[email(?:&#160;|${S})protected\\]`, "gi");
const CODE_FENCE = re(`^\`{3,}${W}*${END}`);
const INLINE_TAG = re(`</?(?:u|b|i|em|strong|span|sup|sub|small)${B}[^>]*>`, "gi");
const UI_NOISE = re(
  `^${NW}*(?:(?:direkt )?zum (?:haupt)?inhalt|inhalt überspringen|zum (?:footer|seitenende)` +
    `|drucken|als pdf|pdf herunterladen|herunterladen|adobe reader|browser|cookie` +
    `|nach oben${NW}*${END})` +
    `|${B}springen${NW}*${END}`,
  "i",
);
const UI_NOISE_MAX_CHARS = 150;
const NOISE_LANGUAGE_MIN_WORDS = 8;

function stripMd(line: string): string {
  line = line.replace(MD_ESCAPE, "").replace(INLINE_TAG, "");
  line = line.replace(CF_EMAIL, "[EMAIL]");
  return pyStrip(line.replace(EMPHASIS, ""));
}

/** True for page furniture and English UI text that is not part of the AGB. */
export function isNoise(text: string): boolean {
  if (pyLen(text) <= UI_NOISE_MAX_CHARS && UI_NOISE.test(text)) return true;
  if ((text.match(WORD) ?? []).length < NOISE_LANGUAGE_MIN_WORDS) return false;
  const [de, en] = languageScores(text);
  return en > 0.1 && en > de;
}

/** The heading if `line` is a section heading, else null. */
export function headingText(line: string): string | null {
  line = pyStrip(line);
  let m = MD_HEADING.exec(line);
  if (m) {
    return pyStrip(pyLstrip(stripMd(m[1]), "# ")) || null;
  }
  m = BOLD_LINE.exec(line);
  if (m && pyLen(m[1]) <= 120) {
    return stripMd(m[1]) || null;
  }
  const plain = stripMd(line);
  m = NUMBERED_HEADING.exec(plain);
  if (m) {
    const rest = m[1];
    if (
      pyLen(rest) <= 120 &&
      pySplit(rest).length <= 15 &&
      !TRAILING_PUNCT.test(rest) &&
      pyIsUpperChar(pySlice(rest, 0, 1))
    ) {
      return plain;
    }
  }
  return null;
}

const NUMBER_NO_SPACE = re(
  `^(§${S}*${D}+[a-z]?\\.?|\\(${D}{1,2}\\)|${D}{1,2}(?:\\.${D}{1,2})*\\.?)(?=[A-ZÄÖÜ][a-zäöüß])`,
);
const LEADING_FURNITURE = re(
  `^(?:nach oben|zurück nach oben|zum seitenanfang|seitenanfang|top|↑|▲)(?:${S}+|${END})`,
  "i",
);
const FORM_START = re(
  `^(?:[${D}.]+${S}*)?(?:muster[-${WS_CLASS}]?widerrufsformular|widerrufsformular(?:[-${WS_CLASS}]?muster)?` +
    `|muster für das widerrufsformular)${B}${NW}*${END}` +
    `|^\\(?wenn (?:sie|du|der verbraucher) (?:den|diesen) vertrag widerrufen (?:wollen|möchten)` +
    `|^hiermit widerrufe`,
  "i",
);
const FORM_END = re(`unzutreffendes${S}+(?:bitte${S}+)?streichen`, "i");
const FORM_LINE = re(
  `widerruf|formular|^an${B}|bestellt am|erhalten am|name des|anschrift des|unterschrift` +
    `|folgenden (?:waren|dienstleistung)|verbraucher\\(s\\)|\\(${S}*[*♦]?${S}*\\)` +
    `|^datum|^${NW}*${END}|\\[(?:EMAIL|TELEFON|URL|PLZ|ORT|STRASSE|NAME)\\]|@|${D}{5}${S}|str\\.|straße`,
  "i",
);
const FORM_MAX_LINES = 25;
const FORM_LINE_MAX_WORDS = 40;
const FORM_SHORT_WORDS = 8;

const PARA_NUMBER = re(`^\\((${D}{1,2})\\)${S}|^(${D}{1,2})[.)]${S}`);
const HEADING_NUMBER = re(`^(${D}{1,2})[.)]${S}*(?!${D})${NS}`);
const SUB_NUMBER = re(`^(${D}{1,2})\\.${D}{1,2}${B}(?!\\.${D})`);

function cleanLine(raw: string): string {
  let line = pyStrip(raw);
  let plain = stripMd(line);
  if (CODE_FENCE.test(plain)) return "";
  if (LEADING_FURNITURE.test(plain)) {
    const rest = pyStrip(plain.replace(LEADING_FURNITURE, ""));
    if (!rest) return "";
    line = plain = rest;
  }
  if (NUMBER_NO_SPACE.test(plain)) {
    line = plain.replace(NUMBER_NO_SPACE, "$1 ");
  }
  return line;
}

function formLineText(line: string): string {
  return pyStrip(pyLstrip(stripMd(line.replaceAll("|", " ")), "\\-•*# ").replace(LIST_ITEM, ""));
}

interface Clause {
  title: string;
  text: string;
}
interface Section {
  title: string;
  clauses: Clause[];
}

function fixTitles(sections: Section[]): void {
  let ones = 0;
  for (const s of sections) {
    const m = HEADING_NUMBER.exec(s.title);
    if (m && m[1] === "1") ones++;
  }
  let prev: number | null = null;
  for (const sec of sections) {
    const m = HEADING_NUMBER.exec(sec.title);
    if (!m) continue;
    const old = pyInt(m[1]);
    let n = old;
    let sub: number | null = null;
    for (const c of sec.clauses) {
      const sm = SUB_NUMBER.exec(c.text);
      if (sm) {
        sub = pyInt(sm[1]);
        break;
      }
    }
    if (sub !== null && sub !== n) {
      n = sub;
    } else if (sub === null && n === 1 && ones >= 3 && prev !== null) {
      n = prev + 1;
    }
    if (n !== old) {
      sec.title = String(n) + pySlice(sec.title, pyLen(m[1]));
    }
    prev = n;
  }
}

/** Split AGB text into [{title, text}, ...] with AGB-DE granularity (see extract.py). */
export function splitClauses(text: string): Clause[] {
  const sections: Section[] = [{ title: "", clauses: [] }];
  let lastInSection: Clause | null = null;
  let lastParaNo = 0;
  let blankBefore = true;
  const lines = pySplitlines(text);
  let i = 0;
  while (i < lines.length) {
    const line = cleanLine(lines[i]);
    i++;
    if (!line) {
      blankBefore = true;
      continue;
    }
    const current = sections[sections.length - 1];
    if (FORM_START.test(formLineText(line))) {
      const parts = [formLineText(line)];
      let ended = FORM_END.test(line);
      while (!ended && i < lines.length && parts.length < FORM_MAX_LINES) {
        const nxt = cleanLine(lines[i]);
        if (!nxt) {
          i++;
          continue;
        }
        const body = formLineText(nxt);
        const nWords = pySplit(body).length;
        const isForm = nWords <= FORM_SHORT_WORDS || (FORM_LINE.test(body) && nWords <= FORM_LINE_MAX_WORDS);
        if (!isForm || MD_HEADING.test(nxt) || headingText(stripMd(nxt)) !== null) break;
        parts.push(body);
        i++;
        ended = FORM_END.test(body);
      }
      current.clauses.push({ title: current.title, text: parts.filter((p) => p).join(" ") });
      lastInSection = null;
      blankBefore = true;
      continue;
    }
    if (
      !blankBefore &&
      lastInSection !== null &&
      !TERMINAL.test(lastInSection.text) &&
      !MD_HEADING.test(line) &&
      !LIST_ITEM.test(line)
    ) {
      lastInSection.text += " " + stripMd(line);
      continue;
    }
    blankBefore = false;
    const h = headingText(line);
    if (h !== null) {
      sections.push({ title: h, clauses: [] });
      lastInSection = null;
      lastParaNo = 0;
      continue;
    }
    const isItem = LIST_ITEM.test(line);
    const body = stripMd(line);
    if (isItem && lastInSection !== null) {
      lastInSection.text += "\n" + body;
      continue;
    }
    const pm = PARA_NUMBER.exec(body);
    if (pm) {
      const no = pyInt(pm[1] ?? pm[2]);
      if (no === 1 && lastParaNo >= 2) sections.push({ title: "", clauses: [] });
      lastParaNo = no;
    }
    const sec = sections[sections.length - 1];
    const clause = { title: sec.title, text: body };
    sec.clauses.push(clause);
    lastInSection = clause;
  }
  fixTitles(sections);
  const out: Clause[] = [];
  for (const sec of sections) {
    const title = cleanText(sec.title);
    for (const c of sec.clauses) {
      const t = cleanText(c.text);
      if (pyLen(t) >= MIN_CLAUSE_CHARS && !isNoise(t)) out.push({ title, text: t });
    }
  }
  return out;
}
