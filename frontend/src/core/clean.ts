// Port of the text steps of src/clause_xray/clean.py that inference uses: clean_text
// (repair encoding damage, control characters, fill-in lines, whitespace), mask_entities
// (contact details -> [EMAIL], [URL], ...) and is_label_string.
//
// Where this fits: split_clauses (extract.ts) cleans every clause with cleanText, and
// modelInput (analyse.ts) masks title and text before the model sees them, exactly as the
// training data was prepared. Any difference here means the browser model sees other text
// than the server model, so the parity tests (parity.test.ts) compare every function with
// the Python output. Comments on *why* each rule exists live in the Python module; here they
// only note where the port has to work around a JavaScript difference (see py.ts).
import { B, D, NS, S, W, pyStrip, re } from "./py";

// ---------------------------------------------------------------------------
// 1. Unicode and invisible characters
// ---------------------------------------------------------------------------

const SPACE_LIKE = /[\u00a0\u2007\u202f\u2009\u200a\u3000]/gu;
const INVISIBLE = /[\u00ad\u200b\u200c\u200d\u2060\ufeff]/gu;
const CONTROL = /\p{Cc}/gu;

export function normalizeUnicode(text: string): string {
  return text.normalize("NFC");
}

export function removeControlChars(text: string): string {
  text = text.replace(SPACE_LIKE, " ").replace(INVISIBLE, "");
  // \n and \t carry structure; every other control character separates words.
  return text.replace(CONTROL, (c) => (c === "\n" || c === "\t" ? c : " "));
}

// ---------------------------------------------------------------------------
// 2. Encoding damage
// ---------------------------------------------------------------------------

const SECTION_NUMBER_QMARK = re(`(?<=${D})\\?(?=[A-Za-zÄÖÜäöüß])`, "g");
const LOST_UMLAUT = re("([aouAOU])\\?(?=[a-zäöüß])", "g");
const UMLAUT: Record<string, string> = { a: "ä", o: "ö", u: "ü", A: "Ä", O: "Ö", U: "Ü" };

// Bounded labels, as in Python, so long space-free tokens stay linear.
const DOMAIN = `${B}(?:[\\p{L}\\p{N}_-]{1,63}\\.){0,10}[\\p{L}\\p{N}_-]{2,63}\\.(?:com|de|net|org|eu|info)${B}`;
const URL = re(`(?:https?://|www\\.)${NS}+|${DOMAIN}/${NS}*`, "gi");

export function repairLostChars(text: string): string {
  const fix = (chunk: string) =>
    chunk.replace(SECTION_NUMBER_QMARK, " ").replace(LOST_UMLAUT, (_m, v: string) => UMLAUT[v]);
  // Only the parts between URLs are repaired: "?country=DE" must stay.
  let out = "";
  let pos = 0;
  for (const m of text.matchAll(URL)) {
    out += fix(text.slice(pos, m.index)) + m[0];
    pos = m.index! + m[0].length;
  }
  return out + fix(text.slice(pos));
}

// ---------------------------------------------------------------------------
// 3. Layout noise
// ---------------------------------------------------------------------------

const FILL_LINE = /[_…]{3,}|\.{4,}/gu;

export function collapseFillLines(text: string, replacement = "___"): string {
  return text.replace(FILL_LINE, replacement);
}

export function normalizeWhitespace(text: string, keepNewlines = true): string {
  text = text.replace(/[ \t\r\f\v]+/gu, " ");
  text = text.replace(/ ?\n ?/gu, "\n");
  text = text.replace(/\n{2,}/gu, "\n");
  if (!keepNewlines) text = text.replaceAll("\n", " ");
  return pyStrip(text);
}

/** clean_text: Unicode first, control chars, repairs, fill lines, then whitespace. */
export function cleanText(text: string): string {
  text = normalizeUnicode(text);
  text = removeControlChars(text);
  text = repairLostChars(text);
  text = collapseFillLines(text);
  return normalizeWhitespace(text);
}

// ---------------------------------------------------------------------------
// 4. Masking
// ---------------------------------------------------------------------------

export const KEEP_URL_DOMAINS = [
  "europa.eu",
  "paypal.",
  "klarna.",
  "amazon.",
  "trustedshops.",
  "verbraucher-schlichter.de",
];

const URL_ANY = re(`(?:https?://|www\\.)${NS}+[\\p{L}\\p{N}_/]|${DOMAIN}(?:/${NS}*[\\p{L}\\p{N}_/])?`, "gi");

function maskUrl(url: string): string {
  const low = url.toLowerCase();
  return KEEP_URL_DOMAINS.some((d) => low.includes(d)) ? url : "[URL]";
}

// Same order as Python: e-mail before URL, ID before phone.
const MASKS: [string, RegExp][] = [
  ["[NAME]", re(`<<${S}*name${S}*>>`, "gi")],
  ["[ORT]", re(`<<${S}*stadt${S}*>>`, "gi")],
  ["[STRASSE]", re(`<<${S}*strasse${S}*>>`, "gi")],
  ["[EMAIL]", re(`${B}[\\p{L}\\p{N}_.+-]{1,64}@(?:[\\p{L}\\p{N}_-]{1,63}\\.){1,10}[\\p{L}\\p{N}_-]{2,63}${B}`, "g")],
  ["[URL]", URL_ANY],
  ["[ID]", re(`${B}[A-Z]{2}${D}{2}(?: ?[${D}A-Z]{2,4}){3,8}${B}`, "g")],
  ["[TELEFON]", re(`(?<![\\p{L}\\p{N}_.,])(?:\\+${D}{1,3}|0)[${D} /()-]{7,25}${D}(?!${W}|,${D})`, "g")],
  ["[PLZ]", re(`${B}${D}{5,6}(?=${S}+\\[ORT\\])`, "g")],
];

export function maskEntities(text: string): string {
  for (const [token, pattern] of MASKS) {
    text = token === "[URL]" ? text.replace(pattern, (m) => maskUrl(m)) : text.replace(pattern, token);
  }
  return text;
}

// ---------------------------------------------------------------------------
// 5. Label strings
// ---------------------------------------------------------------------------

const LABEL_LIKE = /^[a-z]+[A-Za-z]*:[a-z]+[A-Za-z]*(?=\n?$)/u;

/** True for a topic:subtopic label such as "payment:methods" (a label leak in a title). */
export function isLabelString(text: string): boolean {
  return LABEL_LIKE.test(pyStrip(text));
}
