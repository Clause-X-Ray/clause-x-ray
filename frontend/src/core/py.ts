// Python string and regex semantics in TypeScript, for the ports in this folder.
//
// The text pipeline (clause splitting, cleaning, masking) is written in Python and ported
// here for the browser version (docs/app-plan.md step 5b). Python's `re` and `str` differ
// from JavaScript in ways that change results on real text, so the ports never use the bare
// JavaScript shorthands. The traps this module avoids:
// - `\w`, `\d`, `\b`, `\s` are Unicode-aware in Python 3 and ASCII-only in JavaScript (even
//   with the `u` flag). "Gewährleistung" is one `\w+` word in Python and three in JS.
// - Python's `$` (without MULTILINE) also matches before a final "\n"; JS's does not.
// - Python's `.` excludes only "\n"; JS's also excludes "\r", U+2028 and U+2029.
// - `len()` counts code points, JS `.length` counts UTF-16 units (an emoji is 2).
// - `str.strip()`, `str.split()` and `str.splitlines()` use Python's own whitespace and
//   line-break sets, which are not JavaScript's `trim()` / `\s` sets.
// Every pattern is built from the constants below and compiled with the `u` flag.

// Characters for which Python's str.isspace() is True (the set `\s` matches in `re`).
const WS_SET = "\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
/** Python `\s` */
export const S = `[${WS_SET}]`;
/** Python `\S` */
export const NS = `[^${WS_SET}]`;
/** Python `\w`: letters, numbers and "_" (str.isalnum() or "_"). */
export const W = "[\\p{L}\\p{N}_]";
/** Python `\W` */
export const NW = "[^\\p{L}\\p{N}_]";
/** Python `\d`: decimal digits of any script (category Nd). */
export const D = "\\p{Nd}";
/** Python `\b`: between a `\w` and a non-`\w` character (or the text edge). */
export const B = `(?:(?<=${W})(?!${W})|(?<!${W})(?=${W}))`;
/** Python `$` without MULTILINE: the end, or just before a final "\n". */
export const END = "(?=\\n?$)";
/** Python `.` without DOTALL: anything but "\n". */
export const DOT = "[^\\n]";
/** Python's whitespace set as a character-class body, for classes like `[-–—\s]`. */
export const WS_CLASS = WS_SET;

/** Compile a pattern built from the pieces above; always Unicode mode. */
export function re(source: string, flags = ""): RegExp {
  return new RegExp(source, flags.includes("u") ? flags : flags + "u");
}

const WS_ONE = re(S);
const WS_RUN = re(`${S}+`);

/** Python `len(s)`: number of code points. */
export function pyLen(s: string): number {
  let n = 0;
  for (const _ of s) n++;
  return n;
}

/** Python `s[start:]` / `s[:end]` on code points. */
export function pySlice(s: string, start: number, end?: number): string {
  return Array.from(s).slice(start, end).join("");
}

function stripSet(chars: string | undefined): (c: string) => boolean {
  return chars === undefined ? (c) => WS_ONE.test(c) : (c) => chars.includes(c);
}

/** Python `s.strip(chars)`; without `chars` Python's whitespace set. */
export function pyStrip(s: string, chars?: string): string {
  return pyRstrip(pyLstrip(s, chars), chars);
}

export function pyLstrip(s: string, chars?: string): string {
  const drop = stripSet(chars);
  const cps = Array.from(s);
  let i = 0;
  while (i < cps.length && drop(cps[i])) i++;
  return cps.slice(i).join("");
}

export function pyRstrip(s: string, chars?: string): string {
  const drop = stripSet(chars);
  const cps = Array.from(s);
  let j = cps.length;
  while (j > 0 && drop(cps[j - 1])) j--;
  return cps.slice(0, j).join("");
}

/** Python `s.split()` without arguments: runs of whitespace, no empty strings. */
export function pySplit(s: string): string[] {
  return s.split(WS_RUN).filter((p) => p !== "");
}

// The line boundaries of str.splitlines(): \r\n first, then the single characters.
const LINE_BREAK = /\r\n|[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]/u;

/** Python `s.splitlines()`: no trailing empty line after a final line break. */
export function pySplitlines(s: string): string[] {
  const parts = s.split(LINE_BREAK);
  if (parts[parts.length - 1] === "") parts.pop();
  return parts;
}

/** Python `s.isupper()` for one character: an uppercase letter (also Other_Uppercase). */
export function pyIsUpperChar(c: string): boolean {
  return /^\p{Uppercase}$/u.test(c);
}

const ND = /\p{Nd}/u;

/**
 * Python `int(s)` for a string of decimal digits of any script. Nd digits come in runs of
 * ten starting at zero, so a digit's value is its distance from the start of its run, mod 10.
 */
export function pyInt(s: string): number {
  let n = 0;
  for (const c of s) {
    let v: number;
    if (c >= "0" && c <= "9") {
      v = c.charCodeAt(0) - 48;
    } else {
      // Count the digits before this one in its run; runs longer than ten (adjacent digit
      // sets, e.g. the mathematical digits) are aligned to ten too, hence the modulo.
      let cp = c.codePointAt(0)!;
      let before = 0;
      while (cp > 0 && ND.test(String.fromCodePoint(cp - 1))) {
        cp--;
        before++;
      }
      v = before % 10;
    }
    n = n * 10 + v;
  }
  return n;
}

/** Python `round(x, ndigits)` for the probabilities and shares shown to the user. */
export function pyRound(x: number, ndigits: number): number {
  // Number(x.toFixed()) rounds the exact binary value half-up; Python rounds the exact value
  // half-to-even. They differ only when x is exactly halfway in binary, which a probability
  // from a softmax practically never is.
  return Number(x.toFixed(ndigits));
}
