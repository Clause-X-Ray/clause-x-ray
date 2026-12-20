// Helpers with Python semantics (py.ts) and the regex speed guard of the ports.
import { describe, expect, it } from "vitest";

import { cleanText, maskEntities } from "./clean";
import { splitClauses } from "./extract";
import { pyInt, pyLen, pySplit, pySplitlines, pyStrip } from "./py";

describe("python string semantics", () => {
  it("splitlines drops only the trailing empty line", () => {
    expect(pySplitlines("")).toEqual([]);
    expect(pySplitlines("\n")).toEqual([""]);
    expect(pySplitlines("a\r\nb\rc\u2028d\n\ne\n")).toEqual(["a", "b", "c", "d", "", "e"]);
  });
  it("strip and split use Python's whitespace, not JavaScript's", () => {
    // U+FEFF is whitespace for trim() but not for Python; \x1c is the other way round.
    expect(pyStrip("\ufeffa\x1c")).toBe("\ufeffa");
    expect(pySplit(" a\x1cb  c ")).toEqual(["a", "b", "c"]);
  });
  it("len counts code points", () => {
    expect(pyLen("a\u{1d400}b")).toBe(3);
  });
  it("int reads digits of any script", () => {
    expect(pyInt("42")).toBe(42);
    expect(pyInt("\u0663\u0661")).toBe(31); // Arabic-Indic 3, 1
    expect(pyInt("\u{1d7d9}")).toBe(1); // mathematical double-struck 1
  });
});

describe("regexes stay linear on long tokens", () => {
  // Same inputs as tests/test_clean.py: unbounded patterns took ~30 s on 40k characters.
  for (const evil of ["a.".repeat(20000), "a@".repeat(20000), "0 ".repeat(20000), "a".repeat(40000) + ".de", "1.1?".repeat(10000)]) {
    it(`${JSON.stringify(evil.slice(0, 6))}... (${evil.length} chars)`, () => {
      const start = performance.now();
      maskEntities(cleanText(evil));
      splitClauses(evil);
      expect(performance.now() - start).toBeLessThan(2000);
    });
  }
});
