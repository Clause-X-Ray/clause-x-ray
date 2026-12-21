// The translation files: en.json may lag behind de.json (German fallback), but it must not
// contain keys German does not have (a typo or a renamed key would never be shown), and a
// translated text must keep the placeholders of the German one. Runs in node; the switch in
// the running app is tested in LanguageSwitch.test.tsx.
import { describe, expect, it } from "vitest";

import { DISCLAIMER_SHORT } from "../privacy";
import de from "./de.json";
import en from "./en.json";

type Tree = { [key: string]: string | Tree };

/** "a.b.c" -> text, for every leaf. */
function flatten(tree: Tree, prefix = ""): Map<string, string> {
  const out = new Map<string, string>();
  for (const [key, value] of Object.entries(tree)) {
    const path = prefix ? `${prefix}.${key}` : key;
    if (typeof value === "string") out.set(path, value);
    else for (const [k, v] of flatten(value, path)) out.set(k, v);
  }
  return out;
}

const placeholders = (text: string) => [...text.matchAll(/\{\{\s*(\w+)\s*\}\}/g)].map((m) => m[1]).sort();

const deKeys = flatten(de as Tree);
const enKeys = flatten(en as Tree);

describe("translation files", () => {
  it("German has a text for every key", () => {
    for (const [key, text] of deKeys) expect(text.trim(), key).not.toBe("");
  });

  it("English has no key that German lacks", () => {
    const extra = [...enKeys.keys()].filter((k) => !deKeys.has(k));
    expect(extra).toEqual([]);
  });

  it("English keeps the placeholders of the German text", () => {
    for (const [key, text] of enKeys) {
      if (text === "") continue; // not translated yet: German is shown
      expect(placeholders(text), key).toEqual(placeholders(deKeys.get(key)!));
    }
  });

  it("the pages already moved are fully translated", () => {
    // Every key under these sections has English. Add a section here when its page is
    // translated, so it cannot silently fall back to German later.
    const done = ["shell.", "language.", "pageTitle.", "planned."];
    const missing = [...deKeys.keys()].filter(
      (k) => done.some((p) => k.startsWith(p)) && !enKeys.get(k),
    );
    expect(missing).toEqual([]);
  });

  it("the footer's short disclaimer equals DISCLAIMER_SHORT in privacy.tsx", () => {
    // Two copies of one text until privacy.tsx moves to the translation files (then the
    // constant goes and this test with it).
    expect(de.shell.disclaimerShort).toBe(DISCLAIMER_SHORT);
  });
});
