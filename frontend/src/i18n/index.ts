// Translations of the interface: i18next set up once, imported for its side effect by
// main.tsx and App.tsx (so tests that render App get it too). Components read their texts
// with `useTranslation()` from react-i18next; the texts live in de.json and en.json next to
// this file. How to add a key or translate a page: CONTRIBUTING.md, section "Translating".
//
// Why bundled JSON and no loader plugin: the local app promises that it makes no outgoing
// requests, and the Vercel build sends a CSP that allows connections only to the site and
// the model download. Both languages are part of the JavaScript bundle (a few kB), so
// switching never fetches anything.
//
// German is the default and the fallback: a key missing in en.json shows the German text,
// never the key itself. That is what lets pages move to English one at a time. The user's
// browser language is deliberately not used: the app is German first, and English is an
// explicit choice with the switch in the header, remembered in localStorage.
import i18next from "i18next";
import { initReactI18next } from "react-i18next";

import de from "./de.json";
import en from "./en.json";

export const LANGUAGES = ["de", "en"] as const;
export type Language = (typeof LANGUAGES)[number];
export const DEFAULT_LANGUAGE: Language = "de";

// Same naming as the consent key (consent.ts).
const STORAGE_KEY = "clause-xray:language";

function isLanguage(value: unknown): value is Language {
  return typeof value === "string" && (LANGUAGES as readonly string[]).includes(value);
}

/** The stored choice, or German. Storage can be blocked (private windows) or throw. */
export function storedLanguage(): Language {
  try {
    const value = window.localStorage.getItem(STORAGE_KEY);
    return isLanguage(value) ? value : DEFAULT_LANGUAGE;
  } catch {
    return DEFAULT_LANGUAGE;
  }
}

/** Switch the interface language and remember it for the next visit. */
export function setLanguage(lang: Language): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, lang);
  } catch {
    // Not stored: the choice holds for this page load only.
  }
  void i18next.changeLanguage(lang);
}

/** The language currently shown (German until the instance has a valid one). */
export function currentLanguage(): Language {
  return isLanguage(i18next.resolvedLanguage) ? i18next.resolvedLanguage : DEFAULT_LANGUAGE;
}

// <html lang> must name the language the page is in, so screen readers pick the right voice
// and pronunciation, and browsers offer the right translation and hyphenation (WCAG 3.1.1).
i18next.on("languageChanged", (lng) => {
  if (typeof document !== "undefined") {
    document.documentElement.lang = isLanguage(lng) ? lng : DEFAULT_LANGUAGE;
  }
});

if (!i18next.isInitialized) {
  void i18next.use(initReactI18next).init({
    resources: { de: { translation: de }, en: { translation: en } },
    lng: typeof window === "undefined" ? DEFAULT_LANGUAGE : storedLanguage(),
    fallbackLng: DEFAULT_LANGUAGE,
    supportedLngs: [...LANGUAGES],
    // Resources are in memory: initialise synchronously, so the first render already has
    // the right texts (no flash of keys or of the other language).
    initAsync: false,
    // React escapes what it renders; escaping here too would show "&amp;" etc.
    interpolation: { escapeValue: false },
    // An empty string in en.json means "not translated yet": fall back to German instead
    // of showing nothing.
    returnEmptyString: false,
  });
}

export default i18next;
