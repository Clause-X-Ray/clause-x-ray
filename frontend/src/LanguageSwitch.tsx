// The DE / EN switch in the header (i18n/index.ts does the switching and remembers it).
//
// Two toggle buttons in a labelled group rather than a <select>: one click, both options
// visible, and `aria-pressed` tells screen readers which one is on. Each language is named
// in its own language ("Deutsch", "English"), as language pickers usually do, because a
// reader who does not know the current language must still find theirs; `lang` on each
// button makes screen readers pronounce the name correctly. The visible text is the short
// code; the accessible name starts with it (WCAG 2.5.3, label in name).
import { useTranslation } from "react-i18next";

import { currentLanguage, setLanguage, type Language } from "./i18n";

const OPTIONS: { lang: Language; code: string; name: string }[] = [
  { lang: "de", code: "DE", name: "Deutsch" },
  { lang: "en", code: "EN", name: "English" },
];

export function LanguageSwitch() {
  // Subscribes to language changes, so the pressed state follows the switch.
  const { t } = useTranslation();
  const active = currentLanguage();
  return (
    <div className="cx-lang" role="group" aria-label={t("language.switchLabel")}>
      {OPTIONS.map((o) => (
        <button
          key={o.lang}
          type="button"
          className="cx-lang-option"
          lang={o.lang}
          aria-pressed={active === o.lang}
          onClick={() => setLanguage(o.lang)}
        >
          {o.code}
          <span className="cx-sr-only">, {o.name}</span>
        </button>
      ))}
    </div>
  );
}
