// Types for the translation keys: German (de.json) is the source of truth, so `t("...")`
// with a key that de.json does not have is a type error (`npm run typecheck`), not a text
// that silently shows the raw key at runtime. en.json is checked against de.json by
// i18n.test.ts instead, since it may lag behind on purpose (German fallback).
import "i18next";

import type de from "./de.json";

declare module "i18next" {
  interface CustomTypeOptions {
    defaultNS: "translation";
    resources: { translation: typeof de };
    // Matches `returnEmptyString: false` in index.ts.
    returnEmptyString: false;
  }
}
