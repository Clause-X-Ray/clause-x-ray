// Plain outgoing links: "Auf GitHub einen Stern geben" and "Mitwirken". Deliberately no
// GitHub star widget, no script from github.com or buttons.github.io and no live star
// count: the app makes no third-party requests (CSP, privacy). The URLs live in links.ts.
// Part of the shared shell (header, footer, several pages): texts from i18n/*.json, "shell".
// Each link sets its own lang, because it also sits inside pages that are still German and
// marked lang="de" (DownloadPage, HowItWorksPage) while the interface is English.
import { useTranslation } from "react-i18next";

import { CONTRIBUTING_URL, GITHUB_URL } from "./links";

/** The GitHub mark (Octocat silhouette), single path, in currentColor. */
function GitHubMark({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" aria-hidden="true" focusable="false">
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
    </svg>
  );
}

/** Link to the repository. ``compact``: short visible text for the header; the accessible
 * name still starts with the visible words (WCAG 2.5.3, label in name), in both languages. */
export function GitHubStarLink({ compact = false }: { compact?: boolean }) {
  const { t, i18n } = useTranslation();
  return (
    <a
      className="cx-button"
      lang={i18n.resolvedLanguage}
      href={GITHUB_URL}
      target="_blank"
      rel="noopener noreferrer"
      aria-label={(compact ? t("shell.starShortName") : t("shell.star")) + t("shell.opensInNewTab")}
    >
      <GitHubMark />
      <span className={compact ? "cx-btn-label" : undefined}>
        {compact ? t("shell.starShort") : t("shell.star")}
      </span>
    </a>
  );
}

/** Link to the contributing guide, same style as the star link; ``compact`` renders it as a
 * text link (slim sticky footer). */
export function ContributeLink({ compact = false }: { compact?: boolean }) {
  const { t, i18n } = useTranslation();
  return (
    <a
      className={compact ? "cx-link" : "cx-button"}
      lang={i18n.resolvedLanguage}
      href={CONTRIBUTING_URL}
      target="_blank"
      rel="noopener noreferrer"
      aria-label={t("shell.contribute") + t("shell.opensInNewTab")}
    >
      <GitHubMark />
      {t("shell.contribute")}
    </a>
  );
}
