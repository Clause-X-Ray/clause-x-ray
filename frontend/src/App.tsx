// App frame: header (logo, version, page links), the views, footer.
// Views: start (upload) or result, the download page, "So funktioniert es", "Geplante
// Funktionen", Impressum and Datenschutz. The pages have their own URL hash (#download, ...)
// so the browser back button works; no router library is needed for six places.
//
// /api/health is read once here: it gives the version (header and footer; never hard-coded
// in the frontend), the upload limit and the deployment mode (privacy.tsx).
//
// In the desktop app (health.desktop) the header has no "App herunterladen": the user has
// the app. Instead it asks /api/update once, and only if GitHub has a newer desktop release
// it shows "Update auf vX", a link that opens the release page in the user's browser. The
// app itself never downloads or installs an update.
//
// Texts of the shell (header, footer, skip link, tab titles) come from i18n/*.json ("shell",
// "pageTitle"); the language switch sits in the header. Impressum and Datenschutz stay German
// in both languages (see LegalPages.tsx), so their link texts and tab titles are not keys.
//
// The browser build (VITE_CLAUSE_XRAY_DEPLOYMENT=browser, docs/app-plan.md step 5b) has no
// backend: no /api/health call, the version comes from pyproject.toml at build time, the
// limits from core/analyse.ts, and documents go to the in-browser model (browser/), which
// the user downloads once with the button in ModelPanel. No consent dialog: nothing is sent.
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { useTranslation } from "react-i18next";

// Side effect: sets up i18next before the first render (also when a test renders App).
import "./i18n";

import {
  classifyFile,
  classifyText,
  fetchHealth,
  fetchUpdate,
  type ClassifyResult,
  type Health,
  type UpdateStatus,
} from "./api";
import { classifyFileInBrowser, classifyTextInBrowser } from "./browser/classify";
import { browserModel, type BrowserModel } from "./browser/client";
import { IS_BROWSER_BUILD } from "./browser/config";
import { MAX_UPLOAD_BYTES } from "./core/analyse";
import { ModelPanel } from "./ModelPanel";
import { BackgroundGrid } from "./BackgroundGrid";
import { ConsentDialog } from "./ConsentDialog";
import { hasStoredConsent, storeConsent } from "./consent";
import { DownloadPage } from "./DownloadPage";
import { ContributeLink, GitHubStarLink } from "./ExternalLinks";
import { HowItWorksPage } from "./HowItWorksPage";
import { LanguageSwitch } from "./LanguageSwitch";
import { ImpressumPage, PrivacyPage } from "./LegalPages";
import { DownloadIcon, HelpIcon, LogoMark } from "./icons";
import { RELEASE_PAGE_PREFIX, WEBSITE_LABEL, WEBSITE_URL } from "./links";
import { PlannedPage } from "./PlannedPage";
import { deploymentOf } from "./privacy";
import { ResultView } from "./ResultView";
import { StartScreen, type Backend } from "./StartScreen";

type Page = "app" | "download" | "how" | "planned" | "impressum" | "privacy";
const PAGE_HASH: Record<Page, string> = {
  app: "",
  download: "#download",
  how: "#so-funktioniert-es",
  planned: "#geplant",
  impressum: "#impressum",
  privacy: "#datenschutz",
};
// Tab titles. The legal pages are German only, so their titles are too.
const LEGAL_TITLE = { impressum: "Impressum", privacy: "Datenschutzerklärung" } as const;
function usePageTitle(page: Page): string {
  const { t } = useTranslation();
  // The start page says what the app does: this is what search results and tabs show.
  if (page === "app") return t("pageTitle.app");
  const name = page === "impressum" || page === "privacy" ? LEGAL_TITLE[page] : t(`pageTitle.${page}`);
  return `${name} · Clause X-ray`;
}

function pageOf(hash: string): Page {
  const found = (Object.keys(PAGE_HASH) as Page[]).find((p) => p !== "app" && PAGE_HASH[p] === hash);
  return found ?? "app";
}

function useHash(): [string, (h: string) => void] {
  const [hash, setHash] = useState(window.location.hash);
  useEffect(() => {
    const onChange = () => setHash(window.location.hash);
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  const go = (h: string) => {
    if (h === "") {
      // Back to the app without a trailing "#" in the address bar ("location.hash = ''"
      // would leave one), and no new history entry when the app is already showing.
      if (!window.location.hash) return;
      history.pushState(null, "", window.location.pathname + window.location.search);
      setHash("");
    } else {
      window.location.hash = h;
    }
  };
  return [hash, go];
}

// The "unreachable" messages are shown on the start screen and move to the translation
// files together with StartScreen.tsx (still German, see CONTRIBUTING.md, "Translating").
const SERVER_BACKEND: Backend = {
  classifyText,
  classifyFile,
  unreachable: "Der Server ist nicht erreichbar. Läuft die App noch?",
};

function browserBackend(model: BrowserModel): Backend {
  return {
    classifyText: (text) => classifyTextInBrowser(text, model.classifier()),
    classifyFile: (file) => classifyFileInBrowser(file, model.classifier()),
    unreachable: "Bei der Auswertung im Browser ist ein Fehler aufgetreten. Laden Sie die Seite neu.",
  };
}

// A store that never changes, for the server builds (hooks must run in the same order).
const NO_MODEL = { subscribe: () => () => {}, getState: () => null };

interface Props {
  // Tests pass their own model (fake worker); the app uses the page's one.
  model?: BrowserModel;
  browser?: boolean;
}

export function App({ browser = IS_BROWSER_BUILD, model: givenModel }: Props = {}) {
  const { t } = useTranslation();
  const [hash, go] = useHash();
  const page = pageOf(hash);
  const pageTitle = usePageTitle(page);
  // The result lives in memory only: reloading the page forgets the document.
  const [result, setResult] = useState<ClassifyResult | null>(null);
  // Pasted text lives here, not in the start screen, so "Neues Dokument" brings it back for
  // editing and retrying instead of an empty field. Memory only, like the result.
  const [draft, setDraft] = useState("");
  const [health, setHealth] = useState<Health | null>(null);
  const [healthFailed, setHealthFailed] = useState(false);
  const deployment = browser ? "browser" : deploymentOf(health?.deployment);
  // Browser build: the model and its state. init() only looks into the browser's cache;
  // the download starts from the button (ModelPanel), never by itself.
  const model = useMemo(() => (browser ? (givenModel ?? browserModel()) : null), [browser, givenModel]);
  const store = model ?? NO_MODEL;
  const modelState = useSyncExternalStore(store.subscribe, store.getState);
  useEffect(() => {
    model?.init();
  }, [model]);
  const backend = useMemo(() => (model ? browserBackend(model) : SERVER_BACKEND), [model]);
  // Hosted web version only: the user must agree to the host's terms before a document is
  // sent (ConsentDialog). Local mode never asks. The dialog opens by itself on the start
  // screen; closed without agreeing, the start screen offers to open it again.
  const [consented, setConsented] = useState(hasStoredConsent);
  const [consentOpen, setConsentOpen] = useState(true);
  const consentNeeded = deployment === "hosted" && !consented;
  const agree = () => {
    storeConsent();
    setConsented(true);
  };

  useEffect(() => {
    if (browser) return; // no backend to ask
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealthFailed(true));
  }, [browser]);

  // Desktop app only: one request; the server waits for its check, so no polling. A failed
  // request is the same as "no update": nothing is shown.
  const desktop = !browser && health?.desktop === true;
  const updateCheck = desktop && health?.update_check === true;
  const [update, setUpdate] = useState<UpdateStatus | null>(null);
  useEffect(() => {
    if (!updateCheck) return; // check off: the route does not exist
    fetchUpdate()
      .then(setUpdate)
      .catch(() => setUpdate(null));
  }, [updateCheck]);
  const updateUrl =
    update?.status === "available" && update.latest && update.url?.startsWith(RELEASE_PAGE_PREFIX)
      ? update.url
      : null;

  // The tab title follows the page and the language.
  useEffect(() => {
    document.title = pageTitle;
  }, [pageTitle]);

  // After a view change, move focus to the new view's heading (id "page-title"), so
  // keyboard and screen reader users start at the top of what they asked for. Not on the
  // first render: a fresh page load keeps the browser's focus. Not on a language switch
  // either: focus stays on the switch.
  const view = page === "app" ? (result ? "result" : "start") : page;
  const firstRender = useRef(true);
  useEffect(() => {
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    window.scrollTo({ top: 0 });
    document.getElementById("page-title")?.focus({ preventScroll: true });
  }, [view, page]);

  const open = (p: Page) => go(PAGE_HASH[p]);
  // Brand button: back to the start screen from anywhere, also from a result (which is
  // discarded, like "Neues Dokument prüfen" does).
  const home = () => {
    setResult(null);
    go("");
  };

  // The header is sticky. Its real height (it wraps differently per width and font size)
  // goes into --cx-header-h, which styles.css uses for scroll-padding, the clauses'
  // scroll-margin and the top offset of the sticky overview and map, so nothing a jump or
  // a focus move lands on hides under the header.
  // The footer is sticky too (bottom); its height is --cx-footer-h, for scroll-padding-bottom
  // and the height of the sticky overview and map.
  const headerRef = useRef<HTMLElement>(null);
  const footerRef = useRef<HTMLElement>(null);
  useEffect(() => {
    const header = headerRef.current;
    const footer = footerRef.current;
    if (!header || !footer) return;
    const set = () => {
      const root = document.documentElement.style;
      root.setProperty("--cx-header-h", `${header.offsetHeight}px`);
      root.setProperty("--cx-footer-h", `${footer.offsetHeight}px`);
    };
    set();
    const ro = new ResizeObserver(set);
    ro.observe(header);
    ro.observe(footer);
    return () => ro.disconnect();
  }, []);

  // "Zum Inhalt springen": focus <main> directly. A plain href="#main" would change the hash,
  // which this app uses for its pages.
  const skipToMain = (e: React.MouseEvent) => {
    e.preventDefault();
    const main = document.getElementById("main");
    main?.focus({ preventScroll: true });
    main?.scrollIntoView({ block: "start" });
  };
  const version = browser ? `v${__APP_VERSION__}` : health ? `v${health.version}` : null;

  return (
    <div className="cx-page">
      <BackgroundGrid />
      <a className="cx-skip" href="#main" onClick={skipToMain}>
        {t("shell.skipToMain")}
      </a>
      <header className="cx-header" ref={headerRef}>
        <div className="cx-bar">
          <button type="button" className="cx-brand" onClick={home}>
            <LogoMark size={24} />
            <span>Clause X-ray</span>
            {version && <span className="cx-mono cx-version">{version}</span>}
            <span className="cx-sr-only">{t("shell.toHomepage")}</span>
          </button>
          {/* Page links, then the language switch (not a page, so outside the nav). */}
          <div className="cx-header-tools">
            <nav className="cx-header-actions" aria-label={t("shell.pagesNav")}>
              <a
                className="cx-button"
                href={PAGE_HASH.how}
                aria-current={page === "how" ? "page" : undefined}
              >
                <HelpIcon />
                {/* On phones only the icon shows; the text stays for screen readers. */}
                <span className="cx-btn-label">{t("shell.howItWorks")}</span>
              </a>
              <GitHubStarLink compact />
              {desktop ? (
                updateUrl && (
                  <a className="cx-button cx-button-update" href={updateUrl} target="_blank" rel="noopener noreferrer">
                    <DownloadIcon />
                    <span className="cx-btn-label">{t("shell.updateTo", { version: update?.latest })}</span>
                    <span className="cx-sr-only">{t("shell.updateOpensBrowser")}</span>
                  </a>
                )
              ) : (
                <a
                  className="cx-button"
                  href={PAGE_HASH.download}
                  aria-current={page === "download" ? "page" : undefined}
                >
                  <DownloadIcon />
                  <span className="cx-btn-label">{t("shell.download")}</span>
                </a>
              )}
            </nav>
            <LanguageSwitch />
          </div>
        </div>
      </header>

      <main className="cx-main" id="main" tabIndex={-1}>
        {page === "download" ? (
          <DownloadPage onBack={() => open("app")} deployment={deployment} />
        ) : page === "how" ? (
          <HowItWorksPage
            onBack={() => open("app")}
            onDownload={() => open("download")}
            deployment={deployment}
            version={version}
          />
        ) : page === "planned" ? (
          <PlannedPage onBack={() => open("app")} />
        ) : page === "impressum" ? (
          <ImpressumPage onBack={() => open("app")} />
        ) : page === "privacy" ? (
          <PrivacyPage onBack={() => open("app")} deployment={deployment} desktop={desktop} updateCheck={updateCheck} />
        ) : result ? (
          <ResultView result={result} deployment={deployment} onNew={() => setResult(null)} />
        ) : (
          <StartScreen
            backend={backend}
            onResult={setResult}
            text={draft}
            onTextChange={setDraft}
            maxBytes={browser ? MAX_UPLOAD_BYTES : health?.limits.max_upload_bytes}
            serverDown={healthFailed}
            deployment={deployment}
            onDownload={() => open("download")}
            locked={consentNeeded}
            onShowConsent={() => setConsentOpen(true)}
            modelPanel={
              model && modelState ? (
                <ModelPanel state={modelState} onDownload={() => model.download()} onRemove={() => model.remove()} />
              ) : undefined
            }
            modelReady={!model || modelState?.kind === "ready"}
          />
        )}
      </main>

      <ConsentDialog
        opened={consentNeeded && consentOpen && page === "app" && !result}
        onAgree={agree}
        onClose={() => setConsentOpen(false)}
        onDownload={() => {
          setConsentOpen(false);
          open("download");
        }}
      />

      {/* Sticky, one slim line. On phones only version, disclaimer and the legal links stay
          (Impressum and Datenschutz must be reachable from every page); the other links are on
          the "So funktioniert es" page (section "Mehr"). */}
      <footer className="cx-footer" ref={footerRef}>
        <div className="cx-bar">
          <p>
            Clause X-ray {version && <span className="cx-mono">{version}</span>} ·{" "}
            <a className="cx-link-inline" href={PAGE_HASH.how}>
              {t("shell.disclaimerShort")}
            </a>{" "}
            ·{" "}
            {/* German in both languages, like the pages they open: lang="de" lets screen
                readers pronounce them as German when the rest is English. */}
            <a className="cx-link-inline" href={PAGE_HASH.impressum} lang="de">
              Impressum
            </a>{" "}
            ·{" "}
            <a className="cx-link-inline" href={PAGE_HASH.privacy} lang="de">
              Datenschutz
            </a>
          </p>
          <nav className="cx-footer-links" aria-label={t("shell.morePagesNav")}>
            <a className="cx-link" href={PAGE_HASH.planned}>
              {t("shell.planned")}
            </a>
            <a className="cx-link" href={WEBSITE_URL} target="_blank" rel="noopener noreferrer">
              {WEBSITE_LABEL}
              <span className="cx-sr-only">{t("shell.opensInNewTab")}</span>
            </a>
            <ContributeLink compact />
          </nav>
        </div>
      </footer>
    </div>
  );
}
