// App frame: header (logo, version, page links), the views, footer.
// Views: start (upload) or result, the download page, "So funktioniert es" and "Geplante
// Funktionen". The pages have their own URL hash (#download, ...) so the browser back
// button works; no router library is needed for four places.
//
// /api/health is read once here: it gives the version (header and footer; never hard-coded
// in the frontend), the upload limit and the deployment mode (privacy.tsx).
import { useEffect, useRef, useState } from "react";

import { fetchHealth, type ClassifyResult, type Health } from "./api";
import { BackgroundGrid } from "./BackgroundGrid";
import { DownloadPage } from "./DownloadPage";
import { ContributeLink, GitHubStarLink } from "./ExternalLinks";
import { HowItWorksPage } from "./HowItWorksPage";
import { LogoMark } from "./icons";
import { WEBSITE_LABEL, WEBSITE_URL } from "./links";
import { PlannedPage } from "./PlannedPage";
import { deploymentOf, DISCLAIMER_SHORT } from "./privacy";
import { ResultView } from "./ResultView";
import { StartScreen } from "./StartScreen";

type Page = "app" | "download" | "how" | "planned";
const PAGE_HASH: Record<Page, string> = {
  app: "",
  download: "#download",
  how: "#so-funktioniert-es",
  planned: "#geplant",
};
const PAGE_TITLE: Record<Page, string> = {
  app: "Clause X-ray",
  download: "App herunterladen · Clause X-ray",
  how: "So funktioniert es · Clause X-ray",
  planned: "Geplante Funktionen · Clause X-ray",
};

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
    if (h === "" && window.location.hash) {
      // Back to the app without a trailing "#" in the address bar.
      history.pushState(null, "", window.location.pathname + window.location.search);
      setHash("");
    } else {
      window.location.hash = h;
    }
  };
  return [hash, go];
}

export function App() {
  const [hash, go] = useHash();
  const page = pageOf(hash);
  // The result lives in memory only: reloading the page forgets the document.
  const [result, setResult] = useState<ClassifyResult | null>(null);
  // Pasted text lives here, not in the start screen, so "Neues Dokument" brings it back for
  // editing and retrying instead of an empty field. Memory only, like the result.
  const [draft, setDraft] = useState("");
  const [health, setHealth] = useState<Health | null>(null);
  const [healthFailed, setHealthFailed] = useState(false);
  const deployment = deploymentOf(health?.deployment);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealthFailed(true));
  }, []);

  // After a view change, move focus to the new view's heading (id "page-title"), so
  // keyboard and screen reader users start at the top of what they asked for, and set the
  // tab title. Not on the first render: a fresh page load keeps the browser's focus.
  const view = page === "app" ? (result ? "result" : "start") : page;
  const firstRender = useRef(true);
  useEffect(() => {
    document.title = PAGE_TITLE[page];
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    window.scrollTo({ top: 0 });
    document.getElementById("page-title")?.focus({ preventScroll: true });
  }, [view, page]);

  const open = (p: Page) => go(PAGE_HASH[p]);
  const version = health ? `v${health.version}` : null;

  return (
    <div className="cx-page">
      <BackgroundGrid />
      <header className="cx-header">
        <div className="cx-bar">
          <button type="button" className="cx-brand" onClick={() => open("app")}>
            <LogoMark size={24} />
            <span>Clause X-ray</span>
            {version && <span className="cx-mono cx-version">{version}</span>}
            <span className="cx-sr-only">, zur Startseite</span>
          </button>
          <nav className="cx-header-actions" aria-label="Seiten">
            <a
              className="cx-button"
              href={PAGE_HASH.how}
              aria-current={page === "how" ? "page" : undefined}
            >
              So funktioniert es
            </a>
            <GitHubStarLink compact />
            <a
              className="cx-button"
              href={PAGE_HASH.download}
              aria-current={page === "download" ? "page" : undefined}
            >
              App herunterladen
            </a>
          </nav>
        </div>
      </header>

      <main className="cx-main">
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
        ) : result ? (
          <ResultView result={result} deployment={deployment} onNew={() => setResult(null)} />
        ) : (
          <StartScreen
            onResult={setResult}
            text={draft}
            onTextChange={setDraft}
            maxBytes={health?.limits.max_upload_bytes}
            serverDown={healthFailed}
            deployment={deployment}
            onDownload={() => open("download")}
          />
        )}
      </main>

      <footer className="cx-footer">
        <div className="cx-bar">
          <p>
            Clause X-ray {version && <span className="cx-mono">{version}</span>} ·{" "}
            <a className="cx-link-inline" href={PAGE_HASH.how}>
              {DISCLAIMER_SHORT}
            </a>{" "}
            · Nur deutschsprachige Shop-AGB
          </p>
          <nav className="cx-header-actions" aria-label="Weitere Seiten">
            <a className="cx-link" href={PAGE_HASH.how}>
              So funktioniert es
            </a>
            <a className="cx-link" href={PAGE_HASH.planned}>
              Geplante Funktionen
            </a>
            <a className="cx-link" href={WEBSITE_URL} target="_blank" rel="noopener noreferrer">
              {WEBSITE_LABEL}
              <span className="cx-sr-only"> (öffnet in neuem Tab)</span>
            </a>
            <ContributeLink />
          </nav>
        </div>
      </footer>
    </div>
  );
}
