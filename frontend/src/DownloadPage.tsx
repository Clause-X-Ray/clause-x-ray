// Download page, after the Stitch mockup "clause_x_ray_app_herunterladen". The desktop
// builds are step 4 of docs/app-plan.md; until they exist the page says so instead of
// linking to a file.
import { Title } from "@mantine/core";
import { useTranslation } from "react-i18next";

import { GitHubStarLink } from "./ExternalLinks";
import { BackIcon } from "./icons";
import { LOCAL_RUN_URL } from "./links";
import { PrivacyText, type Deployment } from "./privacy";

const BUILDS = [
  { system: "Windows", format: "Installer", detail: "x64 · .exe" },
  { system: "Linux", format: "AppImage", detail: "x86_64 · .AppImage" },
];

interface Props {
  onBack: () => void;
  deployment: Deployment;
}

export function DownloadPage({ onBack, deployment }: Props) {
  // lang="de": not translated yet, so in the English interface this page stays marked as
  // German for screen readers and browsers (CONTRIBUTING.md, "Translating"). Remove it
  // together with the last German text. The shared links inside set their own lang.
  return (
    <div className="cx-narrow" lang="de">
      <div>
        <BackLink onBack={onBack} />
        <Title order={1} id="page-title" tabIndex={-1} mt="md">
          App herunterladen
        </Title>
        <p className="cx-lead">
          Die Desktop-App für Windows und Linux wird vollständig offline laufen, mit dem Modell
          an Bord, ohne Browser und ohne Server. Sie kommt in einer späteren Version.
        </p>
      </div>

      <section className="cx-platforms" aria-label="Plattformen">
        {BUILDS.map((b) => (
          <div className="cx-platform" key={b.system}>
            <div>
              <h2>
                {b.system} · {b.format}
              </h2>
              <span className="cx-mono cx-muted">{b.detail}</span>
            </div>
            <span className="cx-status-chip">Noch nicht verfügbar</span>
          </div>
        ))}
      </section>

      <section>
        <Title order={2} size="h3">
          Heute schon lokal ausführen
        </Title>
        <p className="cx-note">
          Für technisch Erfahrene: Mit Docker oder Python läuft Clause X-ray schon jetzt auf
          Ihrem eigenen Computer, das Dokument verlässt ihn dann nicht. Die Anleitung steht auf
          GitHub.
        </p>
        <a className="cx-link" href={LOCAL_RUN_URL} target="_blank" rel="noopener noreferrer" style={{ marginTop: 8 }}>
          Anleitung auf GitHub
          <span className="cx-sr-only"> (öffnet in neuem Tab)</span>
        </a>
      </section>

      <div>
        <p className="cx-note">
          Sie möchten die Entwicklung verfolgen oder unterstützen? Ein Stern auf GitHub hilft.
        </p>
        <div style={{ marginTop: 12 }}>
          <GitHubStarLink />
        </div>
      </div>

      {deployment !== "hosted" && (
        <p className="cx-note">
          <PrivacyText deployment={deployment} onDownload={onBack} />
        </p>
      )}
    </div>
  );
}

/** "Zurück zur Startseite", shared by the secondary pages. Part of the shared shell, so it is
 * already translated (i18n/*.json, "shell"); the rest of this page is not yet. Its own `lang`
 * keeps it right inside the German-only legal pages (lang="de") when the interface is English. */
export function BackLink({ onBack }: { onBack: () => void }) {
  const { t, i18n } = useTranslation();
  return (
    <a
      className="cx-link"
      lang={i18n.resolvedLanguage}
      href="#"
      onClick={(e) => {
        e.preventDefault();
        onBack();
      }}
    >
      <BackIcon />
      {t("shell.backToStart")}
    </a>
  );
}
