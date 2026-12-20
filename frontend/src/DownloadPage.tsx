// Download page, after the Stitch mockup "clause_x_ray_app_herunterladen". The desktop
// builds are step 4 of docs/app-plan.md; until they exist the page says so instead of
// linking to a file.
import { Title } from "@mantine/core";

import { GitHubStarLink } from "./ExternalLinks";
import { BackIcon } from "./icons";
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
  return (
    <div className="cx-narrow">
      <div>
        <BackLink onBack={onBack} />
        <Title order={1} id="page-title" tabIndex={-1} mt="md">
          App herunterladen
        </Title>
        <p className="cx-lead">
          Die Desktop-App für Windows und Linux wird vollständig offline laufen, mit dem Modell
          an Bord, ohne Browser und ohne Server. Sie ist noch in Arbeit.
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

/** "Zurück zur Startseite", shared by the secondary pages. */
export function BackLink({ onBack }: { onBack: () => void }) {
  return (
    <a
      className="cx-link"
      href="#"
      onClick={(e) => {
        e.preventDefault();
        onBack();
      }}
    >
      <BackIcon />
      Zurück zur Startseite
    </a>
  );
}
