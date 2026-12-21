// The privacy statement, in one place. What the app may promise depends on where it runs,
// which the backend reports in /api/health as "deployment" (server.py, CLAUSE_XRAY_DEPLOYMENT):
// - "local": the app runs on the user's own computer (Docker, `clause-xray serve`, later the
//   desktop app). The document never leaves that computer.
// - "hosted": a public web version (docs/app-plan.md step 5a), a Hugging Face Space. The
//   document IS sent to that server, so this text must not say "stays on this computer" or
//   "never uploaded". Nor may it promise what the app does not control: transport encryption
//   is up to the host, and Hugging Face runs the server, so it is a third party that handles
//   the request. The consent dialog (ConsentDialog.tsx) says the same, with the links below.
// - "browser": the static web version (step 5b, VITE_CLAUSE_XRAY_DEPLOYMENT=browser at build
//   time, no backend). The document is read and classified on the user's device and never
//   sent anywhere. The model itself is downloaded once from Hugging Face, after an explicit
//   click (ModelPanel.tsx); that request shows Hugging Face the user's IP address, so the
//   text says so instead of claiming that nothing ever goes over the network.
// - unknown (health call failed, older backend, new mode): no promise at all, a neutral line.

export type Deployment = "local" | "hosted" | "browser" | "unknown";

// The host of the hosted version and its terms; the consent dialog links both.
export const HOST_NAME = "Hugging Face";
export const HOST_TERMS_URL = "https://huggingface.co/terms-of-service";
export const HOST_PRIVACY_URL = "https://huggingface.co/privacy";

export function deploymentOf(value: string | undefined | null): Deployment {
  return value === "local" || value === "hosted" ? value : "unknown";
}

interface Props {
  deployment: Deployment;
  // Opens the download page; the hosted text points there for documents that must stay local.
  onDownload: () => void;
}

/** The privacy statement for the current deployment, as running text (no wrapper). */
export function PrivacyText({ deployment, onDownload }: Props) {
  if (deployment === "local") {
    return (
      <>
        Alles bleibt auf diesem Computer: Das Dokument wird von einem lokalen Modell
        verarbeitet, nicht ins Internet hochgeladen, nicht gespeichert und nicht protokolliert.
      </>
    );
  }
  if (deployment === "browser") {
    return (
      <>
        Ihr Dokument bleibt in Ihrem Browser: Es wird auf Ihrem Gerät gelesen und ausgewertet,
        nicht hochgeladen, nicht gespeichert und nicht protokolliert. Nur das Modell wird einmal
        von {HOST_NAME} geladen; dabei erfährt {HOST_NAME} Ihre IP-Adresse (es gilt die{" "}
        <a className="cx-link-inline" href={HOST_PRIVACY_URL} target="_blank" rel="noopener noreferrer">
          Datenschutzerklärung
        </a>{" "}
        von {HOST_NAME}). Danach liegt das Modell im Speicher Ihres Browsers.
      </>
    );
  }
  if (deployment === "hosted") {
    return (
      <>
        Diese Web-Version läuft bei {HOST_NAME}: Das Dokument wird an einen Server von{" "}
        {HOST_NAME} gesendet und dort von unserem Modell verarbeitet. Die App speichert es
        nicht und schreibt keinen Dokumenttext ins Protokoll; für den Server gelten die{" "}
        <a className="cx-link-inline" href={HOST_TERMS_URL} target="_blank" rel="noopener noreferrer">
          Nutzungsbedingungen
        </a>{" "}
        und die{" "}
        <a className="cx-link-inline" href={HOST_PRIVACY_URL} target="_blank" rel="noopener noreferrer">
          Datenschutzerklärung
        </a>{" "}
        von {HOST_NAME}. Für Dokumente, die Ihren Computer nicht verlassen dürfen,{" "}
        <a
          className="cx-link-inline"
          href="#download"
          onClick={(e) => {
            e.preventDefault();
            onDownload();
          }}
        >
          führen Sie die App lokal aus
        </a>
        .
      </>
    );
  }
  return <>Das Dokument wird vom Modell dieser Anwendung durchleuchtet.</>;
}

/** Short form for the status line of the result ("lokal verarbeitet"), or null. */
export function processedWhere(deployment: Deployment): string | null {
  if (deployment === "local") return "lokal verarbeitet";
  if (deployment === "hosted") return `auf einem Server von ${HOST_NAME} verarbeitet`;
  if (deployment === "browser") return "im Browser verarbeitet";
  return null;
}

// Disclaimer about the model's results, in one place like the privacy texts. The wording is
// a proposal, not checked by a lawyer. Full text: "So funktioniert es" (section "Grenzen und
// Haftung"). Short form: start screen, result view, consent dialog. The footer already shows
// the translated copy, key "shell.disclaimerShort" in i18n/de.json and en.json: keep the German
// one identical to DISCLAIMER_SHORT until this file moves to the translation files.
export const DISCLAIMER_FULL =
  "Die Ergebnisse erzeugt ein KI-Modell (maschinelles Lernen). Sie können falsch oder " +
  "unvollständig sein und ersetzen keine Rechtsberatung. Prüfen Sie wichtige Stellen immer im " +
  "Originaltext. Die Nutzung erfolgt ohne Gewähr; für die Richtigkeit der Ergebnisse wird " +
  "keine Haftung übernommen, soweit gesetzlich zulässig.";
export const DISCLAIMER_SHORT = "KI-Ergebnis, kann Fehler enthalten. Keine Rechtsberatung, ohne Gewähr.";
