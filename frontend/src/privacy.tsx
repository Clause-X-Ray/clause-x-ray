// The privacy statement, in one place. What the app may promise depends on where it runs,
// which the backend reports in /api/health as "deployment" (server.py, CLAUSE_XRAY_DEPLOYMENT):
// - "local": the app runs on the user's own computer (Docker, `clause-xray serve`, later the
//   desktop app). The document never leaves that computer.
// - "hosted": a public web version (docs/app-plan.md step 5a). The document IS sent to that
//   server, so this text must not say "stays on this computer" or "never uploaded".
// - unknown (health call failed, older backend, new mode): no promise at all, a neutral line.
// Step 5b (model in the browser) will add a third mode here; nothing else needs to change.

export type Deployment = "local" | "hosted" | "unknown";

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
  if (deployment === "hosted") {
    return (
      <>
        Das Dokument wird verschlüsselt an den Server dieser Web-Version übertragen und dort
        von unserem eigenen Modell verarbeitet. Es wird nicht gespeichert, nicht protokolliert
        und nicht an Dritte weitergegeben. Für Dokumente, die Ihren Computer nicht verlassen
        dürfen, nutzen Sie die{" "}
        <a
          className="cx-link-inline"
          href="#download"
          onClick={(e) => {
            e.preventDefault();
            onDownload();
          }}
        >
          App für Ihren Computer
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
  if (deployment === "hosted") return "auf dem Server verarbeitet";
  return null;
}

// Disclaimer about the model's results, in one place like the privacy texts. The wording is
// a proposal, not checked by a lawyer. Full text: "So funktioniert es" (section "Grenzen und
// Haftung"). Short form: start screen, result view, footer.
export const DISCLAIMER_FULL =
  "Die Ergebnisse erzeugt ein KI-Modell (maschinelles Lernen). Sie können falsch oder " +
  "unvollständig sein und ersetzen keine Rechtsberatung. Prüfen Sie wichtige Stellen immer im " +
  "Originaltext. Die Nutzung erfolgt ohne Gewähr; für die Richtigkeit der Ergebnisse wird " +
  "keine Haftung übernommen, soweit gesetzlich zulässig.";
export const DISCLAIMER_SHORT = "KI-Ergebnis, kann Fehler enthalten. Keine Rechtsberatung, ohne Gewähr.";
