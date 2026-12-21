// Impressum and Datenschutzerklärung (German law: § 5 DDG, § 18 MStV, Art. 13 DSGVO).
//
// They describe the public web version (the browser build on Vercel, docs/deploy-vercel.md):
// the document is processed in the visitor's browser only, the model comes from Hugging Face
// after a click, and Vercel delivers the page. Local and hosted builds show a short note on
// top, because what is said about Vercel and the model download does not apply to them the
// same way. Keep the text in line with what the code does (privacy.tsx, browser/modelStore.ts,
// vercel.json); if a feature starts sending or storing data, this page must change with it.
// The desktop app (desktop={true}) gets its own note on top. The section on its update check
// (clause_xray/updates.py, the one request it makes, to GitHub) is shown there and on the web
// version, whose address the desktop app's PRIVACY.txt gives as the full privacy policy.
//
// The operator data mirrors the Impressum on omartra.de. Whoever runs their own public copy
// of this app must replace OPERATOR with their own details.
//
// German only, also in the English interface, on purpose: these are legal texts under German
// law, and only the German wording is checked and binding; an unchecked translation could
// say something different. So they are not in i18n/*.json, and lang="de" on the page tells
// screen readers and browsers the text is German when the rest of the app is English. Only
// the shared back link above the title follows the interface language.
import { Title } from "@mantine/core";
import type { ReactNode } from "react";

import { BackLink } from "./DownloadPage";
import { MODEL_SIZE_MB } from "./browser/config";
import { GITHUB_URL, WEBSITE_LABEL, WEBSITE_URL } from "./links";
import type { Deployment } from "./privacy";

export const OPERATOR = {
  name: "Omar Trabulsi",
  street: "Annastr. 35",
  city: "45130 Essen",
  country: "Deutschland",
  email: "omar.github999@gmail.com",
};
export const WEB_VERSION_HOST = "clause-xray.omartra.de";
const UPDATED = "Dezember 2026";

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="cx-prose">
      <h2 className="cx-section-title">{title}</h2>
      {children}
    </section>
  );
}

function External({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a className="cx-link-inline" href={href} target="_blank" rel="noopener noreferrer">
      {children}
      <span className="cx-sr-only"> (öffnet in neuem Tab)</span>
    </a>
  );
}

function Mail() {
  return (
    <a className="cx-link-inline" href={`mailto:${OPERATOR.email}`}>
      {OPERATOR.email}
    </a>
  );
}

function Header({ title, onBack }: { title: string; onBack: () => void }) {
  return (
    <div>
      <BackLink onBack={onBack} />
      <Title order={1} id="page-title" tabIndex={-1} mt="md">
        {title}
      </Title>
    </div>
  );
}

export function ImpressumPage({ onBack }: { onBack: () => void }) {
  return (
    <div className="cx-narrow" lang="de">
      <Header title="Impressum" onBack={onBack} />
      <Section title="Angaben gemäß § 5 DDG">
        <p>
          {OPERATOR.name}
          <br />
          {OPERATOR.street}
          <br />
          {OPERATOR.city}
          <br />
          {OPERATOR.country}
        </p>
      </Section>
      <Section title="Kontakt">
        <p>
          E-Mail: <Mail />
        </p>
      </Section>
      <Section title="Verantwortlich für den Inhalt nach § 18 Abs. 2 MStV">
        <p>{OPERATOR.name}, Anschrift wie oben</p>
      </Section>
      <Section title="Haftung für Ergebnisse">
        <p>
          Clause X-ray ist ein kostenloses Open-Source-Projekt. Die Themen der Klauseln ermittelt
          ein maschinelles Lernmodell; sie können falsch sein. Die Ergebnisse sind keine
          Rechtsberatung und ersetzen keine Prüfung durch eine Fachperson. Mehr dazu unter „So
          funktioniert es“.
        </p>
      </Section>
    </div>
  );
}

interface PrivacyProps {
  onBack: () => void;
  deployment: Deployment;
  desktop?: boolean;
  // Desktop app: whether its update check is on (the intro says what the app sends).
  updateCheck?: boolean;
}

export function PrivacyPage({ onBack, deployment, desktop = false, updateCheck = false }: PrivacyProps) {
  return (
    <div className="cx-narrow" lang="de">
      <Header title="Datenschutzerklärung" onBack={onBack} />

      {desktop && (
        <p className="cx-lead">
          Sie nutzen die Desktop-App von Clause X-ray. Ihre Dokumente und das Modell bleiben auf
          Ihrem Computer.{" "}
          {updateCheck
            ? "Die App sendet nur eine Anfrage: Beim Start fragt sie bei GitHub nach, ob es eine neuere Version gibt (siehe „Suche nach Updates“)."
            : "Die Suche nach Updates ist ausgeschaltet, die App sendet keine Daten (siehe „Suche nach Updates“)."}{" "}
          Die übrigen Angaben gelten für die Web-Version unter {WEB_VERSION_HOST}.
        </p>
      )}
      {!desktop && deployment === "local" && (
        <p className="cx-lead">
          Sie nutzen Clause X-ray auf Ihrem eigenen Computer. Diese Version sendet keine Daten:
          Ihre Dokumente, das Modell und die Seite bleiben auf Ihrem Computer. Die folgenden
          Angaben gelten für die Web-Version unter {WEB_VERSION_HOST}.
        </p>
      )}
      {deployment === "hosted" && (
        <p className="cx-lead">
          In dieser gehosteten Version wird Ihr Dokument an den Server dieser Version gesendet und
          dort ausgewertet. Die folgenden Angaben gelten für die Web-Version unter{" "}
          {WEB_VERSION_HOST}, in der Dokumente den Browser nicht verlassen.
        </p>
      )}

      <Section title="Verantwortlicher">
        <p>
          {OPERATOR.name}, {OPERATOR.street}, {OPERATOR.city}. E-Mail: <Mail />
        </p>
      </Section>

      {/* Also on the web version's page: the desktop app's PRIVACY.txt points there. */}
      {(desktop || deployment === "browser") && (
        <Section title="Suche nach Updates (Desktop-App)">
          <p>
            Wenn die Suche nach Updates eingeschaltet ist, fragt die Desktop-App bei jedem Start einmal bei GitHub (api.github.com) nach, ob es
            eine neuere Version gibt. Dabei verarbeitet GitHub die technisch notwendigen Daten,
            insbesondere Ihre IP-Adresse, den Zeitpunkt und eine allgemeine Kennung der App
            („clause-x-ray-desktop“). Ihre Dokumente und Angaben über Sie oder Ihren Computer
            werden nicht übertragen. Gibt es eine neuere Version, zeigt die App einen Link zur
            Download-Seite auf GitHub; heruntergeladen und installiert wird nur, wenn Sie das
            selbst tun.
          </p>
          <p>
            Rechtsgrundlage ist Art. 6 Abs. 1 lit. f DSGVO; mein berechtigtes Interesse ist, Sie
            auf Fehlerbehebungen und neue Versionen hinzuweisen. Anbieter: GitHub, Inc., 88 Colin
            P. Kelly Jr. Street, San Francisco, CA 94107, USA. Dabei können Daten in die USA
            übermittelt werden; GitHub stützt dies auf das EU-US Data Privacy Framework. Weitere
            Informationen:{" "}
            <External href="https://docs.github.com/site-policy/privacy-policies/github-general-privacy-statement">
              Datenschutzerklärung von GitHub
            </External>
            .
          </p>
          <p>
            Ein- und ausschalten: bei der Installation mit der Option „Automatisch nach Updates
            suchen“, danach in der Datei <code>settings.ini</code> im Programmordner (
            <code>check=true</code> oder <code>check=false</code>). In der ZIP-Version ist die
            Suche ausgeschaltet. Die Option <code>--no-update-check</code> schaltet sie für einen
            Start ab.
          </p>
        </Section>
      )}

      <Section title="Ihre Dokumente bleiben in Ihrem Browser">
        <p>
          Texte und Dateien, die Sie einfügen oder hochladen, werden ausschließlich in Ihrem
          Browser ausgewertet. Sie werden weder an mich noch an Dritte übertragen und nicht
          gespeichert: Das Ergebnis liegt nur im Arbeitsspeicher und ist nach dem Neuladen oder
          Schließen der Seite verschwunden. Die Content-Security-Policy der Seite erlaubt
          Verbindungen nur zu dieser Website und zu Hugging Face (für das Modell, siehe unten).
        </p>
      </Section>

      <Section title="Hosting und Server-Logfiles">
        <p>
          Beim Aufruf dieser Website verarbeitet der Hosting-Anbieter technisch notwendige Daten
          (z. B. IP-Adresse, Zeitpunkt, aufgerufene Seite, Browser), um die Seite auszuliefern
          und vor Missbrauch zu schützen. Rechtsgrundlage ist Art. 6 Abs. 1 lit. f DSGVO.
          Anbieter: Vercel Inc., 440 N Barranca Ave #4133, Covina, CA 91723, USA. Dabei können
          Daten in die USA übermittelt werden; der Anbieter stützt dies auf das EU-US Data
          Privacy Framework bzw. die Standardvertragsklauseln der EU-Kommission.
        </p>
      </Section>

      <Section title="Download des Modells von Hugging Face">
        <p>
          Das Modell (ca. {MODEL_SIZE_MB} MB) wird erst geladen, wenn Sie auf „Modell
          herunterladen“ klicken. Ihr Browser ruft die Modelldateien dann direkt bei Hugging Face
          ab (huggingface.co und dessen Auslieferungsserver). Dabei verarbeitet Hugging Face die
          dafür technisch notwendigen Daten, insbesondere Ihre IP-Adresse, den Zeitpunkt, die
          abgerufenen Dateien und Angaben zum Browser. Ihre Dokumente werden dabei nicht
          übertragen.
        </p>
        <p>
          Rechtsgrundlage ist Art. 6 Abs. 1 lit. f DSGVO; mein berechtigtes Interesse ist, Ihnen
          die angeforderte Auswertung im Browser bereitzustellen. Anbieter: Hugging Face, Inc.,
          USA; Niederlassung in der EU: Hugging Face SAS, 9 rue des Colonnes, 75002 Paris,
          Frankreich. Dabei können Daten in die USA übermittelt werden. Weitere Informationen:{" "}
          <External href="https://huggingface.co/privacy">Datenschutzerklärung von Hugging Face</External>.
        </p>
      </Section>

      <Section title="Speicherung im Browser, keine Cookies">
        <p>
          Damit das Modell nicht bei jedem Besuch neu geladen werden muss, legt die Seite die
          Modelldateien im Speicher Ihres Browsers ab (Cache Storage). Sie enthalten keine Daten
          über Sie. Das ist für die von Ihnen gewünschte Auswertung im Browser unbedingt
          erforderlich (§ 25 Abs. 2 Nr. 2 TDDDG). Sie können das Modell jederzeit mit „Modell aus
          dem Browser entfernen“ auf der Startseite oder über die Einstellungen Ihres Browsers
          löschen.
        </p>
        <p>
          Diese Website setzt keine Cookies, nutzt keine Reichweitenmessung und kein Tracking.
          Schriftarten werden nicht von fremden Servern geladen.
        </p>
      </Section>

      <Section title="Externe Links">
        <p>
          Links zu <External href={GITHUB_URL}>GitHub</External>, Hugging Face oder{" "}
          <External href={WEBSITE_URL}>{WEBSITE_LABEL}</External> führen auf Seiten anderer
          Anbieter bzw. auf meine Website; dort gelten deren Datenschutzbestimmungen.
        </p>
      </Section>

      <Section title="Ihre Rechte">
        <p>
          Sie haben das Recht auf Auskunft, Berichtigung, Löschung, Einschränkung der
          Verarbeitung, Datenübertragbarkeit und Widerspruch (Art. 15–21 DSGVO) sowie das Recht
          auf Beschwerde bei einer Datenschutz-Aufsichtsbehörde, z. B. der LDI NRW.
        </p>
        <p className="cx-note">Stand: {UPDATED}</p>
      </Section>
    </div>
  );
}
