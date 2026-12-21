// "So funktioniert es": what happens to a document, what the model knows, how good it is,
// its limits and the privacy statement. Plain and short. The numbers are the ones in
// docs/results.md (gbert-base, seed 43, AGB-DE test set); update both together.
import { Title } from "@mantine/core";
import type { ReactNode } from "react";

import { BackLink } from "./DownloadPage";
import { ContributeLink } from "./ExternalLinks";
import { AGB_DE_URL, GITHUB_URL, WEBSITE_LABEL, WEBSITE_URL } from "./links";
import { DISCLAIMER_FULL, PrivacyText, type Deployment } from "./privacy";

interface Props {
  onBack: () => void;
  onDownload: () => void;
  deployment: Deployment;
  version: string | null;
}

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

export function HowItWorksPage({ onBack, onDownload, deployment, version }: Props) {
  // lang="de": not translated yet, so in the English interface this page stays marked as
  // German for screen readers and browsers (CONTRIBUTING.md, "Translating"). Remove it
  // together with the last German text. The shared links inside set their own lang.
  return (
    <div className="cx-narrow" lang="de">
      <div>
        <BackLink onBack={onBack} />
        <Title order={1} id="page-title" tabIndex={-1} mt="md">
          So funktioniert es
        </Title>
        <p className="cx-lead">
          Clause X-ray ordnet jeder Klausel einer AGB ein Thema zu, damit Sie die wichtigen
          Stellen schneller finden. Lesen müssen Sie sie weiterhin selbst.
        </p>
      </div>

      <Section title="Was mit Ihrem Dokument passiert">
        <ol>
          <li>
            Der Text wird aus der Datei gelesen (.txt oder .pdf mit markierbarem Text). Bei
            PDF-Dateien werden Kopf- und Fußzeilen sowie Seitenzahlen entfernt.
          </li>
          <li>Der Text wird in Klauseln geteilt: eine Klausel pro Absatz, mit ihrer Überschrift.</li>
          <li>
            Ein deutsches Sprachmodell (gbert-base, für diese Aufgabe nachtrainiert) ordnet jeder
            Klausel genau ein Thema zu und gibt an, wie sicher es sich ist.
          </li>
          <li>
            Die Themen werden zu Gruppen zusammengefasst. Unter „Zuerst lesen“ stehen die Gruppen,
            die für Kundinnen und Kunden am wichtigsten sind: Widerruf, Zahlung und Preise,
            Lieferung, Gewährleistung und Haftung.
          </li>
        </ol>
      </Section>

      <Section title="Was das Modell kennt">
        <p>
          Die 22 Themen des Datensatzes <External href={AGB_DE_URL}>AGB-DE</External> (Braun und
          Matthes, ACL 2024, Lizenz CC BY-SA 4.0): von Fachleuten ausgezeichnete
          Klauseln aus 93 AGB von Online-Shops. Mit diesen Klauseln wurde das Modell trainiert.
        </p>
      </Section>

      <Section title="Wie gut es ist">
        <p>
          Auf AGB-DE-Verträgen, die das Modell beim Training nicht gesehen hat, ist die
          Zuordnung in <span className="cx-mono">84,6 %</span> der Klauseln richtig (Macro-F1{" "}
          <span className="cx-mono">80,0 %</span>, der Durchschnitt über alle Themen).
        </p>
        <p>
          Ist sich das Modell bei einer Klausel unter <span className="cx-mono">50 %</span>{" "}
          sicher, wird sie als „unsicher“ markiert und das zweitbeste Thema angezeigt. Solche
          Zuordnungen sind oft falsch: Lesen Sie diese Klauseln selbst. Bei AGB von
          Dienstleistungen und Abos ist das Modell deutlich häufiger unsicher als bei Shops, die
          Waren verkaufen.
        </p>
      </Section>

      <Section title="Grenzen und Haftung">
        <ul>
          <li>Unterstützt werden nur deutschsprachige AGB von Online-Shops.</li>
          <li>
            Manche Klauselarten kennt das Modell noch nicht, zum Beispiel Kündigung und
            Vertragslaufzeit. Weitere Themen sind geplant.
          </li>
          <li>Eine Klausel kann ein falsches Thema bekommen, auch ohne „unsicher“-Markierung.</li>
        </ul>
        <p>
          Clause X-ray hilft beim Finden, nicht beim Bewerten. Ob eine Klausel wirksam oder
          fair ist, beurteilt die App nicht.
        </p>
        <p>{DISCLAIMER_FULL}</p>
      </Section>

      <Section title="Datenschutz">
        <p>
          <PrivacyText deployment={deployment} onDownload={onDownload} />
        </p>
      </Section>

      <Section title="Version und Quellcode">
        <p>
          {version ? (
            <>
              Diese Version: <span className="cx-mono">{version}</span>.{" "}
            </>
          ) : null}
          Der Quellcode liegt auf <External href={GITHUB_URL}>GitHub</External>.
        </p>
      </Section>

      {/* The same links as in the footer, which keeps only version and disclaimer on phones. */}
      <Section title="Mehr">
        <ul>
          <li>
            <a className="cx-link-inline" href="#geplant">
              Geplante Funktionen
            </a>
          </li>
          <li>
            Autor: <External href={WEBSITE_URL}>{WEBSITE_LABEL}</External>
          </li>
        </ul>
        <div>
          <ContributeLink />
        </div>
      </Section>
    </div>
  );
}
