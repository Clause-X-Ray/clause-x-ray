// "Geplante Funktionen": what the next releases are meant to bring, one calm line each.
// Only plans written down in docs/app-plan.md and docs/new-topics-plan.md belong here, with
// a status and no dates. Update PLANNED when those documents change.
import { Title } from "@mantine/core";

import { BackLink } from "./DownloadPage";
import { ContributeLink } from "./ExternalLinks";

type Status = "in Arbeit" | "geplant";

// Source: docs/new-topics-plan.md (new topics) and docs/app-plan.md steps 3-5 and 7 (read
// carefully and notes, desktop app, web version, local AI assistant). Not listed on purpose: clauses that fit
// no topic are covered today by "Sonstiges", and AGB beyond online shops come before the
// open-source release, not in a later one.
export const PLANNED: { title: string; text: string; status: Status }[] = [
  {
    title: "Weitere Klauselthemen",
    text: "Zuerst Kündigung und Vertragslaufzeit, damit auch solche Klauseln ein passendes Thema bekommen.",
    status: "in Arbeit",
  },
  {
    title: "Stellen zum genauen Lesen und eigene Notizen",
    text: "Hinweise auf Fristen, Verlängerungen, Gebühren und Haftungsgrenzen, immer als Hinweis, nie als rechtliche Bewertung; dazu Notizen pro Klausel, die auf Ihrem Gerät bleiben.",
    status: "geplant",
  },
  {
    title: "Kleiner lokaler KI-Assistent",
    text: "Ein kleines Sprachmodell (LFM), das direkt auf Ihrem Computer läuft und beim Lesen der AGB hilft. Der Text verlässt dabei den Computer nicht.",
    status: "geplant",
  },
  {
    title: "Desktop-App",
    text: "Für Windows und Linux, läuft vollständig offline.",
    status: "geplant",
  },
  {
    title: "Kostenlose Web-Version",
    text: "Clause X-ray im Browser nutzen, ohne Installation.",
    status: "geplant",
  },
];

export function PlannedPage({ onBack }: { onBack: () => void }) {
  return (
    <div className="cx-narrow">
      <div>
        <BackLink onBack={onBack} />
        <Title order={1} id="page-title" tabIndex={-1} mt="md">
          Geplante Funktionen
        </Title>
        <p className="cx-lead">Was die nächsten Versionen bringen sollen. Ohne Termine.</p>
      </div>

      <ul className="cx-list cx-platforms">
        {PLANNED.map((p) => (
          <li className="cx-platform" key={p.title}>
            <div className="cx-planned-text">
              <h2>{p.title}</h2>
              <p className="cx-note">{p.text}</p>
            </div>
            <span className="cx-status-chip" data-status={p.status}>
              {p.status === "in Arbeit" ? "In Arbeit" : "Geplant"}
            </span>
          </li>
        ))}
      </ul>

      <div>
        <p className="cx-note">
          Clause X-ray ist ein offenes Projekt. Hinweise, Fehlerberichte und Beiträge sind
          willkommen.
        </p>
        <div style={{ marginTop: 12 }}>
          <ContributeLink />
        </div>
      </div>
    </div>
  );
}
