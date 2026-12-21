// "Geplante Funktionen": what the next releases are meant to bring, one calm line each.
// Only plans written down in docs/app-plan.md and docs/new-topics-plan.md belong here, with
// a status and no dates. Update PLANNED (and its texts in i18n/de.json and en.json, under
// "planned.items") when those documents change.
//
// The first page moved to the translation setup, as the example for the others: every
// visible text comes from i18n/*.json via t(), nothing German is left in this file.
import { Title } from "@mantine/core";
import { useTranslation } from "react-i18next";

import { BackLink } from "./DownloadPage";
import { ContributeLink } from "./ExternalLinks";
import type de from "./i18n/de.json";

// Ids, not display texts: the chip's style (styles.css, data-status) must not depend on
// the language.
type Status = "inProgress" | "planned";
// One entry per key of "planned.items" in de.json, so a plan without texts (or texts
// without a plan) is a type error.
type PlanId = keyof typeof de.planned.items;

// Source: docs/new-topics-plan.md (new topics) and docs/app-plan.md steps 3, 4, 7, 9, 10 and
// 11 (read carefully and notes, desktop app, local AI assistant, topics overview, data and
// sources page, English interface). The web version (step 5) is released. Not listed on
// purpose: clauses that fit no topic are covered today by "Sonstiges", AGB beyond online
// shops come before the open-source release, not in a later one.
export const PLANNED: { id: PlanId; status: Status }[] = [
  { id: "newTopics", status: "inProgress" },
  { id: "english", status: "inProgress" },
  { id: "topicsOverview", status: "planned" },
  { id: "dataSources", status: "planned" },
  { id: "readCarefully", status: "planned" },
  { id: "assistant", status: "planned" },
  // Built, not released until it is code-signed (docs/app-plan.md, step 4).
  { id: "desktop", status: "inProgress" },
];

export function PlannedPage({ onBack }: { onBack: () => void }) {
  const { t } = useTranslation();
  return (
    <div className="cx-narrow">
      <div>
        <BackLink onBack={onBack} />
        <Title order={1} id="page-title" tabIndex={-1} mt="md">
          {t("planned.title")}
        </Title>
        <p className="cx-lead">{t("planned.lead")}</p>
      </div>

      <ul className="cx-list cx-platforms">
        {PLANNED.map((p) => (
          <li className="cx-platform" key={p.id}>
            <div className="cx-planned-text">
              <h2>{t(`planned.items.${p.id}.title`)}</h2>
              <p className="cx-note">{t(`planned.items.${p.id}.text`)}</p>
            </div>
            <span className="cx-status-chip" data-status={p.status}>
              {t(`planned.status.${p.status}`)}
            </span>
          </li>
        ))}
      </ul>

      <div>
        <p className="cx-note">{t("planned.note")}</p>
        <div style={{ marginTop: 12 }}>
          <ContributeLink />
        </div>
      </div>
    </div>
  );
}
