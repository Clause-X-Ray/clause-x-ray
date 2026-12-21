// Result screen, after the Stitch mockup "clause_x_ray_ergebnis": overview on the left
// (Zuerst lesen, Alle Themen, Nicht gefunden), the "Röntgenbild" document map in the
// middle, the document on the right. The document stays in front: overview and map only
// help to get to the right paragraph faster. Groups, labels and the completeness list come
// from the API (app/topics.py), never from here. In the English interface, the topic and
// group names are swapped for the English ones from core/topics.ts (German where none is
// written yet); the rest of this view is not translated yet (CONTRIBUTING.md, "Translating").
import { Button } from "@mantine/core";
import { useMediaQuery } from "@mantine/hooks";
import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { useTranslation } from "react-i18next";

import {
  clauseNumber,
  clauses as clauseCount,
  percent,
  seconds,
  type Clause,
  type ClassifyResult,
  type Group as TopicGroup,
} from "./api";
import { withTopicNames } from "./core/topics";
import { HatchIcon, InfoIcon } from "./icons";
import { DISCLAIMER_SHORT, processedWhere, type Deployment } from "./privacy";
import { topicColor } from "./theme";

interface Props {
  result: ClassifyResult;
  deployment: Deployment;
  onNew: () => void;
}

export function ResultView({ result: apiResult, deployment, onNew }: Props) {
  // Topic and group names in the interface language; everything else as the API sent it.
  const { i18n } = useTranslation();
  const lang = i18n.resolvedLanguage ?? "de";
  const result = useMemo(() => withTopicNames(apiResult, lang), [apiResult, lang]);
  // Group id the document is filtered to, or null for the whole document.
  const [filter, setFilter] = useState<string | null>(null);
  // Clause whose details are open (also the one a jump link or the map jumped to).
  const [selected, setSelected] = useState<number | null>(null);
  // Scroll target, applied after the next render so a cleared filter has shown the clause.
  const [scrollTo, setScrollTo] = useState<number | null>(null);
  // Clause at the top of the reading area: the scan line on the map.
  const current = useCurrentClause(result.clauses.length, filter);

  const groupsById = useMemo(
    () => Object.fromEntries(result.groups.map((g) => [g.id, g])),
    [result.groups],
  );
  const shown = filter ? result.clauses.filter((c) => c.group === filter) : result.clauses;
  const total = result.clauses.length;

  useEffect(() => {
    if (scrollTo === null) return;
    const card = document.getElementById(`clause-${scrollTo}`);
    card?.scrollIntoView({ block: "start" });
    // Move focus too: otherwise keyboard and screen reader users stay at the link in the
    // overview, and the next Tab goes on from there. preventScroll keeps the position the
    // scroll above set.
    card?.focus({ preventScroll: true });
    setScrollTo(null);
  }, [scrollTo]);

  const jumpTo = (id: number) => {
    setFilter(null);
    setSelected(id);
    setScrollTo(id);
  };

  const applyFilter = (id: string | null) => {
    setFilter(id);
    setSelected(null);
    // Wide screens: the overview is sticky, so the top of the page shows the filtered
    // document. Narrow screens: the overview sits above the document, so scroll to the map
    // and the document instead of back up to the filter list.
    if (window.matchMedia("(min-width: 62em)").matches) window.scrollTo({ top: 0 });
    else document.querySelector(".cx-strip-wrap")?.scrollIntoView({ block: "start" });
  };

  const label = (topic: string) => result.topic_labels[topic] ?? topic;
  const where = processedWhere(deployment);
  const status = [
    clauseCount(result.stats.clauses),
    `${result.stats.unsure} unsicher`,
    seconds(result.stats.seconds),
    result.model.name,
    ...(where ? [where] : []),
  ].join(" · ");

  // lang="de": not translated yet, so in the English interface this view stays marked as
  // German for screen readers and browsers (CONTRIBUTING.md, "Translating"). Remove it
  // together with the last German text. Until then, English topic names (core/topics.ts)
  // shown here are inside this German region: a known, temporary mismatch.
  return (
    <div className="cx-result" lang="de">
      {/* One h1 for the view, for screen readers and as the focus target after the upload;
          the mockup shows no visible page title here, the document is the content. */}
      <h1 id="page-title" tabIndex={-1} className="cx-sr-only">
        Ergebnis: {clauseCount(total)} durchleuchtet
      </h1>

      {/* What the result is: the model knows AGB of online shops selling goods. Always shown,
          at the top (also in a screenshot of the result). When the document does not look
          like such AGB (many unsure clauses, analyse.scope_warning), a warning takes its
          place; it states the scope too. Not on top of the language warning. */}
      {result.scope_warning ? (
        <div className="cx-notice" data-tone="warning" role="status">
          <InfoIcon />
          <p>
            Dieses Dokument sieht nicht wie typische AGB eines Online-Shops aus: Bei{" "}
            <span className="cx-mono">{Math.round(result.scope_warning.unsure_share * 100)} %</span> der
            Klauseln ist das Modell unsicher. Das Modell kennt bisher nur AGB von Online-Shops,
            die Waren verkaufen; bei Abos, Dienstleistungen oder anderen Verträgen sind die
            Themen weniger zuverlässig.
          </p>
        </div>
      ) : (
        !result.language_warning && (
          <p className="cx-notice cx-notice-compact">
            <InfoIcon size={14} />
            <span>
              Ausgewertet als AGB eines Online-Shops (Waren). Bei anderen Dokumenten sind die
              Ergebnisse weniger zuverlässig.
            </span>
          </p>
        )
      )}

      {result.language_warning && (
        <div className="cx-notice" data-tone="warning" role="status">
          <InfoIcon />
          <p>{result.language_warning}</p>
        </div>
      )}

      <aside className="cx-overview" aria-label="Dokumentübersicht">
        <ReadFirst groups={result.groups} onJump={jumpTo} />
        <AllTopics groups={result.groups} total={total} active={filter} onFilter={applyFilter} />
        <NotFound missing={result.missing_topics} onJump={jumpTo} />
      </aside>

      <DocumentMap
        clauses={result.clauses}
        groupsById={groupsById}
        label={label}
        filter={filter}
        current={current}
        selected={selected}
        onJump={jumpTo}
      />

      <section className="cx-document" aria-label="Durchleuchtete Klauseln">
        <div className="cx-status">
          <p className="cx-mono">{status}</p>
          <Button variant="default" size="xs" onClick={onNew}>
            Neues Dokument
          </Button>
        </div>
        {/* The model can be wrong: said once, above the clauses, calmly (no warning colour). */}
        <p className="cx-disclaimer">
          <InfoIcon size={14} />
          {DISCLAIMER_SHORT}
        </p>

        {filter && (
          <p className="cx-filter-note">
            <span>
              <span className="cx-mono">
                {shown.length} von {total}
              </span>{" "}
              Klauseln: <strong>{groupsById[filter]?.name}</strong>
            </span>
            <button type="button" className="cx-link" onClick={() => applyFilter(null)}>
              Ganzes Dokument zeigen
            </button>
          </p>
        )}

        {shown.map((c) => (
          <ClauseCard
            key={c.id}
            clause={c}
            total={total}
            group={groupsById[c.group]}
            label={label}
            threshold={result.unsure_threshold}
            selected={selected === c.id}
            onToggle={() => setSelected(selected === c.id ? null : c.id)}
          />
        ))}
      </section>
    </div>
  );
}

/** Id of the first clause card whose bottom is below the top of the window (scroll spy).
 * Read on scroll, at most once per frame; cards are found by their DOM id.
 * `filter` is a dependency so the spy re-reads the cards after a filter change has rendered:
 * the filter jumps to the top, and when the page is already there no scroll event fires. */
function useCurrentClause(count: number, filter: string | null): number | null {
  const [current, setCurrent] = useState<number | null>(null);
  useEffect(() => {
    let frame = 0;
    const update = () => {
      frame = 0;
      const cards = document.querySelectorAll<HTMLElement>(".cx-clause");
      let found: number | null = null;
      // Just below the sticky header, and on narrow screens below the map stuck under it.
      const header = (document.querySelector(".cx-header")?.getBoundingClientRect().bottom ?? 0) + 8;
      const map = (document.querySelector(".cx-strip-wrap")?.getBoundingClientRect().bottom ?? 0) + 8;
      const edge = window.matchMedia("(min-width: 62em)").matches ? header : Math.max(header, map);
      for (const card of cards) {
        if (card.getBoundingClientRect().bottom > edge) {
          found = Number(card.dataset.clauseId);
          break;
        }
      }
      setCurrent(found);
    };
    const onScroll = () => {
      if (!frame) frame = requestAnimationFrame(update);
    };
    update();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
      if (frame) cancelAnimationFrame(frame);
    };
  }, [count, filter]);
  return current;
}

interface MapProps {
  clauses: Clause[];
  groupsById: Record<string, TopicGroup>;
  label: (topic: string) => string;
  filter: string | null;
  current: number | null;
  selected: number | null;
  onJump: (id: number) => void;
}

/** "Röntgenbild": one thin mark per clause in document order, coloured by topic group,
 * hatched when unsure; the scan line marks the clause at the top of the reading area.
 *
 * Keyboard: the map is one tab stop (roving tabindex, toolbar pattern); arrow keys move
 * between marks, Home/End go to the first/last, Enter or Space jumps to the clause.
 * Screen readers: every mark is a button named "Klausel 05: title, topic, 94 %", and the
 * description says what the map is; the colour legend is the "Alle Themen" list. */
function DocumentMap({ clauses, groupsById, label, filter, current, selected, onJump }: MapProps) {
  const vertical = useMediaQuery("(min-width: 62em)") ?? true;
  const [focusIndex, setFocusIndex] = useState(0);
  const [tip, setTip] = useState<{ text: string; x: number; y: number } | null>(null);
  const refs = useRef<(HTMLButtonElement | null)[]>([]);
  const total = clauses.length;

  // The tab stop follows the reading position until the user moves within the map.
  const currentIndex = clauses.findIndex((c) => c.id === (selected ?? current));
  const tabIndexAt = refs.current.some((r) => r === document.activeElement)
    ? focusIndex
    : Math.max(0, currentIndex);

  const name = (c: Clause, i: number) =>
    `Klausel ${clauseNumber(i, total)}: ${c.title || "ohne Überschrift"}, ` +
    `${label(c.topic)}, ${percent(c.confidence)}${c.unsure ? ", unsicher" : ""}`;

  const showTip = (el: HTMLElement, text: string) => {
    const r = el.getBoundingClientRect();
    setTip(vertical ? { text, x: r.right + 10, y: r.top - 4 } : { text, x: r.left, y: r.bottom + 6 });
  };

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const keys: Record<string, number> = {
      ArrowDown: 1,
      ArrowRight: 1,
      ArrowUp: -1,
      ArrowLeft: -1,
      PageDown: 10,
      PageUp: -10,
    };
    let next: number | null = null;
    if (e.key in keys) next = Math.min(total - 1, Math.max(0, tabIndexAt + keys[e.key]));
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = total - 1;
    if (next === null) return;
    e.preventDefault();
    setFocusIndex(next);
    refs.current[next]?.focus();
  };

  return (
    <div className="cx-strip-wrap">
      <p id="map-help" className="cx-sr-only">
        Röntgenbild des Dokuments: eine Markierung pro Klausel in Dokumentreihenfolge, gefärbt
        nach Themengruppe. Mit den Pfeiltasten wählen, mit der Eingabetaste zur Klausel springen.
      </p>
      <div
        className="cx-strip"
        role="toolbar"
        aria-label="Röntgenbild"
        aria-describedby="map-help"
        aria-orientation={vertical ? "vertical" : "horizontal"}
        onKeyDown={onKeyDown}
      >
        {clauses.map((c, i) => {
          const text = name(c, i);
          return (
            <button
              key={c.id}
              ref={(el) => {
                refs.current[i] = el;
              }}
              type="button"
              className="cx-mark"
              style={{ ["--mark-color" as string]: topicColor(c.group) }}
              tabIndex={i === tabIndexAt ? 0 : -1}
              aria-label={text}
              aria-current={c.id === current ? "location" : undefined}
              data-unsure={c.unsure}
              data-filtered={filter !== null && c.group !== filter}
              data-current={c.id === current}
              data-selected={c.id === selected}
              onClick={() => {
                setTip(null);
                onJump(c.id);
              }}
              onFocus={(e) => {
                setFocusIndex(i);
                showTip(e.currentTarget, `${text} · ${groupsById[c.group]?.name ?? c.group}`);
              }}
              onBlur={() => setTip(null)}
              onMouseEnter={(e) => showTip(e.currentTarget, `${text} · ${groupsById[c.group]?.name ?? c.group}`)}
              onMouseLeave={() => setTip(null)}
            />
          );
        })}
      </div>
      {/* One tooltip for the whole map (not one per mark); the button names already carry
          the same text for screen readers. */}
      {tip && (
        <div className="cx-strip-tip cx-mono" style={{ left: tip.x, top: tip.y }} aria-hidden="true">
          {tip.text}
        </div>
      )}
    </div>
  );
}

// "1 Klausel", "3 Klauseln", and "unsicher" when every clause of the group is below the
// threshold, so it matches the "Nicht gefunden" list, which does not count unsure clauses.
function countLabel(g: TopicGroup): string {
  const n = clauseCount(g.count);
  if (g.count === 0 || g.unsure_count < g.count) return n;
  return g.count === 1 ? `${n}, unsicher` : `${n}, alle unsicher`;
}

function ReadFirst({ groups, onJump }: { groups: TopicGroup[]; onJump: (id: number) => void }) {
  return (
    <section>
      <h2 className="cx-section-title">Zuerst lesen</h2>
      <ul className="cx-list cx-readfirst">
        {groups
          .filter((g) => g.read_first)
          .map((g) => (
            <li key={g.id}>
              <span className="cx-readfirst-name">
                <span>{g.name}</span>
                <span className="cx-mono cx-muted">{countLabel(g)}</span>
              </span>
              {g.first_clause_id !== null ? (
                <button
                  type="button"
                  className="cx-link"
                  onClick={() => onJump(g.first_clause_id!)}
                  aria-label={`${g.name}: zur ersten Klausel`}
                >
                  Zur ersten Klausel
                </button>
              ) : (
                <span className="cx-muted">nicht gefunden</span>
              )}
            </li>
          ))}
      </ul>
    </section>
  );
}

interface AllTopicsProps {
  groups: TopicGroup[];
  total: number;
  active: string | null;
  onFilter: (id: string | null) => void;
}

function AllTopics({ groups, total, active, onFilter }: AllTopicsProps) {
  return (
    <section>
      <h2 className="cx-section-title">Alle Themen</h2>
      {/* Real buttons, in the tab order; aria-pressed says which filter is on. The swatches
          are also the colour legend of the Röntgenbild. */}
      <ul className="cx-list cx-filters">
        <li>
          <button
            type="button"
            className="cx-filter"
            aria-pressed={active === null}
            onClick={() => onFilter(null)}
          >
            <span className="cx-filter-name">
              <span className="cx-swatch" style={{ background: "var(--cx-primary)" }} aria-hidden="true" />
              Ganzes Dokument
            </span>
            <span className="cx-mono">{total}</span>
          </button>
        </li>
        {groups.map((g) => (
          <li key={g.id}>
            <button
              type="button"
              className="cx-filter"
              aria-pressed={active === g.id}
              disabled={g.count === 0}
              onClick={() => onFilter(g.id)}
            >
              <span className="cx-filter-name">
                <span className="cx-swatch" style={{ background: topicColor(g.id) }} aria-hidden="true" />
                {g.name}
              </span>
              <span className="cx-mono">{g.count}</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

interface NotFoundProps {
  missing: ClassifyResult["missing_topics"];
  onJump: (id: number) => void;
}

function NotFound({ missing, onJump }: NotFoundProps) {
  return (
    <section>
      <h2 className="cx-section-title">Nicht gefunden</h2>
      {missing.length === 0 ? (
        <p className="cx-note">Alle Themen, die die meisten Shop-AGB enthalten, wurden gefunden.</p>
      ) : (
        <ul className="cx-list cx-missing">
          {missing.map((m) =>
            // A clause the model gives this topic below 50% does not count as found, but
            // "keine Klausel" would contradict "Zuerst lesen", which counts it: say what it is.
            m.unsure_match_clause_id !== null ? (
              <li key={m.topic}>
                {m.label}: Nur unsichere Zuordnung gefunden.{" "}
                <button
                  type="button"
                  className="cx-link"
                  onClick={() => onJump(m.unsure_match_clause_id!)}
                  aria-label={`${m.label}: zur unsicheren Klausel`}
                >
                  Zur Klausel
                </button>
              </li>
            ) : (
              <li key={m.topic}>{m.label}: keine Klausel gefunden.</li>
            ),
          )}
        </ul>
      )}
      <p className="cx-note">
        Themen, die die meisten Shop-AGB enthalten. Eine Checkliste, keine Rechtsberatung: Eine
        Klausel kann vorhanden sein und trotzdem übersehen werden.
      </p>
    </section>
  );
}

interface ClauseCardProps {
  clause: Clause;
  total: number;
  group: TopicGroup | undefined;
  label: (topic: string) => string;
  threshold: number;
  selected: boolean;
  onToggle: () => void;
}

function ClauseCard({ clause: c, total, group, label, threshold, selected, onToggle }: ClauseCardProps) {
  const detailsId = `clause-${c.id}-details`;
  const no = clauseNumber(c.id, total);
  // The card is content, not a button: as a button, screen readers read the whole clause
  // as its name. The "Details" button toggles; a click on the text toggles too, except
  // when the click ends a text selection (copying a sentence must not open details).
  const onBodyClick = () => {
    if (window.getSelection()?.toString()) return;
    onToggle();
  };
  return (
    <article
      id={`clause-${c.id}`}
      data-clause-id={c.id}
      className="cx-clause"
      data-selected={selected}
      aria-labelledby={`clause-${c.id}-title`}
      // Focus target of the jump links and the map; not in the tab order itself.
      tabIndex={-1}
    >
      <header className="cx-clause-head">
        <div className="cx-clause-title">
          {/* The clause's position in this document, not the AGB's own § number. */}
          <span className="cx-mono cx-muted" title={`Klausel ${c.id + 1} von ${total}`}>
            {no}
          </span>
          <h3 id={`clause-${c.id}-title`}>
            <span className="cx-sr-only">Klausel {c.id + 1}: </span>
            {c.title || <span className="cx-muted">Ohne Überschrift</span>}
          </h3>
        </div>
        <div className="cx-clause-tags">
          {c.unsure && (
            <span
              className="cx-unsure cx-mono"
              title={`Das Modell gibt diesem Thema weniger als ${percent(threshold)}`}
            >
              <HatchIcon />
              unsicher · evtl. {label(c.topic_2)}
            </span>
          )}
          <span className="cx-badge">
            <span className="cx-swatch" style={{ background: topicColor(c.group) }} aria-hidden="true" />
            <span className="cx-sr-only">Thema: </span>
            {label(c.topic)}
          </span>
          <button
            type="button"
            className="cx-details-toggle"
            onClick={onToggle}
            aria-expanded={selected}
            aria-controls={detailsId}
          >
            Details
          </button>
        </div>
      </header>
      <p className="cx-clause-text" onClick={onBodyClick}>
        {c.text}
      </p>
      <div id={detailsId} className="cx-details" hidden={!selected}>
        <p>
          <strong>Thema:</strong> {label(c.topic)} <span className="cx-mono">{percent(c.confidence)}</span>
          {" · "}
          <strong>Gruppe:</strong> {group?.name ?? c.group}
          {" · "}
          <strong>Zweitbestes Thema:</strong> {label(c.topic_2)}{" "}
          <span className="cx-mono">{percent(c.confidence_2)}</span>.
          {c.unsure && " Das Modell ist unsicher: Lesen Sie diese Klausel selbst."}
        </p>
      </div>
    </article>
  );
}
