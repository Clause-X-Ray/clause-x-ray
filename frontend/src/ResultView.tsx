// Result screen: overview on the left (Read first, All topics, Not found), the document on
// the right. The document stays in front: the overview only helps to get to the right
// paragraph faster. All groups, labels and the completeness list come from the API.
import {
  Anchor,
  Badge,
  Button,
  Divider,
  Grid,
  Group,
  List,
  NavLink,
  Paper,
  Stack,
  Text,
  Title,
} from "@mantine/core";
import { useEffect, useMemo, useState } from "react";

import { percent, type Clause, type ClassifyResult, type Group as TopicGroup } from "./api";

interface Props {
  result: ClassifyResult;
  onNew: () => void;
}

export function ResultView({ result, onNew }: Props) {
  // Group id the document is filtered to, or null for the whole document.
  const [filter, setFilter] = useState<string | null>(null);
  // Clause whose details are open (also the one a "Read first" link jumped to).
  const [selected, setSelected] = useState<number | null>(null);
  // Scroll target, applied after the next render so a cleared filter has shown the clause.
  const [scrollTo, setScrollTo] = useState<number | null>(null);

  const groupsById = useMemo(
    () => Object.fromEntries(result.groups.map((g) => [g.id, g])),
    [result.groups],
  );
  const shown = filter ? result.clauses.filter((c) => c.group === filter) : result.clauses;

  useEffect(() => {
    if (scrollTo === null) return;
    const card = document.getElementById(`clause-${scrollTo}`);
    card?.scrollIntoView({ block: "start" });
    // Move focus too: otherwise keyboard and screen reader users stay at the link in the
    // overview, and the next Tab goes on from there. preventScroll keeps the position the
    // scroll above set (focus would scroll the card only into view, e.g. under the header).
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
    window.scrollTo({ top: 0 });
  };

  const label = (topic: string) => result.topic_labels[topic] ?? topic;

  return (
    <Grid gap="xl" mt="md">
      <Grid.Col span={{ base: 12, md: 4 }}>
        <Stack className="overview" gap="lg">
          <ReadFirst groups={result.groups} onJump={jumpTo} />
          <AllTopics
            groups={result.groups}
            total={result.clauses.length}
            active={filter}
            onFilter={applyFilter}
          />
          <NotFound missing={result.missing_topics} onJump={jumpTo} />
        </Stack>
      </Grid.Col>

      <Grid.Col span={{ base: 12, md: 8 }}>
        <Stack gap="sm">
          <Group justify="space-between" align="center">
            <Text size="sm" c="dimmed">
              {result.stats.clauses} clauses, {result.stats.unsure} unsure, classified in{" "}
              {result.stats.seconds.toFixed(1)} s by {result.model.name}, processed on this
              computer
            </Text>
            <Button variant="default" size="xs" onClick={onNew}>
              New document
            </Button>
          </Group>

          {filter && (
            <Group gap="xs">
              <Text size="sm">
                Showing {shown.length} of {result.clauses.length} clauses:{" "}
                <b>{groupsById[filter]?.name}</b>.
              </Text>
              <Anchor component="button" size="sm" onClick={() => applyFilter(null)}>
                Show the whole document
              </Anchor>
            </Group>
          )}

          {shown.map((c) => (
            <ClauseCard
              key={c.id}
              clause={c}
              group={groupsById[c.group]}
              label={label}
              threshold={result.unsure_threshold}
              selected={selected === c.id}
              onToggle={() => setSelected(selected === c.id ? null : c.id)}
            />
          ))}
        </Stack>
      </Grid.Col>
    </Grid>
  );
}

// "1 clause", "3 clauses", and "unsure" when every clause of the group is below the
// threshold, so it matches the "Not found" list, which does not count unsure clauses.
function countLabel(g: TopicGroup): string {
  const n = `${g.count} ${g.count === 1 ? "clause" : "clauses"}`;
  if (g.count === 0 || g.unsure_count < g.count) return n;
  return g.count === 1 ? `${n}, unsure` : `${n}, all unsure`;
}

function ReadFirst({ groups, onJump }: { groups: TopicGroup[]; onJump: (id: number) => void }) {
  return (
    <section>
      <Title order={2} size="h4" mb="xs">
        Read first
      </Title>
      <Stack gap={6}>
        {groups
          .filter((g) => g.read_first)
          .map((g) => (
            <Group key={g.id} justify="space-between" wrap="nowrap">
              <Text size="sm">
                {g.name}{" "}
                <Text span c="dimmed" size="sm">
                  ({countLabel(g)})
                </Text>
              </Text>
              {g.first_clause_id !== null ? (
                <Anchor component="button" size="sm" onClick={() => onJump(g.first_clause_id!)}>
                  Go to first clause
                </Anchor>
              ) : (
                <Text size="sm" c="dimmed">
                  none found
                </Text>
              )}
            </Group>
          ))}
      </Stack>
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
      <Title order={2} size="h4" mb="xs">
        All topics
      </Title>
      {/* NavLink renders an <a> without href, which is not in the tab order: render real
          buttons, and say which filter is on with aria-pressed. */}
      <NavLink
        component="button"
        type="button"
        label="Whole document"
        rightSection={<Text size="sm">{total}</Text>}
        active={active === null}
        aria-pressed={active === null}
        onClick={() => onFilter(null)}
        variant="light"
      />
      {groups.map((g) => (
        <NavLink
          component="button"
          type="button"
          key={g.id}
          aria-pressed={active === g.id}
          label={g.name}
          rightSection={<Text size="sm">{g.count}</Text>}
          active={active === g.id}
          disabled={g.count === 0}
          onClick={() => onFilter(g.id)}
          variant="light"
        />
      ))}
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
      <Title order={2} size="h4" mb="xs">
        Not found
      </Title>
      {missing.length === 0 ? (
        <Text size="sm">Every topic most shop AGB contain was found.</Text>
      ) : (
        <List size="sm" spacing={4}>
          {missing.map((m) =>
            // A clause the model gives this topic below 50% does not count as found, but
            // "no clause found" would contradict "Read first", which counts it: say what it is.
            m.unsure_match_clause_id !== null ? (
              <List.Item key={m.topic}>
                Only an unsure match for {m.label.toLowerCase()} found.{" "}
                <Anchor component="button" size="sm" onClick={() => onJump(m.unsure_match_clause_id!)}>
                  Go to clause
                </Anchor>
              </List.Item>
            ) : (
              <List.Item key={m.topic}>No clause about {m.label.toLowerCase()} found.</List.Item>
            ),
          )}
        </List>
      )}
      <Text size="xs" c="dimmed" mt="xs">
        Topics that most shop AGB contain. A checklist, not legal advice: a clause may exist
        and still be missed by the model.
      </Text>
    </section>
  );
}

interface ClauseCardProps {
  clause: Clause;
  group: TopicGroup | undefined;
  label: (topic: string) => string;
  threshold: number;
  selected: boolean;
  onToggle: () => void;
}

function ClauseCard({ clause: c, group, label, threshold, selected, onToggle }: ClauseCardProps) {
  const detailsId = `clause-${c.id}-details`;
  // The card is content, not a button: as a button, screen readers read the whole clause
  // as its name. The "Details" button toggles; a click on the text toggles too, except
  // when the click ends a text selection (copying a sentence must not open details).
  const onBodyClick = () => {
    if (window.getSelection()?.toString()) return;
    onToggle();
  };
  return (
    <Paper
      id={`clause-${c.id}`}
      className="clause"
      data-selected={selected}
      withBorder
      p="md"
      // Focus target of the "Go to" links; not in the tab order itself.
      tabIndex={-1}
    >
      <Group justify="space-between" align="flex-start" wrap="nowrap" gap="sm" mb={6}>
        <Text fw={600} size="sm">
          {c.title || <Text span c="dimmed" size="sm">No heading</Text>}
        </Text>
        <Group gap={6} wrap="nowrap">
          {c.unsure && (
            <Text size="xs" c="dimmed" title={`The model gives this topic less than ${percent(threshold)}`}>
              unsure, maybe {label(c.topic_2)}
            </Text>
          )}
          {/* Read-first groups in the primary color, the rest gray: color carries priority only. */}
          <Badge variant="light" color={group?.read_first ? "blue" : "gray"}>
            {label(c.topic)}
          </Badge>
          <Button
            variant="subtle"
            color="gray"
            size="compact-xs"
            onClick={onToggle}
            aria-expanded={selected}
            aria-controls={detailsId}
          >
            Details
          </Button>
        </Group>
      </Group>
      <Text className="clause-text" size="sm" onClick={onBodyClick}>
        {c.text}
      </Text>
      <div id={detailsId} hidden={!selected}>
        <Divider my="sm" />
        <Text size="xs" c="dimmed">
          Topic: {label(c.topic)} ({percent(c.confidence)}), group: {group?.name ?? c.group}.
          Runner-up: {label(c.topic_2)} ({percent(c.confidence_2)}).
          {c.unsure && " The model is unsure: read this clause yourself to decide."}
        </Text>
      </div>
    </Paper>
  );
}
