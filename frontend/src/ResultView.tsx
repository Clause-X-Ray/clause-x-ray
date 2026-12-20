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
    document.getElementById(`clause-${scrollTo}`)?.scrollIntoView({ block: "start" });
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
          <NotFound missing={result.missing_topics} />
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
                  ({g.count} {g.count === 1 ? "clause" : "clauses"})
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
      <NavLink
        label="Whole document"
        rightSection={<Text size="sm">{total}</Text>}
        active={active === null}
        onClick={() => onFilter(null)}
        variant="light"
      />
      {groups.map((g) => (
        <NavLink
          key={g.id}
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

function NotFound({ missing }: { missing: ClassifyResult["missing_topics"] }) {
  return (
    <section>
      <Title order={2} size="h4" mb="xs">
        Not found
      </Title>
      {missing.length === 0 ? (
        <Text size="sm">Every topic most shop AGB contain was found.</Text>
      ) : (
        <List size="sm" spacing={4}>
          {missing.map((m) => (
            <List.Item key={m.topic}>No clause about {m.label.toLowerCase()} found.</List.Item>
          ))}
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
  return (
    <Paper
      id={`clause-${c.id}`}
      className="clause"
      data-selected={selected}
      withBorder
      p="md"
      onClick={onToggle}
      role="button"
      tabIndex={0}
      aria-expanded={selected}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onToggle();
        }
      }}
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
        </Group>
      </Group>
      <Text className="clause-text" size="sm">
        {c.text}
      </Text>
      {selected && (
        <>
          <Divider my="sm" />
          <Text size="xs" c="dimmed">
            Topic: {label(c.topic)} ({percent(c.confidence)}), group: {group?.name ?? c.group}.
            Runner-up: {label(c.topic_2)} ({percent(c.confidence_2)}).
            {c.unsure && " The model is unsure: read this clause yourself to decide."}
          </Text>
        </>
      )}
    </Paper>
  );
}
