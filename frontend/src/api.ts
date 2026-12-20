// Types and calls for the local API (src/clause_xray/app/server.py).
// The topic groups, labels and the completeness list come from the API with every result:
// they are defined once in the backend (app/topics.py), never repeated here.

export interface Clause {
  id: number;
  title: string;
  text: string;
  topic: string;
  group: string;
  confidence: number;
  topic_2: string;
  confidence_2: number;
  unsure: boolean;
}

export interface Group {
  id: string;
  name: string;
  topics: string[];
  read_first: boolean;
  count: number;
  // Clauses of this group below the unsure threshold (all of them when equal to count).
  unsure_count: number;
  first_clause_id: number | null;
}

export interface MissingTopic {
  topic: string;
  label: string;
  group: string;
  // First clause predicted as this topic, but below the unsure threshold; null if none.
  unsure_match_clause_id: number | null;
}

export interface ClassifyResult {
  clauses: Clause[];
  groups: Group[];
  missing_topics: MissingTopic[];
  expected_topics: string[];
  topic_labels: Record<string, string>;
  unsure_threshold: number;
  stats: { clauses: number; unsure: number; characters: number; seconds: number };
  model: { name: string; device: string };
}

export interface Health {
  status: string;
  model: string;
  loaded: boolean;
  device: string;
  version: string;
  limits: { max_characters: number; max_upload_bytes: number };
}

// The API answers errors with {"detail": "..."}; the message is written for the user.
async function parse<T>(resp: Response): Promise<T> {
  if (resp.ok) return (await resp.json()) as T;
  let message = `The server answered with status ${resp.status}.`;
  try {
    const body = await resp.json();
    if (typeof body?.detail === "string") message = body.detail;
  } catch {
    // Not JSON (e.g. the server is not running behind the dev proxy): keep the status text.
  }
  throw new Error(message);
}

export async function classifyText(text: string): Promise<ClassifyResult> {
  const resp = await fetch("/api/classify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  return parse<ClassifyResult>(resp);
}

export async function classifyFile(file: File): Promise<ClassifyResult> {
  const form = new FormData();
  form.append("file", file);
  const resp = await fetch("/api/classify", { method: "POST", body: form });
  return parse<ClassifyResult>(resp);
}

export async function fetchHealth(): Promise<Health> {
  return parse<Health>(await fetch("/api/health"));
}

export function percent(p: number): string {
  return `${Math.round(p * 100)}%`;
}
