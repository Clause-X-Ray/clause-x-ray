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
  // German message when the text is probably not German (the model only knows German AGB);
  // null otherwise. The result is still complete: the warning is shown above it.
  language_warning: string | null;
  // Set when many clauses are unsure (share 0-1): the document probably is not AGB of an
  // online shop selling goods (analyse.scope_warning). null otherwise.
  scope_warning: { unsure_share: number } | null;
}

export interface Health {
  status: string;
  model: string;
  loaded: boolean;
  device: string;
  version: string;
  // Where the app runs; decides the privacy statement (privacy.tsx). Optional: an older
  // backend does not send it, and then no privacy promise is shown at all.
  deployment?: string;
  // True in the desktop app (desktop.py): the header then shows no "App herunterladen" but,
  // when GitHub has a newer release, "Update auf vX" (/api/update). Missing = not desktop.
  desktop?: boolean;
  // Desktop app: whether the update check is on (installer option / settings.ini).
  update_check?: boolean;
  limits: { max_characters: number; max_upload_bytes: number };
}

// The desktop app's update check (backend: clause_xray/updates.py). "checking" only if the
// check took longer than the server waits; "failed" (offline, rate limit) shows nothing.
export interface UpdateStatus {
  status: "checking" | "current" | "available" | "failed";
  current: string;
  latest: string | null;
  url: string | null;
}

// The API answers errors with {"detail": "..."}; the message is German and written for the
// user, so it is shown as is.
async function parse<T>(resp: Response): Promise<T> {
  if (resp.ok) return (await resp.json()) as T;
  let message = `Der Server hat mit Status ${resp.status} geantwortet.`;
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

/** Desktop app only (the route does not exist elsewhere). */
export async function fetchUpdate(): Promise<UpdateStatus> {
  return parse<UpdateStatus>(await fetch("/api/update"));
}

// Numbers shown to the user follow German conventions (design system, "Numbers & Units"):
// decimal comma, a space before % and before units.

/** 0.94 -> "94 %" */
export function percent(p: number): string {
  return `${Math.round(p * 100)}\u00a0%`;
}

/** 4.236 -> "4,2 s" */
export function seconds(s: number): string {
  return `${s.toLocaleString("de-DE", { minimumFractionDigits: 1, maximumFractionDigits: 1 })}\u00a0s`;
}

/** 1 -> "1 Klausel", 3 -> "3 Klauseln" */
export function clauses(n: number): string {
  return `${n.toLocaleString("de-DE")} ${n === 1 ? "Klausel" : "Klauseln"}`;
}

/** Clause number as a measurement label: zero-padded to the width of the total (min. 2). */
export function clauseNumber(index: number, total: number): string {
  return String(index + 1).padStart(Math.max(2, String(total).length), "0");
}
