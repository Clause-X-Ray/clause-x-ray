// Messages between the page (client.ts) and the model worker (model.worker.ts).
// Every request carries an id; the worker answers it with one "result" or "error" message.
// "progress" messages have no id: only one download runs at a time.

export type Request =
  | { id: number; type: "status" }
  | { id: number; type: "download" }
  | { id: number; type: "load" }
  | { id: number; type: "classify"; texts: string[] }
  | { id: number; type: "remove" };

export type RequestType = Request["type"];

export type Response =
  | { type: "result"; id: number; value: unknown }
  | { type: "error"; id: number; message: string; code: string }
  | { type: "progress"; loaded: number; total: number };

export interface ModelInfo {
  name: string;
  device: string;
  labels: string[];
}

export interface StoredStatus {
  stored: boolean;
  bytes: number;
  loaded: ModelInfo | null;
}
