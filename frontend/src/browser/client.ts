// The page's side of the in-browser model: a small state machine around the model worker.
//
// States, as the start screen shows them (ModelPanel.tsx):
//   checking    -> asking the worker whether a complete model is stored (cache only)
//   absent      -> not stored: notice + "Modell herunterladen (ca. 110 MB)" button
//   downloading -> after the click: progress bar (bytes from export.json)
//   loading     -> stored: starting it from the cache, no network
//   ready       -> "Modell geladen"; upload and text field are enabled
//   error       -> German message; the same button tries again
//   unsupported -> the browser lacks Web Workers, WebAssembly or the Cache API
//
// The only way into "downloading" is download(), which the UI calls from the button's click
// handler. init() never downloads: if nothing is stored it stops at "absent". client.test.ts
// checks this with a fake worker.
import type { BrowserClassifier } from "../core/analyse";
import { checkTables } from "../core/topics";
import type { ModelInfo, Request, RequestType, Response, StoredStatus } from "./protocol";
import { createModelWorker } from "./runtime";

export type ModelState =
  | { kind: "checking" }
  | { kind: "absent" }
  | { kind: "downloading"; loaded: number; total: number }
  | { kind: "loading" }
  | { kind: "ready"; info: ModelInfo; bytes: number }
  | { kind: "error"; message: string }
  | { kind: "unsupported"; message: string };

/** What the client needs from a Worker (a fake in the tests). */
export interface WorkerLike {
  postMessage(msg: Request): void;
  onmessage: ((ev: MessageEvent<Response>) => void) | null;
  onerror?: ((ev: ErrorEvent) => void) | null;
}

type Pending = { resolve: (v: unknown) => void; reject: (e: Error) => void };

/** The model worker's error, with its German message. */
export class WorkerError extends Error {
  constructor(
    message: string,
    public code: string,
  ) {
    super(message);
    this.name = "WorkerError";
  }
}

const GENERIC_ERROR = "Das Modell konnte nicht geladen werden.";

export function browserSupport(g: typeof globalThis = globalThis): string | null {
  if (typeof g.Worker === "undefined" || typeof g.WebAssembly === "undefined") {
    return "Dieser Browser kann das Modell nicht ausführen (Web Worker und WebAssembly werden benötigt). Verwenden Sie einen aktuellen Browser oder die Desktop-App.";
  }
  if (typeof g.caches === "undefined") {
    return "Dieser Browser erlaubt keinen Speicher für das Modell (Cache Storage). In privaten Fenstern ist er oft gesperrt; verwenden Sie ein normales Fenster oder die Desktop-App.";
  }
  return null;
}

export class BrowserModel {
  private state: ModelState = { kind: "checking" };
  private listeners = new Set<() => void>();
  private worker: WorkerLike | null = null;
  private nextId = 1;
  private pending = new Map<number, Pending>();
  private started = false;

  constructor(
    private createWorker: () => WorkerLike,
    private unsupported: string | null = browserSupport(),
  ) {}

  getState = (): ModelState => this.state;

  subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  private set(s: ModelState) {
    this.state = s;
    for (const fn of this.listeners) fn();
  }

  private call<T>(type: RequestType, extra: object = {}): Promise<T> {
    if (!this.worker) {
      const w = this.createWorker();
      w.onmessage = (ev) => this.onMessage(ev.data);
      w.onerror = () => {
        // A crashed worker (e.g. out of memory while starting the runtime) answers nothing:
        // fail every waiting call instead of leaving the UI spinning.
        for (const p of this.pending.values()) p.reject(new WorkerError(GENERIC_ERROR, "other"));
        this.pending.clear();
        this.worker = null;
      };
      this.worker = w;
    }
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
      this.worker!.postMessage({ id, type, ...extra } as Request);
    });
  }

  private onMessage(msg: Response) {
    if (msg.type === "progress") {
      if (this.state.kind === "downloading") this.set({ kind: "downloading", loaded: msg.loaded, total: msg.total });
      return;
    }
    const p = this.pending.get(msg.id);
    if (!p) return;
    this.pending.delete(msg.id);
    if (msg.type === "result") p.resolve(msg.value);
    else p.reject(new WorkerError(msg.message, msg.code));
  }

  private ready(info: ModelInfo, bytes: number) {
    // A model with other topics than the UI's tables must not run (topics.check_tables).
    checkTables(info.labels);
    this.set({ kind: "ready", info, bytes });
  }

  /** On page load: use a stored model, else wait for the click. Never downloads. */
  async init(): Promise<void> {
    if (this.started) return;
    this.started = true;
    if (this.unsupported) {
      this.set({ kind: "unsupported", message: this.unsupported });
      return;
    }
    try {
      const status = await this.call<StoredStatus>("status");
      if (!status.stored) {
        this.set({ kind: "absent" });
        return;
      }
      this.set({ kind: "loading" });
      this.ready(await this.call<ModelInfo>("load"), status.bytes);
    } catch (e) {
      this.set({ kind: "error", message: messageOf(e) });
    }
  }

  /** The button: download from Hugging Face, store, start. Also the retry after an error. */
  async download(): Promise<void> {
    if (this.unsupported || this.state.kind === "downloading" || this.state.kind === "loading") return;
    this.set({ kind: "downloading", loaded: 0, total: 0 });
    try {
      const info = await this.call<ModelInfo>("download");
      const status = await this.call<StoredStatus>("status");
      this.ready(info, status.bytes);
    } catch (e) {
      this.set({ kind: "error", message: messageOf(e) });
    }
  }

  /** "Modell aus dem Browser entfernen": delete the stored files; back to the button. */
  async remove(): Promise<void> {
    try {
      await this.call("remove");
      this.set({ kind: "absent" });
    } catch (e) {
      this.set({ kind: "error", message: messageOf(e) });
    }
  }

  /** The classifier for analyseText; only valid in the "ready" state. */
  classifier(): BrowserClassifier {
    if (this.state.kind !== "ready") throw new WorkerError("Das Modell ist noch nicht geladen.", "missing");
    const { info } = this.state;
    return {
      name: info.name,
      device: info.device,
      labels: info.labels,
      predictProba: (texts) => this.call<number[][]>("classify", { texts }),
    };
  }
}

function messageOf(e: unknown): string {
  if (e instanceof WorkerError) return e.message;
  if (e instanceof Error && e.message.startsWith("topic groups")) {
    return "Das geladene Modell passt nicht zu dieser Version der App (andere Themen).";
  }
  return GENERIC_ERROR;
}

let shared: BrowserModel | null = null;

/** The one BrowserModel of the page, with the real worker (created on first use). */
export function browserModel(): BrowserModel {
  if (!shared) {
    shared = new BrowserModel(createModelWorker);
  }
  return shared;
}
