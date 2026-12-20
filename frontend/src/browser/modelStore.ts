// Download, verify, store and remove the model files in the browser's Cache Storage.
//
// Where this fits: the model worker (model.worker.ts) calls these functions on behalf of the
// UI's model panel. The rule this module enforces: nothing is requested from Hugging Face
// until the user clicks "Modell herunterladen". `isStored` and `loadStored` only read the
// local cache (and never create it), `download` is the one function that uses the network,
// and it only runs on that click. modelStore.test.ts checks this with a fetch that fails
// the test when called.
//
// Why our own cache instead of a library's: transformers.js and similar loaders fetch on
// first use and cache on their own terms. Here the download must wait for an explicit click,
// show its progress, survive a page reload and be removable by the user ("Modell aus dem
// Browser entfernen"), so the few files are handled directly with the Cache API.
//
// Integrity: export.json (written by `clause-xray export-onnx`) lists every file's size and
// SHA-256. Each downloaded file is checked against it before it is stored, so a truncated
// or altered download is rejected instead of being cached forever.
import {
  MANIFEST_FILE,
  MODEL_FILE,
  OPTIONAL_FILES,
  REQUIRED_FILES,
  modelFileUrl,
} from "./config";

export const CACHE_NAME = "clause-xray-model";

export interface Manifest {
  source_model?: string;
  max_length?: number;
  files: Record<string, { bytes: number; sha256: string }>;
}

export interface ModelFiles {
  manifest: Manifest;
  config: { id2label: Record<string, string>; pad_token_id?: number | null; _clause_xray_source?: string };
  tokenizer: object;
  tokenizerConfig: object;
  model: ArrayBuffer;
}

export interface StoreDeps {
  caches: CacheStorage;
  fetch: typeof fetch;
  // Repo and revision decide the URLs, which are the cache keys: another revision is
  // another model, downloaded anew.
  url?: (name: string) => string;
}

/** Errors with a German message for the user, and a code the UI can branch on. */
export class ModelError extends Error {
  constructor(
    message: string,
    public code: "offline" | "http" | "integrity" | "storage" | "memory" | "missing" | "other",
  ) {
    super(message);
    this.name = "ModelError";
  }
}

export interface Progress {
  loaded: number;
  total: number;
}

const urlOf = (deps: StoreDeps, name: string) => (deps.url ?? modelFileUrl)(name);

/** Files to fetch for this manifest: the required ones and the optional ones it lists. */
export function filesFor(manifest: Manifest): string[] {
  return [...REQUIRED_FILES, ...OPTIONAL_FILES.filter((f) => f in manifest.files)];
}

/** True if a complete download is in the cache. Cache only: never touches the network. */
export async function isStored(deps: StoreDeps): Promise<boolean> {
  // caches.has first: caches.open would create an empty cache as a side effect.
  if (!(await deps.caches.has(CACHE_NAME))) return false;
  const cache = await deps.caches.open(CACHE_NAME);
  const manifest = await cache.match(urlOf(deps, MANIFEST_FILE));
  if (!manifest) return false;
  const m = (await manifest.json()) as Manifest;
  for (const f of filesFor(m)) if (!(await cache.match(urlOf(deps, f)))) return false;
  return true;
}

/** Bytes of the stored model files, or 0 (for "Modell geladen, 110 MB"). Cache only. */
export async function storedBytes(deps: StoreDeps): Promise<number> {
  if (!(await deps.caches.has(CACHE_NAME))) return 0;
  const cache = await deps.caches.open(CACHE_NAME);
  const r = await cache.match(urlOf(deps, MANIFEST_FILE));
  if (!r) return 0;
  const m = (await r.json()) as Manifest;
  return filesFor(m).reduce((sum, f) => sum + (m.files[f]?.bytes ?? 0), 0);
}

function parseFiles(manifest: Manifest, parts: Record<string, ArrayBuffer>): ModelFiles {
  const json = (name: string) => JSON.parse(new TextDecoder().decode(parts[name]));
  return {
    manifest,
    config: json("config.json"),
    tokenizer: json("tokenizer.json"),
    tokenizerConfig: parts["tokenizer_config.json"] ? json("tokenizer_config.json") : {},
    model: parts[MODEL_FILE],
  };
}

/** The stored model files. Cache only; throws ModelError("missing") if incomplete. */
export async function loadStored(deps: StoreDeps): Promise<ModelFiles> {
  if (!(await deps.caches.has(CACHE_NAME))) throw missing();
  const cache = await deps.caches.open(CACHE_NAME);
  const r = await cache.match(urlOf(deps, MANIFEST_FILE));
  if (!r) throw missing();
  const manifest = (await r.json()) as Manifest;
  const parts: Record<string, ArrayBuffer> = {};
  for (const f of filesFor(manifest)) {
    const hit = await cache.match(urlOf(deps, f));
    if (!hit) throw missing();
    parts[f] = await hit.arrayBuffer();
  }
  return parseFiles(manifest, parts);
}

function missing(): ModelError {
  return new ModelError("Das Modell ist nicht (vollständig) im Browser gespeichert.", "missing");
}

async function sha256Hex(data: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

/** fetch() with German errors: offline / blocked and HTTP errors. */
async function get(deps: StoreDeps, name: string): Promise<Response> {
  let r: Response;
  try {
    // "no-store": the browser's HTTP cache would keep a second 110 MB copy; the Cache API
    // copy below is the one that counts. No credentials: the Hub needs no login for a
    // public model, and none of the user's cookies should go along.
    r = await deps.fetch(urlOf(deps, name), { cache: "no-store", credentials: "omit" });
  } catch {
    throw new ModelError(
      "Das Modell konnte nicht von Hugging Face geladen werden. Sind Sie mit dem Internet " +
        "verbunden? Ein Werbe- oder Inhaltsblocker kann die Verbindung ebenfalls verhindern.",
      "offline",
    );
  }
  if (!r.ok) {
    throw new ModelError(
      `Hugging Face hat die Modelldatei ${name} nicht geliefert (Status ${r.status}). ` +
        "Versuchen Sie es später erneut.",
      "http",
    );
  }
  return r;
}

/** Read a response body completely, reporting each chunk's size. */
async function readAll(r: Response, onChunk: (n: number) => void): Promise<ArrayBuffer> {
  if (!r.body) {
    const buf = await r.arrayBuffer();
    onChunk(buf.byteLength);
    return buf;
  }
  const reader = r.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.byteLength;
    onChunk(value.byteLength);
  }
  const out = new Uint8Array(size);
  let pos = 0;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.byteLength;
  }
  return out.buffer;
}

function isQuotaError(e: unknown): boolean {
  return e instanceof DOMException && (e.name === "QuotaExceededError" || e.code === 22);
}

/**
 * Download the model files from the Hub, check them against export.json and store them.
 * The only function here that uses the network; the UI calls it on the user's click.
 * `onProgress` gets the bytes loaded so far and the total from the manifest.
 */
export async function download(deps: StoreDeps, onProgress: (p: Progress) => void): Promise<ModelFiles> {
  const manifestBuf = await readAll(await get(deps, MANIFEST_FILE), () => {});
  let manifest: Manifest;
  try {
    manifest = JSON.parse(new TextDecoder().decode(manifestBuf)) as Manifest;
    if (!manifest.files) throw new Error("no files");
  } catch {
    throw new ModelError("Die Modellbeschreibung (export.json) auf Hugging Face ist ungültig.", "integrity");
  }
  const names = filesFor(manifest);
  const total = names.reduce((s, f) => s + (manifest.files[f]?.bytes ?? 0), 0);
  let loaded = 0;
  onProgress({ loaded, total });

  const parts: Record<string, ArrayBuffer> = {};
  for (const name of names) {
    const buf = await readAll(await get(deps, name), (n) => {
      loaded += n;
      onProgress({ loaded, total });
    });
    const expected = manifest.files[name];
    if (expected && (buf.byteLength !== expected.bytes || (await sha256Hex(buf)) !== expected.sha256)) {
      throw new ModelError(
        `Die Modelldatei ${name} ist unvollständig oder beschädigt angekommen. Bitte laden Sie ` +
          "das Modell erneut herunter.",
        "integrity",
      );
    }
    parts[name] = buf;
  }

  try {
    // Start from an empty cache: an older revision's files would otherwise stay as dead weight.
    await deps.caches.delete(CACHE_NAME);
    const cache = await deps.caches.open(CACHE_NAME);
    for (const name of names) await cache.put(urlOf(deps, name), new Response(parts[name]));
    // The manifest last: its presence marks a complete download (see isStored).
    await cache.put(urlOf(deps, MANIFEST_FILE), new Response(manifestBuf));
  } catch (e) {
    await deps.caches.delete(CACHE_NAME).catch(() => {});
    if (isQuotaError(e)) {
      throw new ModelError(
        "Der Browser hat nicht genug Speicherplatz für das Modell freigegeben. Geben Sie " +
          "Speicherplatz frei oder verwenden Sie ein normales (nicht privates) Fenster.",
        "storage",
      );
    }
    throw new ModelError(
      "Das Modell konnte nicht im Browser gespeichert werden. In privaten Fenstern ist der " +
        "Speicher oft gesperrt.",
      "storage",
    );
  }
  return parseFiles(manifest, parts);
}

/** Remove the stored model ("Modell aus dem Browser entfernen"). Cache only. */
export async function remove(deps: StoreDeps): Promise<void> {
  await deps.caches.delete(CACHE_NAME);
}
