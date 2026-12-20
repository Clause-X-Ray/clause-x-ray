// The model, in a Web Worker: storage, loading and inference off the main thread, so the
// page stays responsive while 110 MB are downloaded and checked and while a document with
// a few hundred clauses is classified.
//
// Messages (protocol.ts): "status" (is a complete model stored? cache only), "download"
// (on the user's click: fetch, verify, store, load), "load" (from the cache only),
// "classify" (texts -> probabilities) and "remove". Progress of a download is posted as
// "progress" messages. Nothing here touches the network except "download".
//
// Why onnxruntime-web plus @huggingface/tokenizers, not transformers.js: transformers.js
// would bring the same two pieces plus its own loader, which fetches model files on first
// use and caches them on its own terms. This app must not contact Hugging Face before an
// explicit click, must show the download's progress, check it against export.json and let
// the user delete it again; with the runtime and the tokenizer used directly, the few files
// are handled by modelStore.ts, and the inference loop is a line-by-line match of the
// Python OnnxClassifier (encode.ts). onnxruntime-web is the browser build of the same
// runtime the desktop app uses for the same model file.
import { Tokenizer } from "@huggingface/tokenizers";
import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";

import { BATCH_SIZE, MAX_LENGTH } from "./config";
import { predictProba, type Batch } from "./encode";
import { ModelError, download, isStored, loadStored, remove, storedBytes, type ModelFiles } from "./modelStore";
import type { Request, Response, ModelInfo } from "./protocol";

// The runtime's wasm binary is served by this site (bundled by Vite), never from a CDN: the
// Content-Security-Policy allows scripts and wasm from this origin only.
ort.env.wasm.wasmPaths = { wasm: wasmUrl };
// One thread: several threads need SharedArrayBuffer, i.e. a cross-origin-isolated page
// (COOP/COEP headers), which would also apply to the model download from the Hub. One thread
// is slower but works everywhere; docs/deploy-vercel.md lists this as a possible speed-up.
ort.env.wasm.numThreads = 1;
// No telemetry or logging beyond errors.
ort.env.logLevel = "error";

interface Loaded {
  session: ort.InferenceSession;
  tokenizer: Tokenizer;
  labels: string[];
  padId: number;
  info: ModelInfo;
}

let loaded: Loaded | null = null;
const deps = { caches: self.caches, fetch: self.fetch.bind(self) };

function post(msg: Response) {
  (self as unknown as Worker).postMessage(msg);
}

async function build(files: ModelFiles): Promise<Loaded> {
  const id2label = files.config.id2label;
  const labels = Array.from({ length: Object.keys(id2label).length }, (_, i) => id2label[String(i)]);
  let session: ort.InferenceSession;
  try {
    session = await ort.InferenceSession.create(new Uint8Array(files.model), {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  } catch (e) {
    throw memoryOr(e, "Das Modell konnte im Browser nicht gestartet werden.");
  }
  const source = files.config._clause_xray_source || files.manifest.source_model || "Modell";
  return {
    session,
    tokenizer: new Tokenizer(files.tokenizer, files.tokenizerConfig),
    labels,
    padId: Number(files.config.pad_token_id ?? 0) || 0,
    info: { name: `${source} (ONNX int8)`, device: "Browser", labels },
  };
}

function memoryOr(e: unknown, fallback: string): ModelError {
  const text = String((e as Error)?.message ?? e);
  if (e instanceof RangeError || /out of memory|memory access|allocation/i.test(text)) {
    return new ModelError(
      "Dem Browser fehlt der Arbeitsspeicher für das Modell. Schließen Sie andere Tabs oder " +
        "verwenden Sie die Desktop-App.",
      "memory",
    );
  }
  return new ModelError(fallback, "other");
}

async function classify(texts: string[]): Promise<number[][]> {
  if (!loaded) throw new ModelError("Das Modell ist noch nicht geladen.", "missing");
  const { session, tokenizer, labels, padId } = loaded;
  const inputs = new Set(session.inputNames);
  const run = async (b: Batch) => {
    const feeds: Record<string, ort.Tensor> = {
      input_ids: new ort.Tensor("int64", b.inputIds, b.shape),
      attention_mask: new ort.Tensor("int64", b.attentionMask, b.shape),
      token_type_ids: new ort.Tensor("int64", b.tokenTypeIds, b.shape),
    };
    for (const k of Object.keys(feeds)) if (!inputs.has(k)) delete feeds[k];
    const out = await session.run(feeds);
    return out.logits.data as Float32Array;
  };
  try {
    return await predictProba(texts, tokenizer, run, {
      nLabels: labels.length,
      padId,
      maxLength: MAX_LENGTH,
      batchSize: BATCH_SIZE,
    });
  } catch (e) {
    throw memoryOr(e, "Bei der Auswertung im Browser ist ein Fehler aufgetreten.");
  }
}

async function handle(req: Request): Promise<unknown> {
  switch (req.type) {
    case "status":
      return { stored: await isStored(deps), bytes: await storedBytes(deps), loaded: loaded?.info ?? null };
    case "download": {
      const files = await download(deps, (p) => post({ type: "progress", ...p }));
      loaded = await build(files);
      return loaded.info;
    }
    case "load":
      if (!loaded) loaded = await build(await loadStored(deps));
      return loaded.info;
    case "classify":
      return classify(req.texts);
    case "remove":
      await loaded?.session.release().catch(() => {});
      loaded = null;
      await remove(deps);
      return null;
  }
}

self.onmessage = async (ev: MessageEvent<Request>) => {
  const req = ev.data;
  try {
    post({ type: "result", id: req.id, value: await handle(req) });
  } catch (e) {
    const err = e instanceof ModelError ? e : memoryOr(e, "Im Modell-Worker ist ein Fehler aufgetreten.");
    // Only the message and a code cross the boundary: no document text is in either.
    post({ type: "error", id: req.id, message: err.message, code: err.code });
  }
};
