// The heavy parts of the browser build, in one module: the model worker (onnxruntime-web's
// 15 MB wasm, the tokenizer) and pdf.js. Only the browser build includes them: for the
// server builds vite.config.ts resolves "./runtime" to runtime.server.ts instead, so the
// FastAPI image and the desktop app do not ship 17 MB of assets they never load.
import type { WorkerLike } from "./client";
import type { PdfJsLike } from "./pdf";

export function createModelWorker(): WorkerLike {
  return new Worker(new URL("./model.worker.ts", import.meta.url), { type: "module" }) as unknown as WorkerLike;
}

/** pdf.js with its worker from this site; loaded on the first PDF. */
export async function loadPdfJs(): Promise<PdfJsLike> {
  const [pdfjs, worker] = await Promise.all([
    import("pdfjs-dist"),
    import("pdfjs-dist/build/pdf.worker.min.mjs?url"),
  ]);
  pdfjs.GlobalWorkerOptions.workerSrc = worker.default;
  return pdfjs as unknown as PdfJsLike;
}
