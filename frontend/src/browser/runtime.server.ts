// Stand-in for runtime.ts in the server builds (local, hosted): they never run the model in
// the browser, so the worker and pdf.js are left out of the bundle (see vite.config.ts).
import type { WorkerLike } from "./client";
import type { PdfJsLike } from "./pdf";

const NOT_HERE = "the in-browser model is only part of the browser build";

export function createModelWorker(): WorkerLike {
  throw new Error(NOT_HERE);
}

export async function loadPdfJs(): Promise<PdfJsLike> {
  throw new Error(NOT_HERE);
}
