// classifyText / classifyFile for the browser build: the same contract as api.ts (a
// ClassifyResult, or an Error whose German message is shown as is), with everything done on
// the user's device. The steps follow the backend: server.py's upload size limit, then
// analyse.extract_text (file type, empty file, .txt decoding, PDF text and cleaning), then
// analyse.analyse with the model in the worker.
import type { ClassifyResult } from "../api";
import {
  InputError,
  MAX_UPLOAD_BYTES,
  analyseText,
  checkFile,
  decodeTxt,
  pdfPagesToText,
  tooLargeMessage,
  type BrowserClassifier,
} from "../core/analyse";
import { pyStrip } from "../core/py";
import { extractPages, type PdfJsLike } from "./pdf";
import { loadPdfJs } from "./runtime";

export async function classifyTextInBrowser(text: string, clf: BrowserClassifier): Promise<ClassifyResult> {
  return analyseText(text, clf);
}

/** The text of an uploaded file (analyse.extract_text). */
export async function fileText(
  file: Blob & { name: string },
  pdfjs: () => Promise<PdfJsLike> = loadPdfJs,
): Promise<string> {
  if (file.size > MAX_UPLOAD_BYTES) throw new InputError(tooLargeMessage());
  const suffix = checkFile(file.name, file.size);
  const data = new Uint8Array(await file.arrayBuffer());
  if (suffix === ".txt") return decodeTxt(data);
  const text = pdfPagesToText(await extractPages(await pdfjs(), data));
  if (!pyStrip(text)) {
    throw new InputError(
      "Die PDF-Datei enthält keine Textebene (vermutlich ein Scan). Fügen Sie den Text in " +
        "das Textfeld ein oder verwenden Sie eine PDF-Datei mit markierbarem Text.",
    );
  }
  return text;
}

export async function classifyFileInBrowser(file: File, clf: BrowserClassifier): Promise<ClassifyResult> {
  return analyseText(await fileText(file), clf);
}
