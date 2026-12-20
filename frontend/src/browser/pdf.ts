// PDF text extraction in the browser with pdf.js: the counterpart of pypdf in
// analyse.extract_text. pdf.js gives the text items of each page; pageText() turns them
// into lines, and core/analyse.ts pdfPagesToText applies the same cleaning as the backend
// (running headers/footers, page numbers, page breaks, hyphenation).
//
// pdf.js is loaded only when a PDF is opened (runtime.ts, dynamic import), so the start page
// does not carry it. Its worker file is served by this site (Vite bundles it), and eval is switched
// off, so the strict Content-Security-Policy needs no exception. Fonts are not loaded: only
// the text layer is read, nothing is rendered.
import { InputError } from "../core/analyse";

/** The subset of pdf.js's text content this module reads. */
export interface TextItemLike {
  str?: string;
  hasEOL?: boolean;
}

/** One page's text: items joined, a line break wherever pdf.js marks the end of a line. */
export function pageText(items: TextItemLike[]): string {
  let out = "";
  for (const item of items) {
    if (typeof item.str !== "string") continue; // marked-content markers have no text
    out += item.str;
    if (item.hasEOL) out += "\n";
  }
  return out;
}

/** What extractPages needs from pdf.js (the real module, or its legacy build in tests). */
export interface PdfJsLike {
  getDocument(src: {
    data: Uint8Array;
    isEvalSupported?: boolean;
    disableFontFace?: boolean;
    useSystemFonts?: boolean;
    stopAtErrors?: boolean;
  }): { promise: Promise<PdfDocLike>; destroy(): Promise<void> };
}
interface PdfDocLike {
  numPages: number;
  getPage(n: number): Promise<{ getTextContent(): Promise<{ items: TextItemLike[] }> }>;
}

/** The text of every page, with German errors for password-protected and broken files. */
export async function extractPages(pdfjs: PdfJsLike, data: Uint8Array): Promise<string[]> {
  // pdf.js takes ownership of the buffer (transfers it to its worker): pass a copy.
  const task = pdfjs.getDocument({
    data: data.slice(),
    isEvalSupported: false,
    disableFontFace: true,
    useSystemFonts: false,
  });
  let doc: PdfDocLike;
  try {
    doc = await task.promise;
  } catch (e) {
    await task.destroy().catch(() => {});
    if ((e as Error)?.name === "PasswordException") {
      throw new InputError("Die PDF-Datei ist passwortgeschützt. Speichern Sie sie zuerst ohne Passwort.");
    }
    throw new InputError("Die PDF-Datei konnte nicht gelesen werden. Ist es eine gültige PDF-Datei?");
  }
  try {
    const pages: string[] = [];
    for (let n = 1; n <= doc.numPages; n++) {
      const page = await doc.getPage(n);
      pages.push(pageText((await page.getTextContent()).items));
    }
    return pages;
  } catch {
    throw new InputError("Die PDF-Datei konnte nicht gelesen werden. Ist es eine gültige PDF-Datei?");
  } finally {
    // Frees the document and its worker-side data: the text is all we keep.
    await task.destroy().catch(() => {});
  }
}
