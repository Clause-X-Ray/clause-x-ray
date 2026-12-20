// PDF text in the browser: pdf.js (legacy build, which runs in Node) on the PDFs of the
// parity fixture gives the same cleaned text as pypdf + pdf_pages_to_text in the backend.
import { describe, expect, it } from "vitest";

import fixture from "../core/__fixtures__/parity.json";
import { InputError, pdfPagesToText } from "../core/analyse";
import { fileText } from "./classify";
import { extractPages, pageText, type PdfJsLike } from "./pdf";

async function legacyPdfJs(): Promise<PdfJsLike> {
  return (await import("pdfjs-dist/legacy/build/pdf.mjs")) as unknown as PdfJsLike;
}

const bytes = (b64: string) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));

describe("pageText", () => {
  it("joins items and breaks lines where pdf.js marks them", () => {
    expect(pageText([{ str: "§ 1", hasEOL: false }, { str: " Geltung", hasEOL: true }, {}, { str: "Text" }])).toBe(
      "§ 1 Geltung\nText",
    );
  });
});

describe("extractPages with pdf.js", () => {
  it("matches the backend's text for the fixture PDFs", async () => {
    const pdfjs = await legacyPdfJs();
    for (const c of fixture.pdf_files as { bytes_b64: string; value: string }[]) {
      expect(pdfPagesToText(await extractPages(pdfjs, bytes(c.bytes_b64)))).toBe(c.value);
    }
  });

  it("rejects a file that is not a PDF with the backend's message", async () => {
    const pdfjs = await legacyPdfJs();
    await expect(extractPages(pdfjs, new TextEncoder().encode("kein PDF"))).rejects.toThrow(
      "Die PDF-Datei konnte nicht gelesen werden. Ist es eine gültige PDF-Datei?",
    );
  });

  it("fileText checks size, type and empty files before reading", async () => {
    const file = (name: string, data: BlobPart[]) => Object.assign(new Blob(data), { name });
    await expect(fileText(file("agb.docx", ["x"]))).rejects.toBeInstanceOf(InputError);
    await expect(fileText(file("agb.txt", []))).rejects.toThrow("Die Datei ist leer.");
    const big = file("agb.txt", [new Uint8Array(10 * 1024 * 1024 + 1)]);
    await expect(fileText(big)).rejects.toThrow("Die Datei ist größer als 10 MB.");
    expect(await fileText(file("agb.txt", [new TextEncoder().encode("Gültig")]))).toBe("Gültig");
    const pdf = (fixture.pdf_files as { bytes_b64: string; value: string }[])[1];
    expect(await fileText(file("AGB.PDF", [bytes(pdf.bytes_b64)]), legacyPdfJs)).toBe(pdf.value);
  });
});
