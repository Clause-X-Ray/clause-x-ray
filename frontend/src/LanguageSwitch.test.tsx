// @vitest-environment jsdom
// The language switch: German by default, English after a click on EN, with <html lang>
// following and the choice stored for the next visit; a translated page (Geplante
// Funktionen) and the shell switch with it, and German stays where English is missing.
// Renders the real App (server build, /api/health answered by a fetch stub).
import { MantineProvider } from "@mantine/core";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "./App";
import i18n, { setLanguage } from "./i18n";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let root: Root;
let container: HTMLDivElement;

beforeEach(() => {
  // What Mantine needs from a browser that jsdom lacks.
  window.matchMedia ??= ((q: string) => ({
    matches: false,
    media: q,
    addEventListener() {},
    removeEventListener() {},
    addListener() {},
    removeListener() {},
    onchange: null,
    dispatchEvent: () => false,
  })) as unknown as typeof window.matchMedia;
  globalThis.ResizeObserver ??= class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver;
  window.scrollTo = () => {};
  vi.stubGlobal(
    "fetch",
    vi.fn(async () =>
      Response.json({
        status: "ok", model: "m", loaded: true, device: "cpu", version: "0.1.0", deployment: "local",
        limits: { max_characters: 200000, max_upload_bytes: 10485760 },
      }),
    ),
  );
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
  vi.unstubAllGlobals();
  act(() => setLanguage("de"));
  window.localStorage.clear();
  window.location.hash = "";
});

async function render() {
  await act(async () => {
    root.render(
      <MantineProvider>
        <App browser={false} />
      </MantineProvider>,
    );
  });
  await act(async () => {
    await new Promise((r) => setTimeout(r, 0));
  });
}

const option = (code: string) =>
  Array.from(container.querySelectorAll<HTMLButtonElement>(".cx-lang-option")).find((b) =>
    b.textContent?.startsWith(code),
  )!;

async function click(el: HTMLElement) {
  await act(async () => {
    el.click();
  });
}

describe("language switch", () => {
  it("starts in German", async () => {
    await render();
    expect(i18n.resolvedLanguage).toBe("de");
    expect(document.documentElement.lang).toBe("de");
    expect(container.textContent).toContain("So funktioniert es");
    expect(option("DE").getAttribute("aria-pressed")).toBe("true");
    expect(option("EN").getAttribute("aria-pressed")).toBe("false");
  });

  it("switches the shell to English, sets <html lang> and remembers the choice", async () => {
    await render();
    await click(option("EN"));
    expect(document.documentElement.lang).toBe("en");
    expect(window.localStorage.getItem("clause-xray:language")).toBe("en");
    expect(option("EN").getAttribute("aria-pressed")).toBe("true");
    expect(container.textContent).toContain("How it works");
    expect(container.textContent).not.toContain("So funktioniert es");
    expect(container.querySelector('[role="group"]')?.getAttribute("aria-label")).toBe("Language");
    // The legal links stay German and say so.
    const impressum = container.querySelector('a[href="#impressum"]')!;
    expect(impressum.textContent).toBe("Impressum");
    expect(impressum.getAttribute("lang")).toBe("de");
    // Pages not translated yet stay marked as German inside the English page.
    expect(container.querySelector(".cx-main .cx-narrow")?.getAttribute("lang")).toBe("de");

    await click(option("DE"));
    expect(document.documentElement.lang).toBe("de");
    expect(window.localStorage.getItem("clause-xray:language")).toBe("de");
    expect(container.textContent).toContain("So funktioniert es");
  });

  it("shows the planned features page in English, with the tab title", async () => {
    window.location.hash = "#geplant";
    await render();
    await click(option("EN"));
    expect(container.querySelector("h1")?.textContent).toBe("Planned features");
    expect(container.textContent).toContain("Topics overview");
    expect(container.textContent).toContain("Back to the start page");
    expect(document.title).toBe("Planned features · Clause X-ray");
  });

  it("falls back to German for a key English does not have", () => {
    act(() => setLanguage("en"));
    // A key that exists only in German stands for a page not translated yet.
    const key = "test.onlyGerman";
    try {
      i18n.addResource("de", "translation", key, "Nur auf Deutsch");
      expect(i18n.t(key as never)).toBe("Nur auf Deutsch");
      // An empty English text counts as missing too.
      i18n.addResource("en", "translation", key, "");
      expect(i18n.t(key as never)).toBe("Nur auf Deutsch");
    } finally {
      // The i18next instance is shared: leave no test keys behind.
      for (const lng of ["de", "en"]) {
        const bundle = i18n.getResourceBundle(lng, "translation") as { test?: unknown };
        delete bundle.test;
      }
    }
    expect(i18n.exists(key)).toBe(false);
  });
});
