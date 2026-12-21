// @vitest-environment jsdom
// The header in the desktop app: no "App herunterladen" (the user has the app); "Update auf
// vX" only when /api/update reports a newer release with a link to this repository's
// release page. Docker / `serve` keep the download link and never ask /api/update.
// Renders the real App against a fake backend (fetch stub).
import { MantineProvider } from "@mantine/core";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "./App";
import type { UpdateStatus } from "./api";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const RELEASE = "https://github.com/clause-x-ray/clause-x-ray/releases/tag/v0.2.0";

let root: Root;
let container: HTMLDivElement;
let requested: string[];

beforeEach(() => {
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
  requested = [];
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
  vi.unstubAllGlobals();
});

/** Render the App against a backend that answers /api/health and /api/update. */
async function render(desktop: boolean | undefined, update: UpdateStatus | "error", updateCheck = desktop === true) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      requested.push(url);
      if (url === "/api/health") {
        return Response.json({
          status: "ok", model: "m", loaded: true, device: "cpu", version: "0.1.0", deployment: "local",
          ...(desktop === undefined ? {} : { desktop, update_check: updateCheck }),
          limits: { max_characters: 200000, max_upload_bytes: 10485760 },
        });
      }
      if (url === "/api/update" && update !== "error") return Response.json(update);
      return new Response("{}", { status: 404 });
    }),
  );
  await act(async () => {
    root.render(
      <MantineProvider>
        <App browser={false} />
      </MantineProvider>,
    );
  });
  // Health, then the update request it triggers.
  for (let i = 0; i < 3; i++) {
    await act(async () => {
      await new Promise((r) => setTimeout(r, 0));
    });
  }
}

const header = () => container.querySelector("header")!;
const status = (s: UpdateStatus["status"], url: string | null = null): UpdateStatus => ({
  status: s, current: "0.1.0", latest: url ? "0.2.0" : null, url,
});

describe("desktop app header", () => {
  it("shows 'Update auf vX' when there is a newer release, and no download link", async () => {
    await render(true, status("available", RELEASE));
    expect(header().textContent).not.toContain("App herunterladen");
    const link = Array.from(header().querySelectorAll("a")).find((a) => a.textContent?.includes("Update auf v0.2.0"));
    expect(link?.getAttribute("href")).toBe(RELEASE);
    expect(link?.getAttribute("target")).toBe("_blank");
    expect(requested).toEqual(["/api/health", "/api/update"]);
  });

  it.each([
    ["up to date", status("current")],
    ["check failed", status("failed")],
    ["link to another site", status("available", "https://evil.example/v0.2.0")],
    ["request failed", "error" as const],
  ])("shows neither link when: %s", async (_, update) => {
    await render(true, update);
    expect(header().textContent).not.toContain("App herunterladen");
    expect(header().textContent).not.toContain("Update");
  });
});

describe("desktop app with the update check off", () => {
  it("asks nothing and shows neither link", async () => {
    await render(true, status("available", RELEASE), false);
    expect(header().textContent).not.toContain("App herunterladen");
    expect(header().textContent).not.toContain("Update");
    expect(requested).toEqual(["/api/health"]);
  });
});

describe("Docker / serve header", () => {
  it.each([false, undefined])("keeps 'App herunterladen' and never asks for updates (desktop=%s)", async (d) => {
    await render(d, status("available", RELEASE));
    expect(header().textContent).toContain("App herunterladen");
    expect(header().textContent).not.toContain("Update");
    expect(requested).toEqual(["/api/health"]);
  });
});
