// @vitest-environment jsdom
// The browser build's start screen: no request leaves the page before the user clicks
// "Modell herunterladen", upload and text field stay off until the model is ready, and no
// consent dialog appears. Renders the real App with a fake model worker and a fetch spy.
import { MantineProvider } from "@mantine/core";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "./App";
import { BrowserModel, type WorkerLike } from "./browser/client";
import type { Request, Response } from "./browser/protocol";
import { ALL_TOPICS } from "./core/topics";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class FakeWorker implements WorkerLike {
  onmessage: ((ev: MessageEvent<Response>) => void) | null = null;
  requests: Request["type"][] = [];
  postMessage(req: Request) {
    this.requests.push(req.type);
    const value =
      req.type === "status"
        ? { stored: this.requests.includes("download"), bytes: 110e6, loaded: null }
        : { name: "gbert-test (ONNX int8)", device: "Browser", labels: [...ALL_TOPICS] };
    queueMicrotask(() => this.onmessage?.({ data: { type: "result", id: req.id, value } } as MessageEvent<Response>));
  }
}

let root: Root;
let container: HTMLDivElement;
const fetchSpy = vi.fn(async () => new Response("{}"));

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
  fetchSpy.mockClear();
  vi.stubGlobal("fetch", fetchSpy);
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
  vi.unstubAllGlobals();
});

async function render(model: BrowserModel) {
  await act(async () => {
    root.render(
      <MantineProvider>
        <App browser model={model} />
      </MantineProvider>,
    );
  });
  // Let the worker's answers (microtasks) arrive.
  await act(async () => {
    await new Promise((r) => setTimeout(r, 0));
  });
}

const textarea = () => container.querySelector("textarea")!;
const downloadButton = () =>
  Array.from(container.querySelectorAll("button")).find((b) => b.textContent?.startsWith("Modell herunterladen"));

describe("browser build start screen", () => {
  it("makes no request before the click and keeps the inputs off", async () => {
    const worker = new FakeWorker();
    await render(new BrowserModel(() => worker, null));
    expect(fetchSpy).not.toHaveBeenCalled(); // no /api/health, no Hub request
    expect(worker.requests).toEqual(["status"]); // cache lookup only
    expect(downloadButton()?.textContent).toBe("Modell herunterladen (ca. 110\u00a0MB)");
    expect(container.textContent).toContain("IP-Adresse");
    expect(textarea().disabled).toBe(true);
    expect(document.querySelector('[role="dialog"]')).toBeNull(); // no consent dialog
  });

  it("downloads on the click and then enables the inputs", async () => {
    const worker = new FakeWorker();
    await render(new BrowserModel(() => worker, null));
    await act(async () => {
      downloadButton()!.click();
      await new Promise((r) => setTimeout(r, 0));
    });
    expect(worker.requests).toEqual(["status", "download", "status"]);
    expect(container.textContent).toContain("Modell geladen");
    expect(container.textContent).toContain("Modell aus dem Browser entfernen");
    expect(textarea().disabled).toBe(false);
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});

describe("server builds are unchanged", () => {
  it("ask /api/health and show no model panel", async () => {
    fetchSpy.mockImplementation(async () =>
      Response.json({
        status: "ok", model: "m", loaded: true, device: "cpu", version: "0.1.0", deployment: "local",
        limits: { max_characters: 200000, max_upload_bytes: 10485760 },
      }),
    );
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
    expect(fetchSpy).toHaveBeenCalledWith("/api/health");
    expect(downloadButton()).toBeUndefined();
    expect(textarea().disabled).toBe(false);
    expect(container.textContent).toContain("Alles bleibt auf diesem Computer");
  });
});
