// The model state machine: no download before the click, a stored model is used without
// asking, errors can be retried with the same button. A fake worker records every request.
import { describe, expect, it } from "vitest";

import { BrowserModel, type WorkerLike } from "./client";
import type { Request, Response } from "./protocol";

const LABELS = [
  "age", "applicability", "applicableLaw", "arbitration", "changes", "codeOfConduct",
  "conclusionOfContract", "contractLanguage", "delivery", "description", "disposal",
  "intellectualProperty", "liability", "payment", "personalData", "placeOfJurisdiction",
  "prices", "retentionOfTitle", "severability", "textStorage", "warranty", "withdrawal",
];
const INFO = { name: "gbert-test (ONNX int8)", device: "Browser", labels: LABELS };

class FakeWorker implements WorkerLike {
  onmessage: ((ev: MessageEvent<Response>) => void) | null = null;
  requests: Request["type"][] = [];
  constructor(
    private stored: boolean,
    private failDownload = 0,
  ) {}
  postMessage(req: Request) {
    this.requests.push(req.type);
    const reply = (msg: Response) => queueMicrotask(() => this.onmessage?.({ data: msg } as MessageEvent<Response>));
    switch (req.type) {
      case "status":
        return reply({ type: "result", id: req.id, value: { stored: this.stored, bytes: this.stored ? 110e6 : 0, loaded: null } });
      case "load":
        return reply({ type: "result", id: req.id, value: INFO });
      case "download":
        if (this.failDownload > 0) {
          this.failDownload--;
          return reply({ type: "error", id: req.id, message: "Keine Verbindung.", code: "offline" });
        }
        reply({ type: "progress", loaded: 50, total: 100 });
        this.stored = true;
        return reply({ type: "result", id: req.id, value: INFO });
      case "classify":
        return reply({ type: "result", id: req.id, value: req.texts.map(() => LABELS.map(() => 1 / LABELS.length)) });
      case "remove":
        this.stored = false;
        return reply({ type: "result", id: req.id, value: null });
    }
  }
}

function model(worker: FakeWorker) {
  return new BrowserModel(() => worker, null);
}

describe("BrowserModel", () => {
  it("does not download on its own when nothing is stored", async () => {
    const w = new FakeWorker(false);
    const m = model(w);
    await m.init();
    expect(m.getState()).toEqual({ kind: "absent" });
    expect(w.requests).toEqual(["status"]);
    expect(() => m.classifier()).toThrow();
  });

  it("downloads on the click, with progress, then is ready", async () => {
    const w = new FakeWorker(false);
    const m = model(w);
    await m.init();
    const kinds: string[] = [];
    m.subscribe(() => kinds.push(m.getState().kind));
    await m.download();
    expect(w.requests).toEqual(["status", "download", "status"]);
    expect(kinds).toEqual(["downloading", "downloading", "ready"]);
    expect(m.getState()).toMatchObject({ kind: "ready", bytes: 110e6, info: INFO });
    const probs = await m.classifier().predictProba(["a", "b"]);
    expect(probs).toHaveLength(2);
  });

  it("loads a stored model from the cache without a download", async () => {
    const w = new FakeWorker(true);
    const m = model(w);
    await m.init();
    expect(w.requests).toEqual(["status", "load"]);
    expect(m.getState().kind).toBe("ready");
  });

  it("shows the error and retries through the same button", async () => {
    const w = new FakeWorker(false, 1);
    const m = model(w);
    await m.init();
    await m.download();
    expect(m.getState()).toEqual({ kind: "error", message: "Keine Verbindung." });
    await m.download();
    expect(m.getState().kind).toBe("ready");
  });

  it("removes the stored model and goes back to the button", async () => {
    const w = new FakeWorker(true);
    const m = model(w);
    await m.init();
    await m.remove();
    expect(m.getState()).toEqual({ kind: "absent" });
    expect(w.requests).toContain("remove");
  });

  it("refuses a model whose topics do not match the app", async () => {
    const w = new FakeWorker(true);
    w.postMessage = (req: Request) => {
      const value = req.type === "status" ? { stored: true, bytes: 1, loaded: null } : { ...INFO, labels: ["x"] };
      queueMicrotask(() => w.onmessage?.({ data: { type: "result", id: req.id, value } } as MessageEvent<Response>));
    };
    const m = model(w);
    await m.init();
    expect(m.getState()).toMatchObject({ kind: "error", message: expect.stringMatching(/passt nicht/) });
  });

  it("says so when the browser cannot run it, without starting a worker", async () => {
    let created = false;
    const m = new BrowserModel(() => {
      created = true;
      return new FakeWorker(false);
    }, "Dieser Browser kann das Modell nicht ausführen.");
    await m.init();
    await m.download();
    expect(m.getState().kind).toBe("unsupported");
    expect(created).toBe(false);
  });
});
