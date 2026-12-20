// Model storage: nothing goes to the network except download(), files are checked against
// export.json, and errors come with German messages. In-memory fakes of fetch and the
// Cache API; no real Hub request.
import { beforeEach, describe, expect, it, vi } from "vitest";

import { CACHE_NAME, ModelError, download, isStored, loadStored, remove, storedBytes, type StoreDeps } from "./modelStore";

/** A Map-backed CacheStorage with the methods modelStore uses. */
class FakeCaches {
  stores = new Map<string, Map<string, Response>>();
  failPut: Error | null = null;
  async has(name: string) {
    return this.stores.has(name);
  }
  async open(name: string) {
    if (!this.stores.has(name)) this.stores.set(name, new Map());
    const store = this.stores.get(name)!;
    const self = this;
    return {
      async match(url: string) {
        return store.get(url)?.clone();
      },
      async put(url: string, r: Response) {
        if (self.failPut) throw self.failPut;
        store.set(url, r);
      },
    };
  }
  async delete(name: string) {
    return this.stores.delete(name);
  }
}

async function sha256(data: Uint8Array<ArrayBuffer>): Promise<string> {
  const d = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(d), (b) => b.toString(16).padStart(2, "0")).join("");
}

const enc = (s: string) => new TextEncoder().encode(s);
const FILES: Record<string, Uint8Array<ArrayBuffer>> = {
  "config.json": enc(JSON.stringify({ id2label: { "0": "payment", "1": "delivery" }, _clause_xray_source: "gbert-test" })),
  "tokenizer.json": enc(JSON.stringify({ model: { type: "WordPiece" } })),
  "tokenizer_config.json": enc(JSON.stringify({ do_lower_case: false })),
  "model.int8.onnx": new Uint8Array(3000).fill(7),
};

async function hub(): Promise<Record<string, Uint8Array<ArrayBuffer>>> {
  const files: Record<string, { bytes: number; sha256: string }> = {};
  for (const [name, data] of Object.entries(FILES)) files[name] = { bytes: data.byteLength, sha256: await sha256(data) };
  // The export also lists the fp32 model, which is not uploaded and must not be fetched.
  files["model.fp32.onnx"] = { bytes: 12000, sha256: "0".repeat(64) };
  return { ...FILES, "export.json": enc(JSON.stringify({ source_model: "gbert-test", files })) };
}

let caches: FakeCaches;
let deps: StoreDeps;
let served: Record<string, Uint8Array<ArrayBuffer>>;
const fetchSpy = vi.fn(async (url: string, _init?: RequestInit) => {
  const name = url.split("/").pop()!;
  return served[name] ? new Response(served[name]) : new Response("not found", { status: 404 });
});

beforeEach(async () => {
  caches = new FakeCaches();
  served = await hub();
  fetchSpy.mockClear();
  deps = {
    caches: caches as unknown as CacheStorage,
    fetch: fetchSpy as unknown as typeof fetch,
    url: (name) => `https://huggingface.co/clause-x-ray/test/resolve/main/${name}`,
  };
});

describe("before the click", () => {
  it("status checks never fetch and never create the cache", async () => {
    expect(await isStored(deps)).toBe(false);
    expect(await storedBytes(deps)).toBe(0);
    await expect(loadStored(deps)).rejects.toMatchObject({ code: "missing" });
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(caches.stores.has(CACHE_NAME)).toBe(false);
  });
});

describe("download", () => {
  it("fetches the manifest and the needed files, verifies and stores them", async () => {
    const progress: number[] = [];
    const files = await download(deps, (p) => progress.push(p.loaded));
    const fetched = fetchSpy.mock.calls.map(([url]) => url.split("/").pop());
    expect(fetched).toEqual(["export.json", "config.json", "tokenizer.json", "model.int8.onnx", "tokenizer_config.json"]);
    // No cookies to the Hub, no second copy in the HTTP cache.
    expect(fetchSpy.mock.calls[0][1]).toMatchObject({ credentials: "omit", cache: "no-store" });
    expect(progress.at(-1)).toBe(Object.values(FILES).reduce((s, d) => s + d.byteLength, 0));
    expect(files.config.id2label["1"]).toBe("delivery");
    expect(files.model.byteLength).toBe(3000);

    fetchSpy.mockClear();
    expect(await isStored(deps)).toBe(true);
    expect(await storedBytes(deps)).toBe(progress.at(-1));
    expect((await loadStored(deps)).tokenizerConfig).toEqual({ do_lower_case: false });
    expect(fetchSpy).not.toHaveBeenCalled(); // later page loads use the cache only

    await remove(deps);
    expect(await isStored(deps)).toBe(false);
  });

  it("rejects a corrupted file and stores nothing", async () => {
    served["model.int8.onnx"] = new Uint8Array(3000).fill(8);
    await expect(download(deps, () => {})).rejects.toMatchObject({ code: "integrity" });
    expect(await isStored(deps)).toBe(false);
  });

  it("explains a failed connection in German", async () => {
    deps.fetch = (async () => {
      throw new TypeError("Failed to fetch");
    }) as unknown as typeof fetch;
    const err = await download(deps, () => {}).catch((e) => e);
    expect(err).toBeInstanceOf(ModelError);
    expect(err.code).toBe("offline");
    expect(err.message).toMatch(/Internet/);
  });

  it("explains a missing file (HTTP error)", async () => {
    delete served["tokenizer.json"];
    await expect(download(deps, () => {})).rejects.toMatchObject({ code: "http" });
  });

  it("explains a full storage and leaves no partial cache", async () => {
    caches.failPut = new DOMException("full", "QuotaExceededError");
    await expect(download(deps, () => {})).rejects.toMatchObject({ code: "storage" });
    expect(caches.stores.has(CACHE_NAME)).toBe(false);
  });
});
