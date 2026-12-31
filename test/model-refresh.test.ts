import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import fs from "node:fs";
import { syncBuiltinESMExports } from "node:module";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "fs";
import { tmpdir } from "os";
import { join } from "path";
import { pullModels, setNodeLlamaCppModuleForTest } from "../src/llm.js";

describe("Hugging Face model refresh (#1227)", () => {
  const uri = "hf:example/models/weights.gguf";
  let cache: string;
  let model: string;
  let etag: string;
  let remote: string | null;
  const originalFetch = globalThis.fetch;
  const configure = (download: (directory: string) => Promise<string>) => {
    setNodeLlamaCppModuleForTest({
      getLlama: vi.fn(), LlamaChatSession: vi.fn() as any, LlamaLogLevel: { error: 0 },
      resolveModelFile: vi.fn(async (_uri, options) => download(typeof options === "string" ? options : options!.directory!)),
    });
  };

  beforeEach(() => {
    cache = mkdtempSync(join(tmpdir(), "qmd-refresh-test-"));
    model = join(cache, "weights.gguf");
    etag = model + ".etag";
    remote = '"new"';
    writeFileSync(model, "GGUFold");
    writeFileSync(etag, '"old"\n');
    globalThis.fetch = vi.fn(async () => new Response(null, { headers: remote ? { etag: remote } : {} })) as typeof fetch;
  });
  afterEach(() => {
    globalThis.fetch = originalFetch;
    setNodeLlamaCppModuleForTest(null);
    rmSync(cache, { recursive: true, force: true });
  });
  const oldPreserved = () => {
    expect(readFileSync(model, "utf8")).toBe("GGUFold");
    expect(readFileSync(etag, "utf8")).toBe('"old"\n');
    expect(readdirSync(cache).some(name => name.startsWith(".qmd-model-refresh-"))).toBe(false);
  };

  test.each([{ refresh: true }, {}, { unavailable: true }])("failed download preserves model and ETag: %j", async options => {
    if ("unavailable" in options) remote = null;
    configure(async directory => {
      expect(readFileSync(model, "utf8")).toBe("GGUFold");
      expect(readFileSync(etag, "utf8")).toBe('"old"\n');
      writeFileSync(join(directory, "weights.gguf"), "partial");
      throw new Error("download failed");
    });
    await expect(pullModels([uri], { cacheDir: cache, refresh: "refresh" in options })).rejects.toThrow("download failed");
    oldPreserved();
  });
  test("invalid replacement is never published", async () => {
    configure(async directory => {
      const path = join(directory, "weights.gguf");
      writeFileSync(path, "<html>Oops</html>");
      return path;
    });
    await expect(pullModels([uri], { cacheDir: cache })).rejects.toThrow("HTML page");
    oldPreserved();
  });
  test("successful refresh replaces only downloaded names", async () => {
    writeFileSync(join(cache, "another-weights.gguf"), "GGUFunrelated");
    configure(async directory => {
      const path = join(directory, "weights.gguf");
      writeFileSync(path, "GGUFnew");
      return path;
    });
    const [result] = await pullModels([uri], { cacheDir: cache });
    expect(result!.refreshed).toBe(true);
    expect(readFileSync(result!.path, "utf8")).toBe("GGUFnew");
    expect(readFileSync(etag, "utf8")).toBe('"new"\n');
    expect(readFileSync(join(cache, "another-weights.gguf"), "utf8")).toBe("GGUFunrelated");
  });
  test("metadata change during download leaves replacement untagged", async () => {
    configure(async directory => {
      const path = join(directory, "weights.gguf");
      writeFileSync(path, "GGUFnew");
      remote = '"later"';
      return path;
    });
    await pullModels([uri], { cacheDir: cache });
    expect(readFileSync(model, "utf8")).toBe("GGUFnew");
    expect(existsSync(etag)).toBe(false);
  });
  test("matching ETag does not refresh", async () => {
    remote = '"old"';
    configure(async directory => {
      expect(readFileSync(join(directory, "weights.gguf"), "utf8")).toBe("GGUFold");
      return join(directory, "weights.gguf");
    });
    expect((await pullModels([uri], { cacheDir: cache }))[0]!.refreshed).toBe(false);
    oldPreserved();
  });
  test("all split-file parts are staged and validated before publication", async () => {
    const other = join(cache, "weights-00002-of-00002.gguf");
    writeFileSync(other, "GGUFsecond-old");
    configure(async directory => {
      const path = join(directory, "weights.gguf");
      writeFileSync(path, "GGUFnew");
      writeFileSync(join(directory, "weights-00002-of-00002.gguf"), "bad");
      return path;
    });
    await expect(pullModels([uri], { cacheDir: cache })).rejects.toThrow("not valid GGUF");
    oldPreserved();
    expect(readFileSync(other, "utf8")).toBe("GGUFsecond-old");
  });
  test("all valid split parts are published on success", async () => {
    const other = join(cache, "weights-00002-of-00002.gguf");
    writeFileSync(other, "GGUFsecond-old");
    configure(async directory => {
      const path = join(directory, "weights.gguf");
      writeFileSync(path, "GGUFnew");
      writeFileSync(join(directory, "weights-00002-of-00002.gguf"), "GGUFsecond-new");
      return path;
    });
    await pullModels([uri], { cacheDir: cache });
    expect(readFileSync(model, "utf8")).toBe("GGUFnew");
    expect(readFileSync(other, "utf8")).toBe("GGUFsecond-new");
    expect(readFileSync(etag, "utf8")).toBe('"new"\n');
  });
  test("backup creation failure does not touch any existing cache files", async () => {
    mkdirSync(join(cache, "weights-00002-of-00002.gguf"));
    configure(async directory => {
      const path = join(directory, "weights.gguf");
      writeFileSync(path, "GGUFnew");
      writeFileSync(join(directory, "weights-00002-of-00002.gguf"), "GGUFsecond-new");
      return path;
    });
    await expect(pullModels([uri], { cacheDir: cache })).rejects.toThrow();
    oldPreserved();
  });
  test("a concurrent failed download does not remove another pull's replacement", async () => {
    let release!: () => void;
    let entered!: () => void;
    const ready = new Promise<void>(resolve => { entered = resolve; });
    const gate = new Promise<void>(resolve => { release = resolve; });
    let calls = 0;
    configure(async directory => {
      if (++calls === 1) {
        entered();
        await gate;
        writeFileSync(join(directory, "weights.gguf"), "partial");
        throw new Error("first download failed");
      }
      const path = join(directory, "weights.gguf");
      writeFileSync(path, "GGUFnew");
      return path;
    });
    const first = pullModels([uri], { cacheDir: cache });
    const outcome = first.then(() => null, error => error);
    await ready;
    try {
      await pullModels([uri], { cacheDir: cache });
    } finally {
      release();
      expect((await outcome)?.message).toBe("first download failed");
    }
    expect(readFileSync(model, "utf8")).toBe("GGUFnew");
    expect(readFileSync(etag, "utf8")).toBe('"new"\n');
  });
  // Node's native syncBuiltinESMExports updates the production fs bindings.
  // Bun has separate native binding semantics, so these syscall fault tests
  // run on Node; the ordinary filesystem refresh tests run on both runtimes.
  test.skipIf("Bun" in globalThis)("copies a private backup when hard links are unsupported", async () => {
    configure(async directory => {
      const path = join(directory, "weights.gguf");
      writeFileSync(path, "GGUFnew");
      return path;
    });
    const originalLink = fs.linkSync;
    fs.linkSync = () => { throw Object.assign(new Error("unsupported hard links"), { code: "EOPNOTSUPP" }); };
    syncBuiltinESMExports();
    try {
      await pullModels([uri], { cacheDir: cache });
      expect(readFileSync(model, "utf8")).toBe("GGUFnew");
      expect(readFileSync(etag, "utf8")).toBe('"new"\n');
    } finally {
      fs.linkSync = originalLink;
      syncBuiltinESMExports();
    }
  });
  test.skipIf("Bun" in globalThis)("copy backup failure preserves old files and reports the error", async () => {
    configure(async directory => {
      const path = join(directory, "weights.gguf");
      writeFileSync(path, "GGUFnew");
      return path;
    });
    const originalLink = fs.linkSync;
    const originalCopy = fs.copyFileSync;
    fs.linkSync = () => { throw Object.assign(new Error("unsupported hard links"), { code: "ENOSYS" }); };
    fs.copyFileSync = () => { throw Object.assign(new Error("not enough backup space"), { code: "ENOSPC" }); };
    syncBuiltinESMExports();
    try {
      await expect(pullModels([uri], { cacheDir: cache })).rejects.toThrow("not enough backup space");
      oldPreserved();
    } finally {
      fs.linkSync = originalLink;
      fs.copyFileSync = originalCopy;
      syncBuiltinESMExports();
    }
  });
  test.skipIf("Bun" in globalThis)("link permission errors are not swallowed by attempting a copy", async () => {
    configure(async directory => {
      const path = join(directory, "weights.gguf");
      writeFileSync(path, "GGUFnew");
      return path;
    });
    const originalLink = fs.linkSync;
    const originalCopy = fs.copyFileSync;
    let copies = 0;
    fs.linkSync = () => { throw Object.assign(new Error("link access denied"), { code: "EPERM" }); };
    fs.copyFileSync = () => { copies++; throw new Error("unexpected copy"); };
    syncBuiltinESMExports();
    try {
      await expect(pullModels([uri], { cacheDir: cache })).rejects.toThrow("link access denied");
      expect(copies).toBe(0);
      oldPreserved();
    } finally {
      fs.linkSync = originalLink;
      fs.copyFileSync = originalCopy;
      syncBuiltinESMExports();
    }
  });

});
