import { describe, expect, test, vi } from "vitest";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pullModels, setNodeLlamaCppModuleForTest } from "../src/llm.js";

describe("Hugging Face model cache refresh", () => {
  test("pulling or refreshing one model preserves another repository's same-named model", async () => {
    const cacheDir = mkdtempSync(join(tmpdir(), "qmd-pull-hf-cache-"));
    const a = "hf:example-a/models/weights.gguf";
    const b = "hf:example-b/models/weights.gguf";
    const modelA = join(cacheDir, "hf_example-a_models_weights.gguf");
    const modelB = join(cacheDir, "hf_example-b_models_weights.gguf");
    const legacyEtag = join(cacheDir, "weights.gguf.etag");
    writeFileSync(modelA, "GGUF-a");
    writeFileSync(legacyEtag, "etag-a\n");
    let etagB = "etag-b";
    let downloads = 0;
    const resolveModelFile = vi.fn(async (uri: string, options?: string | { download?: false }) => {
      const path = uri === a ? modelA : modelB;
      if (!existsSync(path)) {
        if (typeof options === "object" && options.download === false) throw new Error("not cached");
        downloads++;
        writeFileSync(path, `GGUF-${etagB}`);
      }
      return path;
    });
    const fetch = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const etag = String(input).includes("example-a") ? "etag-a" : etagB;
      return new Response(null, { status: 200, headers: { etag } });
    });
    setNodeLlamaCppModuleForTest({
      LlamaLogLevel: { error: "error" },
      resolveModelFile,
      LlamaChatSession: vi.fn() as any,
      getLlama: vi.fn(),
    });
    try {
      const first = await pullModels([b], { cacheDir });
      expect(existsSync(modelA)).toBe(true);
      expect(readFileSync(modelA, "utf8")).toBe("GGUF-a");
      expect(first[0]?.refreshed).toBe(false);
      expect(readFileSync(legacyEtag, "utf8")).toBe("etag-a\n");
      expect(readFileSync(modelB, "utf8")).toBe("GGUF-etag-b");
      expect(downloads).toBe(1);

      const cached = await pullModels([b], { cacheDir });
      expect(cached[0]?.refreshed).toBe(false);
      expect(downloads).toBe(1);

      etagB = "etag-b-new";
      const refreshed = await pullModels([b], { cacheDir });
      expect(refreshed[0]?.refreshed).toBe(true);
      expect(readFileSync(modelB, "utf8")).toBe("GGUF-etag-b-new");
      expect(downloads).toBe(2);
      expect(readFileSync(modelA, "utf8")).toBe("GGUF-a");
      expect(readFileSync(legacyEtag, "utf8")).toBe("etag-a\n");

      const forced = await pullModels([b], { cacheDir, refresh: true });
      expect(forced[0]?.refreshed).toBe(true);
      expect(downloads).toBe(3);
      expect(readFileSync(modelA, "utf8")).toBe("GGUF-a");
    } finally {
      fetch.mockRestore();
      setNodeLlamaCppModuleForTest(null);
      rmSync(cacheDir, { recursive: true, force: true });
    }
  });
});
