import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import YAML from "yaml";
import { createStore, type CollectionConfig } from "../src/index.js";
import { findLocalConfigPath, setConfigSource } from "../src/collections.js";
import { LlamaCpp } from "../src/llm.js";
import { startMcpHttpServer, type HttpServerHandle } from "../src/mcp/server.js";

const envNames = [
  "QMD_CONFIG_DIR", "QMD_DEFAULT_RERANK", "QMD_ALLOWED_HOSTS", "QMD_ALLOWED_ORIGINS",
  "QMD_TRUST_LOCAL_CONFIG", "QMD_EMBED_MODEL", "QMD_RERANK_MODEL", "QMD_GENERATE_MODEL",
] as const;
let saved: Array<[string, string | undefined]>;
let root: string;
let dbPath: string;
let handle: HttpServerHandle | undefined;

beforeEach(async () => {
  saved = envNames.map(name => [name, process.env[name]]);
  for (const name of envNames) delete process.env[name];
  root = mkdtempSync(join(tmpdir(), "qmd-mcp-default-rerank-"));
  const docs = join(root, "docs");
  mkdirSync(docs);
  mkdirSync(join(root, ".qmd"));
  process.env.QMD_CONFIG_DIR = join(root, "global-config");
  dbPath = join(root, "index.sqlite");
  const config: CollectionConfig = { collections: { docs: { path: docs, pattern: "**/*.md" } } };
  writeFileSync(join(root, ".qmd", "index.yml"), YAML.stringify(config));
  writeFileSync(join(docs, "sky.md"), "# Sky\norion nebula pulsar galaxy comet meteor quasar aurora.\n");
  setConfigSource({ configPath: findLocalConfigPath(root)! });
  const seed = await createStore({ dbPath, config });
  try { expect((await seed.update()).indexed).toBe(1); }
  finally { await seed.close(); }
});

afterEach(async () => {
  await handle?.stop();
  handle = undefined;
  vi.restoreAllMocks();
  setConfigSource();
  for (const [name, value] of saved) {
    if (value === undefined) delete process.env[name];
    else process.env[name] = value;
  }
  if (dirname(resolve(root)) !== resolve(tmpdir()) || !basename(root).startsWith("qmd-mcp-default-rerank-")) throw new Error("Refusing to remove an unexpected fixture path");
  try {
    rmSync(root, { recursive: true, force: true });
  } catch (error) {
    // Bun can keep a closed SQLite handle alive until process exit on Windows.
    if (process.platform !== "win32" || (error as NodeJS.ErrnoException).code !== "EBUSY") throw error;
  }
});

const meta = {
  "io.modelcontextprotocol/protocolVersion": "2026-07-28",
  "io.modelcontextprotocol/clientInfo": { name: "test-client", version: "1.0.0" },
  "io.modelcontextprotocol/clientCapabilities": {},
};

async function query(transport: "rest" | "mcp", text: string, rerank?: boolean): Promise<void> {
  const searches = [{ type: "lex", query: text }];
  const args = { searches, ...(rerank === undefined ? {} : { rerank }) };
  const base = "http://127.0.0.1:" + handle!.port;
  const response = transport === "rest"
    ? await fetch(base + "/query", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(args),
      })
    : await fetch(base + "/mcp", {
        method: "POST",
        headers: {
          "Content-Type": "application/json", Accept: "application/json, text/event-stream",
          "MCP-Protocol-Version": "2026-07-28", "Mcp-Method": "tools/call", "Mcp-Name": "query",
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call",
          params: { name: "query", arguments: args, _meta: meta } }),
      });
  const body = await response.json() as any;
  expect(response.status, JSON.stringify(body)).toBe(200);
  if (transport === "rest") expect(body.results.length).toBeGreaterThan(0);
  else {
    expect(body.error).toBeUndefined();
    expect(body.result.isError).not.toBe(true);
    expect(JSON.stringify(body.result.content)).toContain("sky.md");
  }
}

describe("standalone MCP reranking default", () => {
  test("keeps reranking enabled when the setting is absent", async () => {
    const rerank = vi.spyOn(LlamaCpp.prototype, "rerank").mockImplementation(async (_query, docs) => ({
      model: "synthetic-reranker", results: docs.map((doc, index) => ({ file: doc.file, index, score: 0.8 })),
    }));
    handle = await startMcpHttpServer(0, { dbPath, host: "127.0.0.1", quiet: true });
    await query("rest", "orion");
    await query("mcp", "nebula");
    expect(rerank).toHaveBeenCalledTimes(2);
  });

  test("rejects a misspelled server default before opening the listener", async () => {
    process.env.QMD_DEFAULT_RERANK = "flase";
    let failure: unknown;
    try { handle = await startMcpHttpServer(0, { dbPath, host: "127.0.0.1", quiet: true }); }
    catch (error) { failure = error; }
    expect(String(failure)).toContain("QMD_DEFAULT_RERANK");
  });

  test("defaults both transports to no rerank while honoring explicit overrides", async () => {
    process.env.QMD_DEFAULT_RERANK = "false";
    const rerank = vi.spyOn(LlamaCpp.prototype, "rerank").mockImplementation(async (_query, docs) => ({
      model: "synthetic-reranker", results: docs.map((doc, index) => ({ file: doc.file, index, score: 0.8 })),
    }));
    handle = await startMcpHttpServer(0, { dbPath, host: "127.0.0.1", quiet: true });
    process.env.QMD_DEFAULT_RERANK = "true"; // a running service keeps its startup policy
    await query("rest", "orion");
    await query("mcp", "nebula");
    expect(rerank).not.toHaveBeenCalled();
    await query("rest", "pulsar", true);
    await query("mcp", "galaxy", true);
    expect(rerank).toHaveBeenCalledTimes(2);
    await query("rest", "comet", false);
    await query("mcp", "meteor", false);
    expect(rerank).toHaveBeenCalledTimes(2);
  });
});
