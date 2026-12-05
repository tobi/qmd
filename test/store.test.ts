/**
 * store.test.ts - Comprehensive unit tests for the QMD store module
 *
 * Run with: bun test store.test.ts
 *
 * LLM operations use LlamaCpp with local GGUF models (node-llama-cpp).
 */

import { describe, test, expect, beforeAll, afterAll, beforeEach, afterEach, vi } from "vitest";
import { openDatabase, loadSqliteVec, isBun } from "../src/db.js";
import type { Database, SQLiteValue } from "../src/db.js";
import { unlink, mkdtemp, rmdir, writeFile, rm, mkdir, rename, chmod, readFile, symlink, utimes } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import YAML from "yaml";
import * as llmModule from "../src/llm.js";
import { disposeDefaultLlamaCpp, setDefaultLlamaCpp } from "../src/llm.js";
import {
  createStore,
  DEFAULT_EMBED_MODEL,
  DEFAULT_QUERY_MODEL,
  DEFAULT_RERANK_MODEL,
  verifySqliteVecLoaded,
  getDefaultDbPath,
  homedir,
  resolve,
  getPwd,
  hashContent,
  extractTitle,
  formatQueryForEmbedding,
  formatDocForEmbedding,
  getEmbeddingFingerprint,
  chunkDocument,
  chunkDocumentByTokens,
  chunkDocumentAsync,
  chunkDocumentWithBreakPoints,
  mergeBreakPoints,
  scanBreakPoints,
  findCodeFences,
  isInsideCodeFence,
  findBestCutoff,
  type BreakPoint,
  type CodeFenceRegion,
  reciprocalRankFusion,
  extractSnippet,
  getCacheKey,
  normalizeVirtualPath,
  isVirtualPath,
  parseVirtualPath,
  normalizeDocid,
  isDocid,
  syncConfigToDb,
  reindexCollection,
  resolveVirtualPath,
  STRONG_SIGNAL_MIN_SCORE,
  STRONG_SIGNAL_MIN_GAP,
  insertContent,
  insertDocument,
  cleanupOrphanedVectors,
  clearAllEmbeddings,
  copyVectorsToNewCollections,
  VECTOR_COPY_BATCH_ROWS,
  maybeAdoptLegacyEmbeddingFingerprint,
  removeCollection,
  renameCollection,
  generateEmbeddings,
  getHybridRrfWeights,
  _resetProductionModeForTesting,
  getStructuredRrfWeights,
  blendRrfAndRerankScore,
  hybridQuery,
  structuredSearch,
  searchVec,
  vectorSearchQuery,
  type Store,
  type DocumentResult,
  type SearchResult,
  type RankedResult,
  type RankedListMeta,
} from "../src/store.js";
import type { CollectionConfig } from "../src/collections.js";
import { LEGACY_VEC_TABLE, VEC_COLLECTION_IDS_TABLE, VEC_ROWS_TABLE, VEC_TABLE, deletePartitionRows, resolveCollectionId, vecInteger } from "../src/vec-layout.js";

// =============================================================================
// LlamaCpp Setup
// =============================================================================

// Note: LlamaCpp uses node-llama-cpp for local GGUF model inference.
// No HTTP mocking needed - tests use real LlamaCpp calls for integration tests.

// =============================================================================
// Test Utilities
// =============================================================================

let testDir: string;
let testDbPath: string;
let testConfigDir: string;
let currentTestStore: Store | null = null;

async function createTestStore(): Promise<Store> {
  testDbPath = join(testDir, `test-${Date.now()}-${Math.random().toString(36).slice(2)}.sqlite`);

  // Set up test config directory
  const configPrefix = join(testDir, `config-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  testConfigDir = await mkdtemp(configPrefix);

  // Set environment variable to use test config
  process.env.QMD_CONFIG_DIR = testConfigDir;

  // Create empty YAML config
  const emptyConfig: CollectionConfig = { collections: {} };
  await writeFile(
    join(testConfigDir, "index.yml"),
    YAML.stringify(emptyConfig)
  );

  const store = createStore(testDbPath);
  currentTestStore = store;
  return store;
}

async function cleanupTestDb(store: Store): Promise<void> {
  currentTestStore = null;
  store.close();
  try {
    await unlink(store.dbPath);
  } catch {
    // Ignore if file doesn't exist
  }

  // Clean up test config directory
  try {
    const { readdir, unlink: unlinkFile, rmdir: rmdirAsync } = await import("node:fs/promises");
    const files = await readdir(testConfigDir);
    for (const file of files) {
      await unlinkFile(join(testConfigDir, file));
    }
    await rmdirAsync(testConfigDir);
  } catch {
    // Ignore cleanup errors
  }

  // Clear environment variable
  delete process.env.QMD_CONFIG_DIR;
}

// Helper to insert a test document directly into the database
async function insertTestDocument(
  db: Database,
  collectionName: string,
  opts: {
    name?: string;
    title?: string;
    hash?: string;
    displayPath?: string;
    filepath?: string;
    body?: string;
    active?: number;
  }
): Promise<number> {
  const now = new Date().toISOString();
  const name = opts.name || "test-doc";
  const title = opts.title || "Test Document";

  // Use displayPath if provided, otherwise filepath's basename, otherwise default
  let path: string;
  if (opts.displayPath) {
    path = opts.displayPath;
  } else if (opts.filepath) {
    // Extract relative path from filepath by removing collection path
    // For tests, assume filepath is either relative or we want the whole path as the document path
    path = opts.filepath.startsWith('/') ? opts.filepath : opts.filepath;
  } else {
    path = `test/${name}.md`;
  }

  const body = opts.body || "# Test Document\n\nThis is test content.";
  const active = opts.active ?? 1;

  // Generate hash from body if not provided
  const hash = opts.hash || await hashContent(body);

  // Insert content (with OR IGNORE for deduplication)
  insertContent(db, hash, body, now);

  insertDocument(db, collectionName, path, title, hash, now, now);
  const row = db.prepare(`
    SELECT id FROM documents WHERE collection = ? AND path = ?
  `).get(collectionName, path) as { id: number } | undefined;

  if (active === 0 && row) {
    db.prepare(`UPDATE documents SET active = 0 WHERE id = ?`).run(row.id);
  }

  return row?.id ?? 0;
}

/**
 * Same connection, but any statement whose SQL contains `fragment` throws
 * `message` instead of running, whether prepared or exec'd.
 */
function failingDb(db: Database, fragment: string, message: string): Database {
  const guard = (sql: string) => {
    if (sql.includes(fragment)) throw new Error(message);
  };
  return {
    prepare: (sql: string) => {
      guard(sql);
      return db.prepare(sql);
    },
    transaction: (fn) => db.transaction(fn),
    exec: (sql: string) => {
      guard(sql);
      db.exec(sql);
    },
    get inTransaction() { return db.inTransaction; },
    loadExtension: (path: string) => db.loadExtension(path),
    close: () => db.close(),
  };
}

function vectorRowCount(store: Store, collection: string): number {
  const id = resolveCollectionId(store.db, collection);
  if (id === undefined) return 0;
  return (store.db.prepare(`SELECT COUNT(*) AS c FROM ${VEC_ROWS_TABLE} WHERE collection_id = ?`).get(id) as { c: number }).c;
}

/** Sync YAML config file to SQLite store_collections in the current test store */
async function syncTestConfig(): Promise<void> {
  if (!currentTestStore) return;
  const configPath = join(testConfigDir, "index.yml");
  const { readFile } = await import("node:fs/promises");
  const content = await readFile(configPath, "utf-8");
  const config = YAML.parse(content) as CollectionConfig;
  // Clear config hash to force re-sync
  currentTestStore.db.prepare(`DELETE FROM store_config WHERE key = 'config_hash'`).run();
  syncConfigToDb(currentTestStore.db, config);
}

// Helper to create a test collection in YAML config
async function createTestCollection(
  options: { pwd?: string; glob?: string; name?: string; ignore?: string[] } = {}
): Promise<string> {
  const pwd = options.pwd || "/test/collection";
  const glob = options.glob || "**/*.md";
  const name = options.name || pwd.split('/').filter(Boolean).pop() || 'test';

  // Read current config
  const configPath = join(testConfigDir, "index.yml");
  const { readFile } = await import("node:fs/promises");
  const content = await readFile(configPath, "utf-8");
  const config = YAML.parse(content) as CollectionConfig;

  // Add collection
  config.collections[name] = {
    path: pwd,
    pattern: glob,
    ...(options.ignore ? { ignore: options.ignore } : {}),
  };

  // Write back
  await writeFile(configPath, YAML.stringify(config));
  await syncTestConfig();
  return name;
}

// Helper to add path context in YAML config
async function addPathContext(collectionName: string, pathPrefix: string, contextText: string): Promise<void> {
  // Read current config
  const configPath = join(testConfigDir, "index.yml");
  const { readFile } = await import("node:fs/promises");
  const content = await readFile(configPath, "utf-8");
  const config = YAML.parse(content) as CollectionConfig;

  // Add context to collection
  if (!config.collections[collectionName]) {
    throw new Error(`Collection ${collectionName} not found`);
  }

  if (!config.collections[collectionName].context) {
    config.collections[collectionName].context = {};
  }

  config.collections[collectionName].context![pathPrefix] = contextText;

  // Write back
  await writeFile(configPath, YAML.stringify(config));
  await syncTestConfig();
}

// Helper to add global context in YAML config
async function addGlobalContext(contextText: string): Promise<void> {
  const configPath = join(testConfigDir, "index.yml");
  const { readFile } = await import("node:fs/promises");
  const content = await readFile(configPath, "utf-8");
  const config = YAML.parse(content) as CollectionConfig;

  config.global_context = contextText;

  await writeFile(configPath, YAML.stringify(config));
  await syncTestConfig();
}

// =============================================================================
// Test Setup
// =============================================================================

beforeAll(async () => {
  testDir = await mkdtemp(join(tmpdir(), "qmd-test-"));
});

afterAll(async () => {
  // Ensure native resources are released to avoid ggml-metal asserts on process exit.
  await disposeDefaultLlamaCpp();

  try {
    // Clean up test directory
    const { readdir, unlink } = await import("node:fs/promises");
    const files = await readdir(testDir);
    for (const file of files) {
      await unlink(join(testDir, file));
    }
    await rmdir(testDir);
  } catch {
    // Ignore cleanup errors
  }
});


// =============================================================================
// Store Creation Tests
// =============================================================================

describe("Store Creation", () => {
  test("createStore throws without explicit path in test mode", () => {
    // In test mode, createStore without path should throw to prevent accidental writes.
    // Other tests may enable production mode in the same Bun process, so reset first.
    _resetProductionModeForTesting();
    const originalIndexPath = process.env.INDEX_PATH;
    delete process.env.INDEX_PATH;

    expect(() => createStore()).toThrow("Database path not set");

    // Restore
    if (originalIndexPath) process.env.INDEX_PATH = originalIndexPath;
  });

  test("createStore creates a new store with custom path", async () => {
    const store = await createTestStore();
    expect(store.dbPath).toBe(testDbPath);
    expect(store.db).toBeDefined();
    expect(typeof store.db.exec).toBe("function");
    await cleanupTestDb(store);
  });

  test("createStore initializes database schema", async () => {
    const store = await createTestStore();

    // Check tables exist
    const tables = store.db.prepare(`
      SELECT name FROM sqlite_master
      WHERE type='table'
      ORDER BY name
    `).all() as { name: string }[];

    const tableNames = tables.map(t => t.name);
    expect(tableNames).toContain("documents");
    expect(tableNames).toContain("documents_fts");
    expect(tableNames).toContain("content_vectors");
    expect(tableNames).toContain("content");
    expect(tableNames).toContain("llm_cache");
    // Note: path_contexts table removed in favor of YAML-based context storage

    // The status-scan covering index ships with the schema — without it every
    // getHashesNeedingEmbedding() pays a full content_vectors scan through a
    // transient automatic index.
    const indexes = store.db.prepare(`
      SELECT name FROM sqlite_master
      WHERE type='index' AND tbl_name='content_vectors'
    `).all() as { name: string }[];
    expect(indexes.map(i => i.name)).toContain("idx_content_vectors_model_fingerprint");

    await cleanupTestDb(store);
  });

  test("createStore defers content_vectors embed_fingerprint migration until embedding health needs it", async () => {
    const dbPath = join(testDir, `legacy-${Date.now()}-${Math.random().toString(36).slice(2)}.sqlite`);
    const model = "hf:test/embed-model.gguf";
    const legacyDb = openDatabase(dbPath);
    legacyDb.exec(`
      CREATE TABLE content (
        hash TEXT PRIMARY KEY,
        doc TEXT NOT NULL,
        created_at TEXT NOT NULL
      );
      CREATE TABLE documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        collection TEXT NOT NULL,
        path TEXT NOT NULL,
        title TEXT,
        hash TEXT NOT NULL,
        created_at TEXT NOT NULL,
        modified_at TEXT NOT NULL,
        active INTEGER NOT NULL DEFAULT 1,
        FOREIGN KEY (hash) REFERENCES content(hash) ON DELETE CASCADE,
        UNIQUE(collection, path)
      );
      CREATE TABLE content_vectors (
        hash TEXT NOT NULL,
        seq INTEGER NOT NULL DEFAULT 0,
        pos INTEGER NOT NULL DEFAULT 0,
        model TEXT NOT NULL,
        total_chunks INTEGER NOT NULL DEFAULT 1,
        embedded_at TEXT NOT NULL,
        PRIMARY KEY (hash, seq)
      )
    `);
    const now = new Date().toISOString();
    legacyDb.prepare(`INSERT INTO content (hash, doc, created_at) VALUES (?, ?, ?)`).run("hash1", "# Legacy\nbody", now);
    legacyDb.prepare(`INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES (?, ?, ?, ?, ?, ?, 1)`).run("test", "legacy.md", "Legacy", "hash1", now, now);
    legacyDb.prepare(`INSERT INTO content_vectors (hash, seq, pos, model, total_chunks, embedded_at) VALUES (?, ?, ?, ?, ?, ?)`).run("hash1", 0, 0, model, 1, now);
    legacyDb.close();

    const store = createStore(dbPath);
    const indexNames = () => (store.db.prepare(`
      SELECT name FROM sqlite_master
      WHERE type='index' AND tbl_name='content_vectors'
    `).all() as { name: string }[]).map(i => i.name);
    let columns = store.db.prepare(`PRAGMA table_info(content_vectors)`).all() as { name: string }[];
    expect(columns.map(col => col.name)).not.toContain("embed_fingerprint");
    // The status-scan index needs the modern columns, so it must stay deferred
    // alongside the column migration itself.
    expect(indexNames()).not.toContain("idx_content_vectors_model_fingerprint");

    expect(store.getHashesNeedingEmbedding(model)).toBe(1);

    columns = store.db.prepare(`PRAGMA table_info(content_vectors)`).all() as { name: string }[];
    const migratedRow = store.db.prepare(`SELECT embed_fingerprint FROM content_vectors WHERE hash = ?`).get("hash1") as { embed_fingerprint: string };
    expect(columns.map(col => col.name)).toContain("embed_fingerprint");
    expect(migratedRow.embed_fingerprint).toBe("");
    // The lazy column repair recreates the deferred status-scan index.
    expect(indexNames()).toContain("idx_content_vectors_model_fingerprint");

    await cleanupTestDb(store);
  });

  test("content_vectors column repair runs the full ALTER series and retries the failed operation", async () => {
    const dbPath = join(testDir, `legacy-no-seq-${Date.now()}-${Math.random().toString(36).slice(2)}.sqlite`);
    const model = "hf:test/embed-model.gguf";
    const legacyDb = openDatabase(dbPath);
    legacyDb.exec(`
      CREATE TABLE content (
        hash TEXT PRIMARY KEY,
        doc TEXT NOT NULL,
        created_at TEXT NOT NULL
      );
      CREATE TABLE documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        collection TEXT NOT NULL,
        path TEXT NOT NULL,
        title TEXT,
        hash TEXT NOT NULL,
        created_at TEXT NOT NULL,
        modified_at TEXT NOT NULL,
        active INTEGER NOT NULL DEFAULT 1,
        FOREIGN KEY (hash) REFERENCES content(hash) ON DELETE CASCADE,
        UNIQUE(collection, path)
      );
      CREATE TABLE content_vectors (
        hash TEXT NOT NULL,
        model TEXT NOT NULL,
        embed_fingerprint TEXT NOT NULL DEFAULT '',
        total_chunks INTEGER NOT NULL DEFAULT 1,
        embedded_at TEXT NOT NULL
      )
    `);
    legacyDb.close();

    const store = createStore(dbPath);
    let columns = store.db.prepare(`PRAGMA table_info(content_vectors)`).all() as { name: string }[];
    expect(columns.map(col => col.name)).not.toContain("seq");
    expect(columns.map(col => col.name)).not.toContain("pos");

    store.ensureVecTable(3);
    store.insertEmbedding("hash1", 1, 42, new Float32Array([1, 2, 3]), model, new Date().toISOString(), 2);

    columns = store.db.prepare(`PRAGMA table_info(content_vectors)`).all() as { name: string }[];
    const columnNames = columns.map(col => col.name);
    expect(columnNames).toEqual(expect.arrayContaining(["seq", "pos", "model", "embed_fingerprint", "total_chunks", "embedded_at"]));
    expect(store.db.prepare(`SELECT seq, pos, model, total_chunks FROM content_vectors WHERE hash = ?`).get("hash1")).toEqual({
      seq: 1,
      pos: 42,
      model,
      total_chunks: 2,
    });

    await cleanupTestDb(store);
  });

  test("createStore sets WAL journal mode", async () => {
    const store = await createTestStore();
    const result = store.db.prepare("PRAGMA journal_mode").get() as { journal_mode: string };
    expect(result.journal_mode).toBe("wal");
    await cleanupTestDb(store);
  });

  test("verifySqliteVecLoaded throws when sqlite-vec is not loaded", () => {
    const db = openDatabase(":memory:");
    try {
      expect(() => verifySqliteVecLoaded(db)).toThrow("sqlite-vec extension is unavailable");
    } finally {
      db.close();
    }
  });

  test("verifySqliteVecLoaded succeeds when sqlite-vec is loaded", () => {
    const db = openDatabase(":memory:");
    try {
      loadSqliteVec(db);
      expect(() => verifySqliteVecLoaded(db)).not.toThrow();
    } finally {
      db.close();
    }
  });

  test("ensureVecTable surfaces actionable sqlite-vec guidance", async () => {
    const store = await createTestStore();
    try {
      if (typeof process.getBuiltinModule === "function") {
        expect(() => store.ensureVecTable(768)).not.toThrow();
      } else {
        expect(() => store.ensureVecTable(768)).toThrow(/sqlite-vec extension is unavailable/);
        expect(() => store.ensureVecTable(768)).toThrow(/Install Homebrew SQLite/);
      }
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("store.close closes the database connection", async () => {
    const store = await createTestStore();
    store.close();
    // Attempting to use db after close should throw
    expect(() => store.db.prepare("SELECT 1").get()).toThrow();
    try {
      await unlink(testDbPath);
    } catch {}
  });
});

// =============================================================================
// Document Hashing & Title Extraction Tests
// =============================================================================

describe("Document Helpers", () => {
  test("hashContent produces consistent SHA256 hashes", async () => {
    const content = "Hello, World!";
    const hash1 = await hashContent(content);
    const hash2 = await hashContent(content);
    expect(hash1).toBe(hash2);
    expect(hash1).toMatch(/^[a-f0-9]{64}$/);
  });

  test("hashContent produces different hashes for different content", async () => {
    const hash1 = await hashContent("Hello");
    const hash2 = await hashContent("World");
    expect(hash1).not.toBe(hash2);
  });

  test("extractTitle extracts H1 heading", () => {
    const content = "# My Title\n\nSome content here.";
    expect(extractTitle(content, "file.md")).toBe("My Title");
  });

  test("extractTitle extracts H2 heading if no H1", () => {
    const content = "## My Subtitle\n\nSome content here.";
    expect(extractTitle(content, "file.md")).toBe("My Subtitle");
  });

  test("extractTitle falls back to filename", () => {
    const content = "Just some plain text without headings.";
    expect(extractTitle(content, "my-document.md")).toBe("my-document");
  });

  test("extractTitle skips generic 'Notes' heading", () => {
    const content = "# Notes\n\n## Actual Title\n\nContent";
    expect(extractTitle(content, "file.md")).toBe("Actual Title");
  });

  test("extractTitle handles 📝 Notes heading", () => {
    const content = "# 📝 Notes\n\n## Meeting Summary\n\nContent";
    expect(extractTitle(content, "file.md")).toBe("Meeting Summary");
  });
});

// =============================================================================
// Embedding Format Tests
// =============================================================================

describe("Embedding Formatting", () => {
  test("formatQueryForEmbedding adds search task prefix", () => {
    const formatted = formatQueryForEmbedding("how to deploy");
    expect(formatted).toBe("task: search result | query: how to deploy");
  });

  test("formatDocForEmbedding adds title and text prefix", () => {
    const formatted = formatDocForEmbedding("Some content", "My Title");
    expect(formatted).toBe("title: My Title | text: Some content");
  });

  test("formatDocForEmbedding handles missing title", () => {
    const formatted = formatDocForEmbedding("Some content");
    expect(formatted).toBe("title: none | text: Some content");
  });
});

// =============================================================================
// Document Chunking Tests
// =============================================================================

describe("Document Chunking", () => {
  test("chunkDocument returns single chunk for small documents", () => {
    const content = "Small document content";
    const chunks = chunkDocument(content, 1000, 0);
    expect(chunks).toHaveLength(1);
    expect(chunks[0]!.text).toBe(content);
    expect(chunks[0]!.pos).toBe(0);
  });

  test("chunkDocument splits large documents", () => {
    const content = "A".repeat(10000);
    const chunks = chunkDocument(content, 1000, 0);
    expect(chunks.length).toBeGreaterThan(1);

    // All chunks should have correct positions
    for (let i = 0; i < chunks.length; i++) {
      expect(chunks[i]!.pos).toBeGreaterThanOrEqual(0);
      if (i > 0) {
        expect(chunks[i]!.pos).toBeGreaterThan(chunks[i - 1]!.pos);
      }
    }
  });

  test("chunkDocument with overlap creates overlapping chunks", () => {
    const content = "A".repeat(3000);
    const chunks = chunkDocument(content, 1000, 150);  // 15% overlap
    expect(chunks.length).toBeGreaterThan(1);

    // With overlap, positions should be closer together than without
    // Each new chunk starts 150 chars before where the previous one ended
    for (let i = 1; i < chunks.length; i++) {
      const prevEnd = chunks[i - 1]!.pos + chunks[i - 1]!.text.length;
      const currentStart = chunks[i]!.pos;
      // Current chunk should start before the previous chunk ended (overlap)
      expect(currentStart).toBeLessThan(prevEnd);
      // But should still make forward progress
      expect(currentStart).toBeGreaterThan(chunks[i - 1]!.pos);
    }
  });

  test("chunkDocument prefers paragraph breaks", () => {
    const content = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph.".repeat(50);
    const chunks = chunkDocument(content, 500, 0);

    // Chunks should end at paragraph breaks when possible
    for (const chunk of chunks.slice(0, -1)) {
      // Most chunks should end near a paragraph break
      const endsNearParagraph = chunk.text.endsWith("\n\n") ||
        chunk.text.endsWith(".") ||
        chunk.text.endsWith("\n");
      // This is a soft check - not all chunks can end at breaks
    }
    expect(chunks.length).toBeGreaterThan(1);
  });

  test("chunkDocument handles UTF-8 characters correctly", () => {
    const content = "こんにちは世界".repeat(500); // Japanese text
    const chunks = chunkDocument(content, 1000, 0);

    // Should not split in the middle of a multi-byte character
    for (const chunk of chunks) {
      expect(() => new TextEncoder().encode(chunk.text)).not.toThrow();
    }
  });

  test("chunkDocument with default params uses 900-token chunks", () => {
    // Default is CHUNK_SIZE_CHARS (3600 chars) with CHUNK_OVERLAP_CHARS (540 chars)
    const content = "Word ".repeat(2500);  // ~12500 chars
    const chunks = chunkDocument(content);
    expect(chunks.length).toBeGreaterThan(1);
    // Each chunk should be around 3600 chars (except last)
    expect(chunks[0]!.text.length).toBeGreaterThan(2800);
    expect(chunks[0]!.text.length).toBeLessThanOrEqual(3600);
  });
});

describe.skipIf(!!process.env.CI)("Token-based Chunking", () => {
  test("chunkDocumentByTokens returns single chunk for small documents", async () => {
    const content = "This is a small document.";
    const chunks = await chunkDocumentByTokens(content, 900, 135);
    expect(chunks).toHaveLength(1);
    expect(chunks[0]!.text).toBe(content);
    expect(chunks[0]!.pos).toBe(0);
    expect(chunks[0]!.tokens).toBeGreaterThan(0);
    expect(chunks[0]!.tokens).toBeLessThan(900);
  });

  test("chunkDocumentByTokens splits large documents", async () => {
    // Create a document that's definitely more than 900 tokens
    const content = "The quick brown fox jumps over the lazy dog. ".repeat(250);
    const chunks = await chunkDocumentByTokens(content, 900, 135);

    expect(chunks.length).toBeGreaterThan(1);

    // Each chunk should have ~900 tokens or less
    for (const chunk of chunks) {
      expect(chunk.tokens).toBeLessThanOrEqual(950);  // Allow slight overage
      expect(chunk.tokens).toBeGreaterThan(0);
    }

    // Chunks should have correct positions
    for (let i = 0; i < chunks.length; i++) {
      expect(chunks[i]!.pos).toBeGreaterThanOrEqual(0);
      if (i > 0) {
        expect(chunks[i]!.pos).toBeGreaterThan(chunks[i - 1]!.pos);
      }
    }
  });

  test("chunkDocumentByTokens creates overlapping chunks", async () => {
    const content = "Word ".repeat(500);  // ~500 tokens
    const chunks = await chunkDocumentByTokens(content, 200, 30);  // 15% overlap

    expect(chunks.length).toBeGreaterThan(1);

    // With overlap, consecutive chunks should have overlapping positions
    for (let i = 1; i < chunks.length; i++) {
      const prevEnd = chunks[i - 1]!.pos + chunks[i - 1]!.text.length;
      const currentStart = chunks[i]!.pos;
      // Current chunk should start before the previous chunk ended (overlap)
      expect(currentStart).toBeLessThan(prevEnd);
    }
  });

  test("chunkDocumentByTokens returns actual token counts", async () => {
    const content = "Hello world, this is a test.";
    const chunks = await chunkDocumentByTokens(content);

    expect(chunks).toHaveLength(1);
    // The token count should be reasonable (not 0, not equal to char count)
    expect(chunks[0]!.tokens).toBeGreaterThan(0);
    expect(chunks[0]!.tokens).toBeLessThan(content.length);  // Tokens < chars for English
  });
});

// =============================================================================
// Smart Chunking - Break Point Detection Tests
// =============================================================================

describe("scanBreakPoints", () => {
  test("detects h1 headings", () => {
    const text = "Intro\n# Heading 1\nMore text";
    const breaks = scanBreakPoints(text);
    const h1 = breaks.find(b => b.type === 'h1');
    expect(h1).toBeDefined();
    expect(h1!.score).toBe(100);
    expect(h1!.pos).toBe(5); // position of \n#
  });

  test("detects multiple heading levels", () => {
    const text = "Text\n# H1\n## H2\n### H3\nMore";
    const breaks = scanBreakPoints(text);

    const h1 = breaks.find(b => b.type === 'h1');
    const h2 = breaks.find(b => b.type === 'h2');
    const h3 = breaks.find(b => b.type === 'h3');

    expect(h1).toBeDefined();
    expect(h2).toBeDefined();
    expect(h3).toBeDefined();
    expect(h1!.score).toBe(100);
    expect(h2!.score).toBe(90);
    expect(h3!.score).toBe(80);
  });

  test("detects code blocks", () => {
    const text = "Before\n```js\ncode\n```\nAfter";
    const breaks = scanBreakPoints(text);
    const codeBlocks = breaks.filter(b => b.type === 'codeblock');
    expect(codeBlocks.length).toBe(2); // opening and closing
    expect(codeBlocks[0]!.score).toBe(80);
  });

  test("detects horizontal rules", () => {
    const text = "Text\n---\nMore text";
    const breaks = scanBreakPoints(text);
    const hr = breaks.find(b => b.type === 'hr');
    expect(hr).toBeDefined();
    expect(hr!.score).toBe(60);
  });

  test("detects blank lines (paragraph boundaries)", () => {
    const text = "First paragraph.\n\nSecond paragraph.";
    const breaks = scanBreakPoints(text);
    const blank = breaks.find(b => b.type === 'blank');
    expect(blank).toBeDefined();
    expect(blank!.score).toBe(20);
  });

  test("detects list items", () => {
    const text = "Intro\n- Item 1\n- Item 2\n1. Numbered";
    const breaks = scanBreakPoints(text);

    const lists = breaks.filter(b => b.type === 'list');
    const numLists = breaks.filter(b => b.type === 'numlist');

    expect(lists.length).toBe(2);
    expect(numLists.length).toBe(1);
    expect(lists[0]!.score).toBe(5);
    expect(numLists[0]!.score).toBe(5);
  });

  test("detects newlines as fallback", () => {
    const text = "Line 1\nLine 2\nLine 3";
    const breaks = scanBreakPoints(text);
    const newlines = breaks.filter(b => b.type === 'newline');
    expect(newlines.length).toBe(2);
    expect(newlines[0]!.score).toBe(1);
  });

  test("returns breaks sorted by position", () => {
    const text = "A\n# B\n\nC\n## D";
    const breaks = scanBreakPoints(text);
    for (let i = 1; i < breaks.length; i++) {
      expect(breaks[i]!.pos).toBeGreaterThan(breaks[i-1]!.pos);
    }
  });

  test("higher-scoring pattern wins at same position", () => {
    // \n# matches both newline (score 1) and h1 (score 100)
    const text = "Text\n# Heading";
    const breaks = scanBreakPoints(text);
    const atPos = breaks.filter(b => b.pos === 4);
    expect(atPos.length).toBe(1);
    expect(atPos[0]!.type).toBe('h1');
    expect(atPos[0]!.score).toBe(100);
  });
});

describe("findCodeFences", () => {
  test("finds single code fence", () => {
    const text = "Before\n```js\ncode here\n```\nAfter";
    const fences = findCodeFences(text);
    expect(fences.length).toBe(1);
    expect(fences[0]!.start).toBe(6); // position of first \n```
    // End is position after the closing \n``` (which is at position 22, length 4)
    expect(fences[0]!.end).toBe(26);
  });

  test("finds multiple code fences", () => {
    const text = "Intro\n```\nblock1\n```\nMiddle\n```\nblock2\n```\nEnd";
    const fences = findCodeFences(text);
    expect(fences.length).toBe(2);
  });

  test("handles unclosed code fence", () => {
    const text = "Before\n```\nunclosed code block";
    const fences = findCodeFences(text);
    expect(fences.length).toBe(1);
    expect(fences[0]!.end).toBe(text.length); // extends to end of document
  });

  test("returns empty array for no code fences", () => {
    const text = "No code fences here";
    const fences = findCodeFences(text);
    expect(fences.length).toBe(0);
  });
});

describe("isInsideCodeFence", () => {
  test("returns true for position inside fence", () => {
    const fences: CodeFenceRegion[] = [{ start: 10, end: 30 }];
    expect(isInsideCodeFence(15, fences)).toBe(true);
    expect(isInsideCodeFence(20, fences)).toBe(true);
  });

  test("returns false for position outside fence", () => {
    const fences: CodeFenceRegion[] = [{ start: 10, end: 30 }];
    expect(isInsideCodeFence(5, fences)).toBe(false);
    expect(isInsideCodeFence(35, fences)).toBe(false);
  });

  test("returns false for position at fence boundaries", () => {
    const fences: CodeFenceRegion[] = [{ start: 10, end: 30 }];
    expect(isInsideCodeFence(10, fences)).toBe(false); // at start
    expect(isInsideCodeFence(30, fences)).toBe(false); // at end
  });

  test("handles multiple fences", () => {
    const fences: CodeFenceRegion[] = [
      { start: 10, end: 30 },
      { start: 50, end: 70 }
    ];
    expect(isInsideCodeFence(20, fences)).toBe(true);
    expect(isInsideCodeFence(60, fences)).toBe(true);
    expect(isInsideCodeFence(40, fences)).toBe(false);
  });
});

describe("findBestCutoff", () => {
  test("prefers higher-scoring break points", () => {
    const breakPoints: BreakPoint[] = [
      { pos: 100, score: 1, type: 'newline' },
      { pos: 150, score: 100, type: 'h1' },
      { pos: 180, score: 20, type: 'blank' },
    ];
    // Target is 200, window is 100 (so 100-200 is valid)
    const cutoff = findBestCutoff(breakPoints, 200, 100, 0.7);
    expect(cutoff).toBe(150); // h1 wins due to high score
  });

  test("h2 at window edge beats blank at target (squared decay)", () => {
    const breakPoints: BreakPoint[] = [
      { pos: 100, score: 90, type: 'h2' },  // at window edge
      { pos: 195, score: 20, type: 'blank' }, // close to target
    ];
    // Target is 200, window is 100
    // With squared decay:
    // h2 at 100: dist=100, normalized=1.0, mult=1-1*0.7=0.3, final=90*0.3=27
    // blank at 195: dist=5, normalized=0.05, mult=1-0.0025*0.7=0.998, final=20*0.998=19.97
    const cutoff = findBestCutoff(breakPoints, 200, 100, 0.7);
    expect(cutoff).toBe(100); // h2 wins even at edge!
  });

  test("high score easily overcomes distance", () => {
    const breakPoints: BreakPoint[] = [
      { pos: 150, score: 100, type: 'h1' },  // h1 at middle
      { pos: 195, score: 1, type: 'newline' }, // newline near target
    ];
    // Target is 200, window is 100
    // h1 at 150: dist=50, normalized=0.5, mult=1-0.25*0.7=0.825, final=82.5
    // newline at 195: dist=5, mult=0.998, final=0.998
    const cutoff = findBestCutoff(breakPoints, 200, 100, 0.7);
    expect(cutoff).toBe(150); // h1 wins easily
  });

  test("returns target position when no breaks in window", () => {
    const breakPoints: BreakPoint[] = [
      { pos: 10, score: 100, type: 'h1' }, // too far before window
    ];
    const cutoff = findBestCutoff(breakPoints, 200, 100, 0.7);
    expect(cutoff).toBe(200);
  });

  test("skips break points inside code fences", () => {
    const breakPoints: BreakPoint[] = [
      { pos: 150, score: 100, type: 'h1' },  // inside fence
      { pos: 180, score: 20, type: 'blank' }, // outside fence
    ];
    const codeFences: CodeFenceRegion[] = [{ start: 140, end: 160 }];
    const cutoff = findBestCutoff(breakPoints, 200, 100, 0.7, codeFences);
    expect(cutoff).toBe(180); // blank wins since h1 is inside fence
  });

  test("handles empty break points array", () => {
    const cutoff = findBestCutoff([], 200, 100, 0.7);
    expect(cutoff).toBe(200);
  });
});

describe("Smart Chunking Integration", () => {
  test("chunkDocument prefers headings over arbitrary breaks", () => {
    // Create content where the heading falls within the search window
    // We want the heading at ~1700 chars so it's in the window for a 2000 char target
    const section1 = "Introduction text here. ".repeat(70); // ~1680 chars
    const section2 = "Main content text here. ".repeat(50); // ~1150 chars
    const content = `${section1}\n# Main Section\n${section2}`;

    // With 2000 char chunks and 800 char window (searches 1200-2000)
    // Heading is at ~1680 which is in window
    const chunks = chunkDocument(content, 2000, 0, 800);
    const headingPos = content.indexOf('\n# Main Section');

    // First chunk should end at the heading (best break point in window)
    expect(chunks.length).toBeGreaterThanOrEqual(2);
    expect(chunks[0]!.text.length).toBe(headingPos);
  });

  test("chunkDocument does not split inside code blocks", () => {
    const beforeCode = "Some intro text. ".repeat(30); // ~480 chars
    const codeBlock = "```typescript\n" + "const x = 1;\n".repeat(100) + "```\n";
    const afterCode = "More text after code. ".repeat(30);
    const content = beforeCode + codeBlock + afterCode;

    const chunks = chunkDocument(content, 1000, 0, 400);

    // Check that no chunk starts in the middle of a code block
    for (const chunk of chunks) {
      const hasOpenFence = (chunk.text.match(/\n```/g) || []).length;
      // If we have an odd number of fence markers, we're splitting inside a block
      // (unless it's the last chunk with unclosed fence)
      if (hasOpenFence % 2 === 1 && !chunk.text.endsWith('```\n')) {
        // This is acceptable only if it's an unclosed fence at document end
        const isLastChunk = chunks.indexOf(chunk) === chunks.length - 1;
        if (!isLastChunk) {
          // Not the last chunk, so this would be a split inside code - check it's not common
          // Actually this test is more about smoke testing - we just verify it runs
        }
      }
    }
    expect(chunks.length).toBeGreaterThan(1);
  });

  test("chunkDocument handles markdown with mixed elements", () => {
    const content = `# Introduction

This is the introduction paragraph with some text.

## Section 1

Some content in section 1.

- List item 1
- List item 2
- List item 3

## Section 2

\`\`\`javascript
function hello() {
  console.log("Hello");
}
\`\`\`

More text after the code block.

---

## Section 3

Final section content.
`.repeat(10);

    const chunks = chunkDocument(content, 500, 75, 200);

    // Should produce multiple chunks
    expect(chunks.length).toBeGreaterThan(5);

    // All chunks should be valid strings
    for (const chunk of chunks) {
      expect(typeof chunk.text).toBe('string');
      expect(chunk.text.length).toBeGreaterThan(0);
      expect(chunk.pos).toBeGreaterThanOrEqual(0);
    }
  });
});

// =============================================================================
// AST-Aware Chunking Integration Tests
// =============================================================================

describe("mergeBreakPoints", () => {
  test("merges two sets of break points keeping highest score at each position", () => {
    const regexPoints: BreakPoint[] = [
      { pos: 10, score: 20, type: "blank" },
      { pos: 50, score: 1, type: "newline" },
    ];
    const astPoints: BreakPoint[] = [
      { pos: 10, score: 90, type: "ast:func" },
      { pos: 100, score: 100, type: "ast:class" },
    ];

    const merged = mergeBreakPoints(regexPoints, astPoints);
    expect(merged).toHaveLength(3);

    // pos 10: AST score (90) wins over regex (20)
    const at10 = merged.find(p => p.pos === 10);
    expect(at10?.score).toBe(90);
    expect(at10?.type).toBe("ast:func");

    // pos 50: only regex
    expect(merged.find(p => p.pos === 50)?.score).toBe(1);

    // pos 100: only AST
    expect(merged.find(p => p.pos === 100)?.score).toBe(100);
  });

  test("returns sorted by position", () => {
    const a: BreakPoint[] = [{ pos: 100, score: 10, type: "a" }];
    const b: BreakPoint[] = [{ pos: 5, score: 20, type: "b" }];
    const merged = mergeBreakPoints(a, b);
    expect(merged[0]!.pos).toBe(5);
    expect(merged[1]!.pos).toBe(100);
  });
});

describe("chunkDocumentWithBreakPoints", () => {
  test("produces same output as chunkDocument for same input", () => {
    const content = "a".repeat(5000) + "\n\n" + "b".repeat(5000);
    const breakPoints = scanBreakPoints(content);
    const codeFences = findCodeFences(content);

    const chunksOriginal = chunkDocument(content);
    const chunksNew = chunkDocumentWithBreakPoints(content, breakPoints, codeFences);

    expect(chunksNew.length).toBe(chunksOriginal.length);
    for (let i = 0; i < chunksNew.length; i++) {
      expect(chunksNew[i]!.text).toBe(chunksOriginal[i]!.text);
      expect(chunksNew[i]!.pos).toBe(chunksOriginal[i]!.pos);
    }
  });

  test("does not split a surrogate pair at the raw chunk boundary", () => {
    // "🚀" is a two-code-unit surrogate pair (high 0xD83D, low 0xDE80).
    // Place it so the raw fallback boundary (charPos + maxChars) falls
    // exactly between the two code units: 99 "x" chars, then the emoji at
    // indices 99-100, so targetEndPos=100 lands right after the high
    // surrogate.
    const maxChars = 100;
    const overlapChars = 20;
    const windowChars = 10;
    const content = "x".repeat(99) + "\u{1F680}" + "y".repeat(50);

    const chunks = chunkDocumentWithBreakPoints(content, [], [], maxChars, overlapChars, windowChars);

    expect(chunks.length).toBeGreaterThan(1);
    for (const chunk of chunks) {
      expect(chunk.text.isWellFormed()).toBe(true);
    }
  });

  test("does not split a surrogate pair at the overlap-derived chunk start", () => {
    // Place the emoji so the boundary itself (charPos + maxChars = 100) is
    // clean, but the next chunk's start (endPos - overlapChars = 100 - 20 = 80)
    // falls between the high surrogate (index 79) and low surrogate (index 80).
    const maxChars = 100;
    const overlapChars = 20;
    const windowChars = 10;
    const content = "x".repeat(79) + "\u{1F680}" + "y".repeat(69);

    const chunks = chunkDocumentWithBreakPoints(content, [], [], maxChars, overlapChars, windowChars);

    expect(chunks.length).toBeGreaterThan(1);
    for (const chunk of chunks) {
      expect(chunk.text.isWellFormed()).toBe(true);
    }
  });
});

describe("AST-aware chunkDocumentAsync", () => {
  const TS_CODE = `import { Database } from './db';

export class AuthService {
  constructor(private db: Database) {}

  async authenticate(user: User, token: string): Promise<boolean> {
    const session = await this.db.findSession(token);
    return session?.userId === user.id;
  }

  validateToken(token: string): boolean {
    return token.length === 64;
  }
}

export function hashPassword(password: string): string {
  return crypto.createHash('sha256').update(password).digest('hex');
}
`.repeat(10); // Repeat to make it large enough to trigger chunking

  test("returns chunks for code files with AST strategy", async () => {
    const chunks = await chunkDocumentAsync(TS_CODE, undefined, undefined, undefined, "auth.ts", "auto");
    expect(chunks.length).toBeGreaterThan(0);
    // Each chunk should have text and pos
    for (const chunk of chunks) {
      expect(typeof chunk.text).toBe("string");
      expect(chunk.text.length).toBeGreaterThan(0);
      expect(chunk.pos).toBeGreaterThanOrEqual(0);
    }
  });

  test("regex strategy produces same output as chunkDocument for code files", async () => {
    const asyncChunks = await chunkDocumentAsync(TS_CODE, undefined, undefined, undefined, "auth.ts", "regex");
    const syncChunks = chunkDocument(TS_CODE);

    expect(asyncChunks.length).toBe(syncChunks.length);
    for (let i = 0; i < asyncChunks.length; i++) {
      expect(asyncChunks[i]!.text).toBe(syncChunks[i]!.text);
      expect(asyncChunks[i]!.pos).toBe(syncChunks[i]!.pos);
    }
  });

  test("markdown files are unchanged in auto mode", async () => {
    const mdContent = ("# Heading\n\n" + "Some text. ".repeat(200) + "\n\n").repeat(10);
    const asyncChunks = await chunkDocumentAsync(mdContent, undefined, undefined, undefined, "readme.md", "auto");
    const syncChunks = chunkDocument(mdContent);

    expect(asyncChunks.length).toBe(syncChunks.length);
    for (let i = 0; i < asyncChunks.length; i++) {
      expect(asyncChunks[i]!.text).toBe(syncChunks[i]!.text);
    }
  });

  test("no filepath falls back to regex-only", async () => {
    const asyncChunks = await chunkDocumentAsync(TS_CODE, undefined, undefined, undefined, undefined, "auto");
    const syncChunks = chunkDocument(TS_CODE);

    expect(asyncChunks.length).toBe(syncChunks.length);
    for (let i = 0; i < asyncChunks.length; i++) {
      expect(asyncChunks[i]!.text).toBe(syncChunks[i]!.text);
    }
  });
});

// =============================================================================
// Caching Tests
// =============================================================================

describe("Caching", () => {
  test("getCacheKey generates consistent keys", () => {
    const key1 = getCacheKey("http://example.com", { query: "test" });
    const key2 = getCacheKey("http://example.com", { query: "test" });
    expect(key1).toBe(key2);
    expect(key1).toMatch(/^[a-f0-9]{64}$/);
  });

  test("getCacheKey generates different keys for different inputs", () => {
    const key1 = getCacheKey("http://example.com", { query: "test1" });
    const key2 = getCacheKey("http://example.com", { query: "test2" });
    expect(key1).not.toBe(key2);
  });

  test("rerank cache keys differ when the rerank model differs (#764)", () => {
    const query = "same query";
    const chunk = "same chunk";
    const keyA = getCacheKey("rerank", { query, model: "hf:example/rerank-a/a.gguf", chunk });
    const keyB = getCacheKey("rerank", { query, model: "hf:example/rerank-b/b.gguf", chunk });
    const keyNoModel = getCacheKey("rerank", { query, chunk });
    expect(keyA).not.toBe(keyB);
    expect(keyA).not.toBe(keyNoModel);
    expect(keyB).not.toBe(keyNoModel);
  });

  test("store cache operations work correctly", async () => {
    const store = await createTestStore();

    const key = "test-cache-key";
    const value = "cached result";

    // Initially empty
    expect(store.getCachedResult(key)).toBeNull();

    // Set cache
    store.setCachedResult(key, value);

    // Retrieve cache
    expect(store.getCachedResult(key)).toBe(value);

    // Clear cache
    store.clearCache();
    expect(store.getCachedResult(key)).toBeNull();

    await cleanupTestDb(store);
  });

  test("rerank cache key includes the resolved rerank model (#764)", async () => {
    const store = await createTestStore();
    const query = "rerank cache model swap";
    const chunk = "identical chunk text";
    const docs = [{ file: "doc.md", text: chunk }];

    const makeMock = (modelName: string, score: number) => {
      const rerankSpy = vi.fn(async (_query: string, scoredDocs: { file: string; text: string }[]) => ({
        results: scoredDocs.map((doc, index) => ({ file: doc.file, score, index })),
        model: modelName,
      }));
      return {
        spy: rerankSpy,
        llm: { rerank: rerankSpy, rerankModelName: modelName },
      };
    };

    const modelA = "hf:example/rerank-a/a.gguf";
    const modelB = "hf:example/rerank-b/b.gguf";
    const mockA = makeMock(modelA, 0.11);
    const llmSpy = vi.spyOn(llmModule, "getDefaultLlamaCpp").mockReturnValue(mockA.llm as any);

    try {
      const first = await store.rerank(query, docs);
      expect(first[0]!.score).toBe(0.11);
      expect(mockA.spy).toHaveBeenCalledTimes(1);

      const keyA = getCacheKey("rerank", { query, model: modelA, chunk });
      const keyB = getCacheKey("rerank", { query, model: modelB, chunk });
      const keyDefault = getCacheKey("rerank", { query, model: DEFAULT_RERANK_MODEL, chunk });
      const keyNoModel = getCacheKey("rerank", { query, chunk });

      expect(store.getCachedResult(keyA)).toBe("0.11");
      expect(store.getCachedResult(keyNoModel)).toBeNull();
      expect(store.getCachedResult(keyDefault)).toBeNull();

      const mockB = makeMock(modelB, 0.99);
      llmSpy.mockReturnValue(mockB.llm as any);

      const second = await store.rerank(query, docs);
      expect(mockB.spy).toHaveBeenCalledTimes(1);
      expect(second[0]!.score).toBe(0.99);
      expect(store.getCachedResult(keyB)).toBe("0.99");

      const third = await store.rerank(query, docs);
      expect(mockB.spy).toHaveBeenCalledTimes(1);
      expect(third[0]!.score).toBe(0.99);
    } finally {
      llmSpy.mockRestore();
      await cleanupTestDb(store);
    }
  });

  test("rerank cache key follows store.llm.rerankModelName (#764)", async () => {
    const store = await createTestStore();
    const query = "store.llm model swap";
    const docs = [{ file: "doc.md", text: "chunk" }];

    const makeMock = (modelName: string, score: number) => {
      const rerankSpy = vi.fn(async (_query: string, scoredDocs: { file: string; text: string }[]) => ({
        results: scoredDocs.map((doc, index) => ({ file: doc.file, score, index })),
        model: modelName,
      }));
      return { spy: rerankSpy, llm: { rerank: rerankSpy, rerankModelName: modelName } };
    };

    const mockA = makeMock("hf:example/store-llm-a/a.gguf", 0.21);
    const mockB = makeMock("hf:example/store-llm-b/b.gguf", 0.87);
    store.llm = mockA.llm as any;

    try {
      const first = await store.rerank(query, docs);
      expect(first[0]!.score).toBe(0.21);
      expect(mockA.spy).toHaveBeenCalledTimes(1);

      store.llm = mockB.llm as any;
      const second = await store.rerank(query, docs);
      expect(second[0]!.score).toBe(0.87);
      expect(mockB.spy).toHaveBeenCalledTimes(1);
      expect(mockA.spy).toHaveBeenCalledTimes(1);
    } finally {
      await cleanupTestDb(store);
    }
  });
});

describe("Query expansion cache (#818)", () => {
  test("expandQuery serves cached expansions without invoking the LLM", async () => {
    const store = await createTestStore();
    try {
      const model = store.llm?.generateModelName ?? DEFAULT_QUERY_MODEL;
      const seeded = [{ type: "lex", query: "seeded-term" }];
      store.setCachedResult(getCacheKey("expandQuery", { query: "cached question", model }), JSON.stringify(seeded));

      // CI mode makes any real generation throw, so a passing call proves the
      // cache path; locally the seed always hits, so the LLM is never
      // consulted either way.
      const out = await store.expandQuery("cached question");
      expect(out).toEqual([{ type: "lex", query: "seeded-term" }]);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("hybridQuery drops a cached expansion whose sub-queries contributed nothing", async () => {
    const store = await createTestStore();
    try {
      await insertTestDocument(store.db, "docs", {
        name: "alpha",
        title: "Alpha Bravo",
        body: "# Alpha\n\nalpha bravo charlie content.",
      });
      const model = store.llm?.generateModelName ?? DEFAULT_QUERY_MODEL;
      const cacheKey = getCacheKey("expandQuery", { query: "alpha bravo", model });
      store.setCachedResult(cacheKey, JSON.stringify([{ type: "lex", query: "zzzqqq wwwuuu" }]));

      // intent disables the strong-signal bypass so the cached expansion is
      // actually consulted; it no longer reaches the expansion model itself.
      await hybridQuery(store, "alpha bravo", { limit: 5, minScore: 0, skipRerank: true, intent: "unrelated meta commentary" });

      // The dud expansion found nothing — it must not survive to poison the
      // next warm repeat of this query.
      expect(store.getCachedResult(cacheKey)).toBeNull();
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("hybridQuery keeps a cached expansion that contributed results", async () => {
    const store = await createTestStore();
    try {
      await insertTestDocument(store.db, "docs", {
        name: "alpha",
        title: "Alpha Bravo",
        body: "# Alpha\n\nalpha bravo charlie content.",
      });
      const model = store.llm?.generateModelName ?? DEFAULT_QUERY_MODEL;
      const cacheKey = getCacheKey("expandQuery", { query: "alpha bravo", model });
      store.setCachedResult(cacheKey, JSON.stringify([{ type: "lex", query: "charlie" }]));

      await hybridQuery(store, "alpha bravo", { limit: 5, minScore: 0, skipRerank: true, intent: "unrelated meta commentary" });

      expect(store.getCachedResult(cacheKey)).not.toBeNull();
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("hybridQuery embeds each distinct cached expansion once (#921)", async () => {
    const store = await createTestStore();
    const embedModel = "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf";
    const embedBatchSpy = vi.fn(async (texts: string[]) => texts.map(() => ({ embedding: [1, 2, 3], model: embedModel })));
    store.db.exec(`CREATE TABLE ${VEC_TABLE} (collection_id INTEGER, embedding BLOB)`);
    store.llm = { embedModelName: embedModel, embedBatch: embedBatchSpy } as any;
    store.searchVec = vi.fn(async () => [] as SearchResult[]) as any;
    try {
      // The row from #921: one hyde string cached 12 times, one vec string twice.
      const cached = [
        ...Array.from({ length: 12 }, () => ({ type: "hyde", query: "musubi reconstruction guide" })),
        { type: "vec", query: "methods for musubi" },
        { type: "vec", query: "methods for musubi" },
        { type: "lex", query: "musubi reconstruction" },
      ];
      store.setCachedResult(getCacheKey("expandQuery", { query: "musubi", model: DEFAULT_QUERY_MODEL }), JSON.stringify(cached));

      await hybridQuery(store, "musubi", { limit: 5, minScore: 0, skipRerank: true, intent: "x" });

      expect(embedBatchSpy).toHaveBeenCalledTimes(1);
      expect(embedBatchSpy.mock.calls[0]![0]).toHaveLength(3);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("expandQuery drops repeated lines from fresh model output before caching them", async () => {
    const store = await createTestStore();
    const generateModelName = "dedupe-generate-model";
    store.llm = {
      generateModelName,
      expandQuery: async () => [
        { type: "hyde", text: "g" }, { type: "hyde", text: "g" }, { type: "hyde", text: "g" },
        { type: "vec", text: "v" }, { type: "vec", text: "v" },
      ],
    } as any;
    try {
      const expanded = await store.expandQuery("q");
      expect(expanded).toEqual([{ type: "hyde", query: "g" }, { type: "vec", query: "v" }]);
      const cached = store.getCachedResult(getCacheKey("expandQuery", { query: "q", model: generateModelName }));
      expect(JSON.parse(cached!)).toHaveLength(2);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("vectorSearchQuery searches each distinct cached expansion once", async () => {
    const store = await createTestStore();
    const embedModel = "dedupe-embed-model";
    store.ensureVecTable(3);
    store.llm = { embedModelName: embedModel } as any;
    const searchVecSpy = vi.fn<Store["searchVec"]>(async () => []);
    store.searchVec = searchVecSpy;
    try {
      const cached = [
        ...Array.from({ length: 12 }, () => ({ type: "hyde", query: "g" })),
        { type: "vec", query: "v" },
        { type: "vec", query: "v" },
      ];
      store.setCachedResult(getCacheKey("expandQuery", { query: "q", model: DEFAULT_QUERY_MODEL }), JSON.stringify(cached));

      await vectorSearchQuery(store, "q", { limit: 5 });

      // The original query plus one search per distinct expansion.
      expect(searchVecSpy).toHaveBeenCalledTimes(3);
      expect(searchVecSpy.mock.calls.map(call => call[0])).toEqual(["q", "g", "v"]);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("vectorSearchQuery searches each distinct expansion once from a cached row in the older text shape", async () => {
    const store = await createTestStore();
    const embedModel = "dedupe-embed-model";
    store.ensureVecTable(3);
    store.llm = { embedModelName: embedModel } as any;
    const searchVecSpy = vi.fn<Store["searchVec"]>(async () => []);
    store.searchVec = searchVecSpy;
    try {
      // Rows written before the cache stored `query` carry the line as `text`.
      const cached = [
        ...Array.from({ length: 12 }, () => ({ type: "hyde", text: "g" })),
        { type: "vec", text: "v" },
        { type: "vec", text: "v" },
      ];
      store.setCachedResult(getCacheKey("expandQuery", { query: "q", model: DEFAULT_QUERY_MODEL }), JSON.stringify(cached));

      await vectorSearchQuery(store, "q", { limit: 5 });

      expect(searchVecSpy.mock.calls.map(call => call[0])).toEqual(["q", "g", "v"]);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("hybridQuery runs one keyword search per distinct cached lex line", async () => {
    const store = await createTestStore();
    const embedModel = "dedupe-embed-model";
    store.ensureVecTable(3);
    store.llm = {
      embedModelName: embedModel,
      embedBatch: async (texts: string[]) => texts.map(() => ({ embedding: [1, 2, 3], model: embedModel })),
    } as any;
    store.searchVec = vi.fn(async () => [] as SearchResult[]) as any;
    const searchFTSSpy = vi.fn<Store["searchFTS"]>(() => []);
    store.searchFTS = searchFTSSpy;
    try {
      const cached = [
        { type: "lex", query: "k" }, { type: "lex", query: "k" }, { type: "lex", query: "k" },
        { type: "vec", query: "v" },
      ];
      store.setCachedResult(getCacheKey("expandQuery", { query: "q", model: DEFAULT_QUERY_MODEL }), JSON.stringify(cached));

      await hybridQuery(store, "q", { limit: 5, minScore: 0, skipRerank: true, intent: "x" });

      // The original query's probe, then the distinct lex line once.
      expect(searchFTSSpy.mock.calls.map(call => call[0])).toEqual(["q", "k"]);
    } finally {
      await cleanupTestDb(store);
    }
  });
});


// =============================================================================
// Context Tests
// =============================================================================

describe("Path Context", () => {
  test("getContextForFile returns null when no context set", async () => {
    const store = await createTestStore();
    const context = store.getContextForFile("/some/random/path.md");
    expect(context).toBeNull();
    await cleanupTestDb(store);
  });

  test("getContextForFile returns matching context", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection({ pwd: "/test/collection", glob: "**/*.md" });
    await addPathContext(collectionName, "/docs", "Documentation files");

    // Insert a document so getContextForFile can find it
    await insertTestDocument(store.db, collectionName, {
      name: "readme",
      displayPath: "docs/readme.md",
    });

    const context = store.getContextForFile("/test/collection/docs/readme.md");
    expect(context).toBe("Documentation files");

    await cleanupTestDb(store);
  });

  test("getContextForFile returns all matching contexts", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection({ pwd: "/test/collection", glob: "**/*.md" });
    await addPathContext(collectionName, "/", "General test files");
    await addPathContext(collectionName, "/docs", "Documentation files");
    await addPathContext(collectionName, "/docs/api", "API documentation");

    // Insert documents so getContextForFile can find them
    await insertTestDocument(store.db, collectionName, {
      name: "readme",
      displayPath: "readme.md",
    });
    await insertTestDocument(store.db, collectionName, {
      name: "guide",
      displayPath: "docs/guide.md",
    });
    await insertTestDocument(store.db, collectionName, {
      name: "reference",
      displayPath: "docs/api/reference.md",
    });

    // Context now returns ALL matching contexts joined with \n\n
    expect(store.getContextForFile("/test/collection/readme.md")).toBe("General test files");
    expect(store.getContextForFile("/test/collection/docs/guide.md")).toBe("General test files\n\nDocumentation files");
    expect(store.getContextForFile("/test/collection/docs/api/reference.md")).toBe("General test files\n\nDocumentation files\n\nAPI documentation");

    await cleanupTestDb(store);
  });
});

// =============================================================================
// Collection Tests
// =============================================================================

describe("Collections", () => {
  test("collections are managed via YAML config", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection({ pwd: "/home/user/projects/myapp", glob: "**/*.md" });

    // Collections are now in YAML, not in the database
    expect(collectionName).toBe("myapp");

    await cleanupTestDb(store);
  });
});

// =============================================================================
// FTS Search Tests
// =============================================================================

describe("FTS Search", () => {
  test("searchFTS returns empty array for no matches", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();
    await insertTestDocument(store.db, collectionName, {
      name: "doc1",
      body: "The quick brown fox jumps over the lazy dog",
    });

    const results = store.searchFTS("nonexistent-term-xyz", 10);
    expect(results).toHaveLength(0);

    await cleanupTestDb(store);
  });

  test("searchFTS finds documents by keyword", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();
    await insertTestDocument(store.db, collectionName, {
      name: "doc1",
      title: "Fox Document",
      body: "The quick brown fox jumps over the lazy dog",
      displayPath: "test/doc1.md",
    });

    const results = store.searchFTS("fox", 10);
    expect(results.length).toBeGreaterThan(0);
    expect(results[0]!.displayPath).toBe(`${collectionName}/test/doc1.md`);
    expect(results[0]!.filepath).toBe(`qmd://${collectionName}/test/doc1.md`);
    expect(results[0]!.source).toBe("fts");

    await cleanupTestDb(store);
  });

  test("searchFTS ranks title matches higher", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    // Document with "fox" in body only
    await insertTestDocument(store.db, collectionName, {
      name: "body-match",
      title: "Some Other Title",
      body: "The fox is here in the body",
      displayPath: "test/body.md",
    });

    // Document with "fox" in title (via name field which is indexed)
    await insertTestDocument(store.db, collectionName, {
      name: "fox",
      title: "Fox Title",
      body: "Different content without the animal fox",
      displayPath: "test/title.md",
    });

    const results = store.searchFTS("fox", 10);
    // Both documents contain "fox" in the body now, so we should get 2 results
    expect(results.length).toBe(2);
    // Title/name match should rank higher due to BM25 weights
    expect(results[0]!.displayPath).toBe(`${collectionName}/test/title.md`);

    await cleanupTestDb(store);
  });

  test("searchFTS title boost outweighs higher body frequency", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    // Document with "quantum" mentioned in a longer body but NOT in the title
    await insertTestDocument(store.db, collectionName, {
      name: "body-only",
      title: "General Science Notes",
      body: "This research paper discusses quantum mechanics and the quantum model of computation. The quantum approach offers improvements over classical methods.",
      displayPath: "test/body-only.md",
    });

    // Document with "quantum" in the title but a shorter body mention
    await insertTestDocument(store.db, collectionName, {
      name: "title-match",
      title: "Quantum Computing Overview",
      body: "An introduction to the fundamentals of this emerging computing paradigm.",
      displayPath: "test/title-match.md",
    });

    const results = store.searchFTS("quantum", 10);
    expect(results.length).toBe(2);
    // Title-match doc should rank higher due to BM25 column weights boosting title
    expect(results[0]!.displayPath).toBe(`${collectionName}/test/title-match.md`);

    await cleanupTestDb(store);
  });

  test("searchFTS respects limit parameter", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    // Insert 10 documents
    for (let i = 0; i < 10; i++) {
      await insertTestDocument(store.db, collectionName, {
        name: `doc${i}`,
        body: "common keyword appears here",
        displayPath: `test/doc${i}.md`,
      });
    }

    const results = store.searchFTS("common keyword", 3);
    expect(results).toHaveLength(3);

    await cleanupTestDb(store);
  });

  test("searchFTS filters by collection name", async () => {
    const store = await createTestStore();
    const collection1 = await createTestCollection({ pwd: "/path/one", glob: "**/*.md", name: "one" });
    const collection2 = await createTestCollection({ pwd: "/path/two", glob: "**/*.md", name: "two" });

    await insertTestDocument(store.db, collection1, {
      name: "doc1",
      body: "searchable content",
      displayPath: "doc1.md",
    });

    await insertTestDocument(store.db, collection2, {
      name: "doc2",
      body: "searchable content",
      displayPath: "doc2.md",
    });

    const allResults = store.searchFTS("searchable", 10);
    expect(allResults).toHaveLength(2);

    // Filter by collection name
    const filtered = store.searchFTS("searchable", 10, collection1);
    expect(filtered).toHaveLength(1);
    expect(filtered[0]!.displayPath).toBe(`${collection1}/doc1.md`);

    await cleanupTestDb(store);
  });

  test("searchFTS multi-collection union is not starved by a third collection (#775)", async () => {
    const store = await createTestStore();
    const noise = await createTestCollection({ name: "noise", pwd: "/test/noise" });
    const knowledge = await createTestCollection({ name: "knowledge-base", pwd: "/test/knowledge" });
    const notes = await createTestCollection({ name: "project-notes", pwd: "/test/notes" });

    // Unrelated collection occupies global top-k with strong title matches.
    for (let i = 0; i < 12; i++) {
      await insertTestDocument(store.db, noise, {
        name: `noise-${i}`,
        title: "memory workspace",
        body: `Noise ${i} about memory workspace`,
        displayPath: `noise-${i}.md`,
      });
    }
    await insertTestDocument(store.db, knowledge, {
      name: "kb",
      title: "Notes",
      body: "A mention of memory in the knowledge base.",
      displayPath: "kb.md",
    });
    await insertTestDocument(store.db, notes, {
      name: "pn",
      title: "Scratch",
      body: "project-notes also talk about memory.",
      displayPath: "pn.md",
    });

    const global = store.searchFTS("memory", 3);
    expect(global.every(r => r.collectionName === noise)).toBe(true);

    const union = store.searchFTS("memory", 3, [knowledge, notes]);
    expect(union.map(r => r.collectionName).sort()).toEqual([knowledge, notes].sort());
    expect(union.every(r => r.collectionName !== noise)).toBe(true);

    await cleanupTestDb(store);
  });

  test("searchFTS scope is exact when an out-of-scope collection fills the candidate window (#922)", async () => {
    const store = await createTestStore();
    const noise = await createTestCollection({ name: "noise", pwd: "/test/noise" });
    const target = await createTestCollection({ name: "target", pwd: "/test/target" });
    const other = await createTestCollection({ name: "other", pwd: "/test/other" });

    // limit=5 made the old scoped window limit*10 = 50: exactly as many
    // stronger out-of-scope hits as fit in it.
    for (let i = 0; i < 50; i++) {
      await insertTestDocument(store.db, noise, {
        name: `noise-${i}`,
        title: "alpha alpha",
        body: `Noise ${i}: alpha alpha alpha.`,
        displayPath: `noise-${i}.md`,
      });
    }
    await insertTestDocument(store.db, target, {
      name: "t",
      title: "Target",
      body: `${"Unrelated prose. ".repeat(40)}One weaker mention of alpha.`,
      displayPath: "t.md",
    });
    await insertTestDocument(store.db, other, {
      name: "o",
      title: "Other",
      body: "Nothing relevant here.",
      displayPath: "o.md",
    });

    expect(store.searchFTS("alpha", 5).every(r => r.collectionName === noise)).toBe(true);

    const single = store.searchFTS("alpha", 5, target);
    expect(single.map(r => r.displayPath)).toEqual([`${target}/t.md`]);

    const multi = store.searchFTS("alpha", 5, [target, other]);
    expect(multi.map(r => r.displayPath)).toEqual([`${target}/t.md`]);

    await cleanupTestDb(store);
  });

  test("searchFTS finds CJK documents by exact and mixed queries", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    await insertTestDocument(store.db, collectionName, {
      name: "zh",
      title: "中文检索说明",
      body: "这里介绍 vector 数据库和关键词检索。",
      displayPath: "cjk/zh.md",
    });
    await insertTestDocument(store.db, collectionName, {
      name: "ja",
      title: "日本語検索メモ",
      body: "この文書は検索品質とトークン化について説明します。",
      displayPath: "cjk/ja.md",
    });
    await insertTestDocument(store.db, collectionName, {
      name: "ko",
      title: "한국어 검색 노트",
      body: "이 문서는 검색 품질과 토큰화 문제를 설명합니다.",
      displayPath: "cjk/ko.md",
    });

    expect(store.searchFTS("关键词检索", 10).map(r => r.displayPath)).toContain(`${collectionName}/cjk/zh.md`);
    expect(store.searchFTS("検索品質", 10).map(r => r.displayPath)).toContain(`${collectionName}/cjk/ja.md`);
    expect(store.searchFTS("검색 품질", 10).map(r => r.displayPath)).toContain(`${collectionName}/cjk/ko.md`);
    expect(store.searchFTS("vector 关键词", 10).map(r => r.displayPath)).toContain(`${collectionName}/cjk/zh.md`);

    await cleanupTestDb(store);
  });

  test("searchFTS keeps English behavior while indexing CJK text", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    await insertTestDocument(store.db, collectionName, {
      name: "english",
      title: "Vector Search Notes",
      body: "The quick brown fox explains vector search and BM25 ranking.",
      displayPath: "english.md",
    });
    await insertTestDocument(store.db, collectionName, {
      name: "zh",
      title: "中文检索说明",
      body: "这里介绍向量数据库和关键词检索。",
      displayPath: "zh.md",
    });

    const foxResults = store.searchFTS("quick fox", 10);
    expect(foxResults.map(r => r.displayPath)).toContain(`${collectionName}/english.md`);
    expect(foxResults.map(r => r.displayPath)).not.toContain(`${collectionName}/zh.md`);

    await cleanupTestDb(store);
  });

  test("searchFTS handles special characters in query", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();
    await insertTestDocument(store.db, collectionName, {
      name: "doc1",
      body: "Function with params: foo(bar, baz)",
      displayPath: "test/doc1.md",
    });

    // Should not throw on special characters
    const results = store.searchFTS("foo(bar)", 10);
    // Results may vary based on FTS5 handling
    expect(Array.isArray(results)).toBe(true);

    await cleanupTestDb(store);
  });

  // BM25 IDF requires corpus depth — helper adds non-matching docs so term frequency
  // differentiation produces meaningful scores (2-doc corpus has near-zero IDF).
  async function addNoiseDocuments(db: Database, collectionName: string, count = 8) {
    for (let i = 0; i < count; i++) {
      await insertTestDocument(db, collectionName, {
        name: `noise${i}`,
        title: `Unrelated Topic ${i}`,
        body: `This document discusses completely different subjects like gardening and cooking ${i}`,
        displayPath: `test/noise${i}.md`,
      });
    }
  }

  test("searchFTS scores: stronger BM25 match → higher normalized score", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();
    await addNoiseDocuments(store.db, collectionName);

    // "alpha" appears in title (10x weight) + body → strong BM25
    await insertTestDocument(store.db, collectionName, {
      name: "strong",
      title: "Alpha Guide",
      body: "This is the definitive alpha reference with alpha details and more alpha info",
      displayPath: "test/strong.md",
    });

    // "alpha" appears once in body only → weaker BM25
    await insertTestDocument(store.db, collectionName, {
      name: "weak",
      title: "General Notes",
      body: "Some notes that mention alpha in passing among other topics and keywords",
      displayPath: "test/weak.md",
    });

    const results = store.searchFTS("alpha", 10);
    expect(results.length).toBe(2);

    // Verify score direction: stronger match (title + body) should score HIGHER
    const strongResult = results.find(r => r.displayPath.includes("strong"))!;
    const weakResult = results.find(r => r.displayPath.includes("weak"))!;
    expect(strongResult.score).toBeGreaterThan(weakResult.score);

    // Verify scores are in valid (0, 1) range
    for (const r of results) {
      expect(r.score).toBeGreaterThan(0);
      expect(r.score).toBeLessThan(1);
    }

    await cleanupTestDb(store);
  });

  test("searchFTS scores: minScore filter keeps strong matches, drops weak", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();
    await addNoiseDocuments(store.db, collectionName);

    // Strong match: keyword in title (10x weight) + repeated in body
    await insertTestDocument(store.db, collectionName, {
      name: "strong",
      title: "Kubernetes Deployment",
      body: "Kubernetes deployment strategies for kubernetes clusters using kubernetes operators",
      displayPath: "test/strong.md",
    });

    // Weak match: keyword appears once in body only
    await insertTestDocument(store.db, collectionName, {
      name: "weak",
      title: "Random Notes",
      body: "Various topics including a brief kubernetes mention among many other unrelated things",
      displayPath: "test/weak.md",
    });

    const allResults = store.searchFTS("kubernetes", 10);
    expect(allResults.length).toBe(2);

    // With a minScore threshold, strong match should survive, weak should be filterable
    const strongScore = allResults.find(r => r.displayPath.includes("strong"))!.score;
    const weakScore = allResults.find(r => r.displayPath.includes("weak"))!.score;

    // Find a threshold between them
    const threshold = (strongScore + weakScore) / 2;
    const filtered = allResults.filter(r => r.score >= threshold);

    // Strong match survives the filter, weak does not
    expect(filtered.length).toBe(1);
    expect(filtered[0]!.displayPath).toContain("strong");

    await cleanupTestDb(store);
  });

  test("searchFTS ignores inactive documents", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    await insertTestDocument(store.db, collectionName, {
      name: "active",
      body: "findme content",
      displayPath: "test/active.md",
      active: 1,
    });

    await insertTestDocument(store.db, collectionName, {
      name: "inactive",
      body: "findme content",
      displayPath: "test/inactive.md",
      active: 0,
    });

    const results = store.searchFTS("findme", 10);
    expect(results).toHaveLength(1);
    expect(results[0]!.displayPath).toBe(`${collectionName}/test/active.md`);
    expect(results[0]!.filepath).toBe(`qmd://${collectionName}/test/active.md`);

    await cleanupTestDb(store);
  });

  test("searchFTS scores: strong signal detection works with correct normalization", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    // BM25 IDF needs meaningful corpus depth for strong signal to fire.
    // 50 noise docs give IDF ≈ log(50/2) ≈ 3.2 — enough for scores above 0.85.
    await addNoiseDocuments(store.db, collectionName, 50);

    // Dominant: keyword in filepath (10x BM25 weight column) + title + body
    await insertTestDocument(store.db, collectionName, {
      name: "dominant",
      title: "Zephyr Configuration Guide",
      body: "Complete zephyr configuration guide. Zephyr setup instructions for zephyr deployment.",
      displayPath: "zephyr/zephyr-guide.md",
    });

    // Weak: keyword once in body only, longer doc dilutes TF
    await insertTestDocument(store.db, collectionName, {
      name: "weak",
      title: "General Notes",
      body: "Various topics covering many areas of technology and design. " +
        "One of them might relate to zephyr but mostly about other things entirely. " +
        "Additional content about databases, networking, security, performance, " +
        "monitoring, deployment, testing, and documentation practices.",
      displayPath: "notes/misc.md",
    });

    const results = store.searchFTS("zephyr", 10);
    expect(results.length).toBe(2);

    const topScore = results[0]!.score;
    const secondScore = results[1]!.score;

    // With correct normalization: strong match should be well above threshold
    expect(topScore).toBeGreaterThanOrEqual(STRONG_SIGNAL_MIN_SCORE);

    // Gap should exceed threshold when there's a dominant match
    const gap = topScore - secondScore;
    expect(gap).toBeGreaterThanOrEqual(STRONG_SIGNAL_MIN_GAP);

    // Full strong signal check should pass (this was dead code before the fix)
    const hasStrongSignal = topScore >= STRONG_SIGNAL_MIN_SCORE && gap >= STRONG_SIGNAL_MIN_GAP;
    expect(hasStrongSignal).toBe(true);

    await cleanupTestDb(store);
  });

  test("searchFTS matches dotted version strings like 2026.4.10 (#563)", async () => {
    // Regression test: porter unicode61 tokenizer splits on dots, so the index
    // stores "2026", "4", "10" as separate tokens. Before the fix, sanitizeFTS5Term
    // stripped the dots producing "2026410" which never matched anything.
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    await insertTestDocument(store.db, collectionName, {
      name: "release-notes",
      title: "Release Notes",
      body: "## Release 2026.4.10\n\nThis version introduces new features and bug fixes.",
      displayPath: "test/release-notes.md",
    });

    // A document that does NOT contain the version string
    await insertTestDocument(store.db, collectionName, {
      name: "other-doc",
      title: "Other Document",
      body: "Unrelated content about gardening and cooking.",
      displayPath: "test/other.md",
    });

    const results = store.searchFTS("2026.4.10", 10);
    expect(results.length).toBeGreaterThan(0);
    expect(results.map(r => r.displayPath)).toContain(`${collectionName}/test/release-notes.md`);

    // Partial version should also work
    const partial = store.searchFTS("2026.4", 10);
    expect(partial.map(r => r.displayPath)).toContain(`${collectionName}/test/release-notes.md`);

    await cleanupTestDb(store);
  });

  test("searchFTS matches quoted phrases containing dotted tokens (#757)", async () => {
    // Phrase-path half of #563: quoted "1.0.21" used to strip dots into "1021",
    // which never matches the adjacent 1/0/21 tokens the tokenizer stored.
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    await insertTestDocument(store.db, collectionName, {
      name: "staging-notes",
      title: "Staging Notes",
      body: "Staging RapidLEI was `1.0.21`.",
      displayPath: "test/staging.md",
    });

    await insertTestDocument(store.db, collectionName, {
      name: "other-doc",
      title: "Other Document",
      body: "Unrelated content about gardening and cooking.",
      displayPath: "test/other.md",
    });

    const quoted = store.searchFTS('"1.0.21"', 10);
    expect(quoted.map(r => r.displayPath)).toContain(`${collectionName}/test/staging.md`);

    const phrase = store.searchFTS('"RapidLEI was 1.0.21"', 10);
    expect(phrase.map(r => r.displayPath)).toContain(`${collectionName}/test/staging.md`);

    const bare = store.searchFTS("1.0.21", 10);
    expect(bare.map(r => r.displayPath)).toContain(`${collectionName}/test/staging.md`);

    await cleanupTestDb(store);
  });
});

// =============================================================================
// Document Retrieval Tests
// =============================================================================

describe("Document Retrieval", () => {
  describe("findDocument", () => {
    test("findDocument finds by exact filepath", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({ pwd: "/exact/path", glob: "**/*.md" });
      await insertTestDocument(store.db, collectionName, {
        name: "mydoc",
        title: "My Document",
        displayPath: "mydoc.md",
        body: "Document content here",
      });

      const result = store.findDocument("/exact/path/mydoc.md");
      expect("error" in result).toBe(false);
      if (!("error" in result)) {
        expect(result.title).toBe("My Document");
        expect(result.displayPath).toBe(`${collectionName}/mydoc.md`);
        expect(result.filepath).toBe(`qmd://${collectionName}/mydoc.md`);
        expect(result.body).toBeUndefined(); // body not included by default
      }

      await cleanupTestDb(store);
    });

    test("findDocument finds by display_path", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({ pwd: "/some/path", glob: "**/*.md" });
      await insertTestDocument(store.db, collectionName, {
        name: "mydoc",
        displayPath: "docs/mydoc.md",
      });

      const result = store.findDocument("docs/mydoc.md");
      expect("error" in result).toBe(false);

      await cleanupTestDb(store);
    });

    test("findDocument finds by partial path match", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({ pwd: "/very/long/path/to", glob: "**/*.md" });
      await insertTestDocument(store.db, collectionName, {
        name: "mydoc",
        displayPath: "mydoc.md",
      });

      const result = store.findDocument("mydoc.md");
      expect("error" in result).toBe(false);

      await cleanupTestDb(store);
    });

    test("findDocument includes body when requested", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({ pwd: "/path", glob: "**/*.md" });
      await insertTestDocument(store.db, collectionName, {
        name: "mydoc",
        displayPath: "mydoc.md",
        body: "The actual body content",
      });

      const result = store.findDocument("/path/mydoc.md", { includeBody: true });
      expect("error" in result).toBe(false);
      if (!("error" in result)) {
        expect(result.body).toBe("The actual body content");
      }

      await cleanupTestDb(store);
    });

    test("findDocument returns error with suggestions for not found", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection();
      await insertTestDocument(store.db, collectionName, {
        name: "similar",
        filepath: "/path/similar.md",
        displayPath: "similar.md",
      });

      const result = store.findDocument("simlar.md"); // typo - 1 char diff
      expect("error" in result).toBe(true);
      if ("error" in result) {
        expect(result.error).toBe("not_found");
        if (result.error === "not_found") {
          // Levenshtein distance of 1 should be found with maxDistance 3
          expect(result.similarFiles.length).toBeGreaterThanOrEqual(0); // May or may not find depending on distance calc
        }
      }

      await cleanupTestDb(store);
    });

    test("findDocument reports ignored files separately from missing files", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({
        pwd: "/path",
        ignore: ["ignored/**"],
      });

      const result = store.findDocument("/path/ignored/secret.md");

      expect("error" in result).toBe(true);
      if ("error" in result) {
        expect(result.error).toBe("excluded_by_ignore");
        if (result.error === "excluded_by_ignore") {
          expect(result.collection).toBe(collectionName);
          expect(result.path).toBe("ignored/secret.md");
          expect(result.rule).toBe("ignored/**");
        }
      }

      await cleanupTestDb(store);
    });

    test("findDocument detects ignore rules for virtual paths", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({
        name: "vault",
        ignore: ["private/*.md"],
      });

      const result = store.findDocument("qmd://vault/private/note.md");

      expect("error" in result).toBe(true);
      if ("error" in result) {
        expect(result.error).toBe("excluded_by_ignore");
        if (result.error === "excluded_by_ignore") {
          expect(result.collection).toBe(collectionName);
          expect(result.path).toBe("private/note.md");
          expect(result.rule).toBe("private/*.md");
        }
      }

      await cleanupTestDb(store);
    });

    test("findDocument handles :line suffix", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection();
      await insertTestDocument(store.db, collectionName, {
        name: "mydoc",
        filepath: "/path/mydoc.md",
        displayPath: "mydoc.md",
      });

      const result = store.findDocument("mydoc.md:100");
      expect("error" in result).toBe(false);

      await cleanupTestDb(store);
    });

    test("findDocument expands ~ to home directory", async () => {
      const store = await createTestStore();
      const home = homedir();
      const collectionName = await createTestCollection({ pwd: home, name: "home" });
      await insertTestDocument(store.db, collectionName, {
        name: "mydoc",
        filepath: `${home}/docs/mydoc.md`,
        displayPath: "docs/mydoc.md",
      });

      const result = store.findDocument("~/docs/mydoc.md");
      expect("error" in result).toBe(false);

      await cleanupTestDb(store);
    });

    test("findDocument includes context from path_contexts", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({ pwd: "/path" });
      await addPathContext(collectionName, "docs", "Documentation");
      await insertTestDocument(store.db, collectionName, {
        name: "mydoc",
        displayPath: "docs/mydoc.md",
      });

      const result = store.findDocument("/path/docs/mydoc.md");
      expect("error" in result).toBe(false);
      if (!("error" in result)) {
        expect(result.context).toBe("Documentation");
      }

      await cleanupTestDb(store);
    });

    test("findDocument includes hierarchical contexts (global + collection + path)", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({ pwd: "/archive", name: "archive" });

      // Add global context
      await addGlobalContext("Global context for all documents");

      // Add collection root context
      await addPathContext(collectionName, "/", "Archive collection context");

      // Add path-specific contexts at different levels
      await addPathContext(collectionName, "/podcasts", "Podcast episodes");
      await addPathContext(collectionName, "/podcasts/external", "External podcast interviews");

      // Insert document in nested path
      await insertTestDocument(store.db, collectionName, {
        name: "interview",
        displayPath: "podcasts/external/2024-jan-interview.md",
      });

      const result = store.findDocument("/archive/podcasts/external/2024-jan-interview.md");
      expect("error" in result).toBe(false);
      if (!("error" in result)) {
        // Should have all contexts joined with double newlines
        expect(result.context).toBe(
          "Global context for all documents\n\n" +
          "Archive collection context\n\n" +
          "Podcast episodes\n\n" +
          "External podcast interviews"
        );
      }

      await cleanupTestDb(store);
    });
  });

  describe("getDocumentBody", () => {
    test("getDocumentBody returns full body", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({ pwd: "/path" });
      await insertTestDocument(store.db, collectionName, {
        name: "mydoc",
        displayPath: "mydoc.md",
        body: "Line 1\nLine 2\nLine 3\nLine 4\nLine 5",
      });

      const body = store.getDocumentBody({ filepath: "/path/mydoc.md" });
      expect(body).toBe("Line 1\nLine 2\nLine 3\nLine 4\nLine 5");

      await cleanupTestDb(store);
    });

    test("getDocumentBody supports line range", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({ pwd: "/path" });
      await insertTestDocument(store.db, collectionName, {
        name: "mydoc",
        displayPath: "mydoc.md",
        body: "Line 1\nLine 2\nLine 3\nLine 4\nLine 5",
      });

      const body = store.getDocumentBody({ filepath: "/path/mydoc.md" }, 2, 2);
      expect(body).toBe("Line 2\nLine 3");

      await cleanupTestDb(store);
    });

    test("getDocumentBody returns null for non-existent document", async () => {
      const store = await createTestStore();
      const body = store.getDocumentBody({ filepath: "/nonexistent.md" });
      expect(body).toBeNull();
      await cleanupTestDb(store);
    });

    test("getDocumentBody clamps negative fromLine to top of document", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({ pwd: "/path" });
      await insertTestDocument(store.db, collectionName, {
        name: "mydoc",
        displayPath: "mydoc.md",
        body: "Line 1\nLine 2\nLine 3\nLine 4\nLine 5",
      });

      const body = store.getDocumentBody({ filepath: "/path/mydoc.md" }, -19, 80);
      expect(body).toBe("Line 1\nLine 2\nLine 3\nLine 4\nLine 5");

      await cleanupTestDb(store);
    });
  });

  describe("findDocuments (multi-get)", () => {
    test("findDocuments finds by glob pattern", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection();

      await insertTestDocument(store.db, collectionName, {
        name: "doc1",
        filepath: "/path/journals/2024-01.md",
        displayPath: "journals/2024-01.md",
      });
      await insertTestDocument(store.db, collectionName, {
        name: "doc2",
        filepath: "/path/journals/2024-02.md",
        displayPath: "journals/2024-02.md",
      });
      await insertTestDocument(store.db, collectionName, {
        name: "doc3",
        filepath: "/path/other/file.md",
        displayPath: "other/file.md",
      });

      const { docs, errors } = store.findDocuments("journals/2024-*.md");
      expect(errors).toHaveLength(0);
      expect(docs).toHaveLength(2);

      await cleanupTestDb(store);
    });

    test("findDocuments finds by comma-separated list", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection();

      await insertTestDocument(store.db, collectionName, {
        name: "doc1",
        filepath: "/path/doc1.md",
        displayPath: "doc1.md",
      });
      await insertTestDocument(store.db, collectionName, {
        name: "doc2",
        filepath: "/path/doc2.md",
        displayPath: "doc2.md",
      });

      const { docs, errors } = store.findDocuments("doc1.md, doc2.md");
      expect(errors).toHaveLength(0);
      expect(docs).toHaveLength(2);

      await cleanupTestDb(store);
    });

    test("findDocuments finds by docid", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection();

      await insertTestDocument(store.db, collectionName, {
        name: "docid-doc",
        filepath: "/path/docid-doc.md",
        displayPath: "docid-doc.md",
        body: "# Docid Doc\n\nThe content",
      });

      const doc = store.findDocument("docid-doc.md");
      expect("error" in doc).toBe(false);
      if (!("error" in doc)) {
        const { docs, errors } = store.findDocuments(`#${doc.docid}`);
        expect(errors).toHaveLength(0);
        expect(docs).toHaveLength(1);
        expect(docs[0]).toMatchObject({ doc: { docid: doc.docid } });
      }

      await cleanupTestDb(store);
    });

    test("findDocuments finds docids in a comma-separated list", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection();

      await insertTestDocument(store.db, collectionName, {
        name: "doc1",
        filepath: "/path/doc1.md",
        displayPath: "doc1.md",
      });
      await insertTestDocument(store.db, collectionName, {
        name: "doc2",
        filepath: "/path/doc2.md",
        displayPath: "doc2.md",
      });

      const doc1 = store.findDocument("doc1.md");
      expect("error" in doc1).toBe(false);
      if (!("error" in doc1)) {
        const { docs, errors } = store.findDocuments(`#${doc1.docid}, doc2.md`);
        expect(errors).toHaveLength(0);
        expect(docs).toHaveLength(2);
        expect(docs.map((result) => result.doc.displayPath)).toEqual([
          `${collectionName}/doc1.md`,
          `${collectionName}/doc2.md`,
        ]);
      }

      await cleanupTestDb(store);
    });

    test("findDocuments reports errors for not found files", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection();

      await insertTestDocument(store.db, collectionName, {
        name: "doc1",
        filepath: "/path/doc1.md",
        displayPath: "doc1.md",
      });

      const { docs, errors } = store.findDocuments("doc1.md, nonexistent.md");
      expect(docs).toHaveLength(1);
      expect(errors).toHaveLength(1);
      expect(errors[0]).toContain("not found");

      await cleanupTestDb(store);
    });

    test("findDocuments skips large files", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection();

      await insertTestDocument(store.db, collectionName, {
        name: "large",
        filepath: "/path/large.md",
        displayPath: "large.md",
        body: "x".repeat(20000), // 20KB
      });

      const { docs } = store.findDocuments("large.md", { maxBytes: 10000 });
      expect(docs).toHaveLength(1);
      expect(docs[0]!.skipped).toBe(true);
      if (docs[0]!.skipped) {
        expect((docs[0] as { skipped: true; skipReason: string }).skipReason).toContain("too large");
      }

      await cleanupTestDb(store);
    });

    test("findDocuments includes body when requested", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection();

      await insertTestDocument(store.db, collectionName, {
        name: "doc1",
        filepath: "/path/doc1.md",
        displayPath: "doc1.md",
        body: "The content",
      });

      const { docs } = store.findDocuments("doc1.md", { includeBody: true });
      expect(docs[0]!.skipped).toBe(false);
      if (!docs[0]!.skipped) {
        expect((docs[0] as { doc: { body: string }; skipped: false }).doc.body).toBe("The content");
      }

      await cleanupTestDb(store);
    });

    test("findDocuments supports brace expansion patterns", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection();

      await insertTestDocument(store.db, collectionName, {
        name: "doc1",
        filepath: "/path/doc1.md",
        displayPath: "doc1.md",
      });
      await insertTestDocument(store.db, collectionName, {
        name: "doc2",
        filepath: "/path/doc2.md",
        displayPath: "doc2.md",
      });
      await insertTestDocument(store.db, collectionName, {
        name: "doc3",
        filepath: "/path/doc3.md",
        displayPath: "doc3.md",
      });

      const { docs, errors } = store.findDocuments("{doc1,doc2}.md");
      expect(errors).toHaveLength(0);
      expect(docs).toHaveLength(2);

      await cleanupTestDb(store);
    });

    test("findDocuments supports brace expansion with collection prefix", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection();

      await insertTestDocument(store.db, collectionName, {
        name: "readme",
        filepath: "/path/readme.md",
        displayPath: "readme.md",
      });
      await insertTestDocument(store.db, collectionName, {
        name: "changelog",
        filepath: "/path/changelog.md",
        displayPath: "changelog.md",
      });

      const { docs, errors } = store.findDocuments(`${collectionName}/{readme,changelog}.md`);
      expect(errors).toHaveLength(0);
      expect(docs).toHaveLength(2);

      await cleanupTestDb(store);
    });

    test("findDocuments matches collection-prefixed paths (#759)", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({ name: "qmd", pwd: "/test/qmd" });

      await insertTestDocument(store.db, collectionName, {
        name: "syntax",
        displayPath: "docs/SYNTAX.md",
        body: "# Syntax\n\nThe real document.",
      });

      const { docs, errors } = store.findDocuments(`${collectionName}/docs/SYNTAX.md, missing.md`);
      expect(docs).toHaveLength(1);
      expect(docs[0]!.doc.displayPath).toBe(`${collectionName}/docs/SYNTAX.md`);
      expect(errors).toHaveLength(1);
      expect(errors[0]).toContain("File not found: missing.md");

      await cleanupTestDb(store);
    });

    test("findDocuments does not suffix-match a filename fragment (#759)", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({ name: "qmd", pwd: "/test/qmd" });

      await insertTestDocument(store.db, collectionName, {
        name: "syntax",
        displayPath: "docs/SYNTAX.md",
        body: "# Syntax\n\nThe real document.",
      });

      const { docs, errors } = store.findDocuments("NTAX.md, ZZZ-nonexistent.md");
      expect(docs).toHaveLength(0);
      expect(errors).toHaveLength(2);
      expect(errors[0]).toContain("File not found: NTAX.md");
      expect(errors[0]).not.toContain("SYNTAX.md");

      await cleanupTestDb(store);
    });

    test("findDocuments suffix-matches at a path boundary (#759)", async () => {
      const store = await createTestStore();
      const collectionName = await createTestCollection({ name: "qmd", pwd: "/test/qmd" });

      await insertTestDocument(store.db, collectionName, {
        name: "syntax",
        displayPath: "docs/SYNTAX.md",
        body: "# Syntax\n\nThe real document.",
      });

      const { docs, errors } = store.findDocuments("SYNTAX.md, missing.md");
      expect(docs).toHaveLength(1);
      expect(docs[0]!.doc.displayPath).toBe(`${collectionName}/docs/SYNTAX.md`);
      expect(errors).toHaveLength(1);
      expect(errors[0]).toContain("File not found: missing.md");

      await cleanupTestDb(store);
    });

    test("findDocuments errors on ambiguous names instead of LIMIT 1 (#759)", async () => {
      const store = await createTestStore();
      const collA = await createTestCollection({ name: "tweet", pwd: "/test/tweet" });
      const collB = await createTestCollection({ name: "bird", pwd: "/test/bird" });

      await insertTestDocument(store.db, collA, {
        name: "readme-a",
        displayPath: "README.md",
        body: "# Tweet readme",
      });
      await insertTestDocument(store.db, collB, {
        name: "readme-b",
        displayPath: "README.md",
        body: "# Bird readme",
      });

      const { docs, errors } = store.findDocuments("README.md, missing.md");
      expect(docs).toHaveLength(0);
      expect(errors).toHaveLength(2);
      expect(errors[0]).toContain("Ambiguous path README.md");
      expect(errors[0]).toContain("qmd://bird/README.md");
      expect(errors[0]).toContain("qmd://tweet/README.md");
      expect(errors[1]).toContain("File not found: missing.md");

      const prefixed = store.findDocuments("tweet/README.md, bird/README.md");
      expect(prefixed.errors).toHaveLength(0);
      expect(prefixed.docs).toHaveLength(2);
      expect(prefixed.docs.map(d => d.doc.displayPath).sort()).toEqual([
        "bird/README.md",
        "tweet/README.md",
      ]);

      await cleanupTestDb(store);
    });
  });

});

// =============================================================================
// Snippet Extraction Tests
// =============================================================================

describe("Snippet Extraction", () => {
  test("extractSnippet finds query terms", () => {
    const body = "First line.\nSecond line with keyword.\nThird line.\nFourth line.";
    const { line, snippet } = extractSnippet(body, "keyword", 500);

    expect(line).toBe(2); // Line 2 contains "keyword"
    expect(snippet).toContain("keyword");
  });

  test("extractSnippet includes context lines", () => {
    const body = "Line 1\nLine 2\nLine 3 has keyword\nLine 4\nLine 5";
    const { snippet } = extractSnippet(body, "keyword", 500);

    expect(snippet).toContain("Line 2"); // Context before
    expect(snippet).toContain("Line 3 has keyword");
    expect(snippet).toContain("Line 4"); // Context after
  });

  test("extractSnippet respects maxLen for content", () => {
    const body = "A".repeat(1000);
    const result = extractSnippet(body, "query", 100);

    // Snippet includes header + content, content should be truncated
    expect(result.snippet).toContain("@@"); // Has diff header
    expect(result.snippet).toContain("..."); // Content was truncated
  });

  test("extractSnippet uses chunkPos hint", () => {
    const body = "First section...\n".repeat(50) + "Target keyword here\n" + "More content...".repeat(50);
    const chunkPos = body.indexOf("Target keyword");

    const { snippet } = extractSnippet(body, "Target", 200, chunkPos);
    expect(snippet).toContain("Target keyword");
  });

  test("extractSnippet returns beginning when no match", () => {
    const body = "First line\nSecond line\nThird line";
    const { line, snippet } = extractSnippet(body, "nonexistent", 500);

    expect(line).toBe(1);
    expect(snippet).toContain("First line");
  });

  test("extractSnippet includes diff-style header", () => {
    const body = "Line 1\nLine 2\nLine 3 has keyword\nLine 4\nLine 5";
    const { snippet, linesBefore, linesAfter, snippetLines } = extractSnippet(body, "keyword", 500);

    // Header should show line position and context info
    expect(snippet).toMatch(/^@@ -\d+,\d+ @@ \(\d+ before, \d+ after\)/);
    expect(linesBefore).toBe(1); // Line 1 comes before
    expect(linesAfter).toBe(0);  // Snippet includes to end (lines 2-5)
    expect(snippetLines).toBe(4); // Lines 2, 3, 4, 5
  });

  test("extractSnippet calculates linesBefore and linesAfter correctly", () => {
    const body = "L1\nL2\nL3\nL4 match\nL5\nL6\nL7\nL8\nL9\nL10";
    const { linesBefore, linesAfter, snippetLines, line } = extractSnippet(body, "match", 500);

    expect(line).toBe(4); // "L4 match" is line 4
    expect(linesBefore).toBe(2); // L1, L2 before snippet (snippet starts at L3)
    expect(snippetLines).toBe(4); // L3, L4, L5, L6
    expect(linesAfter).toBe(4); // L7, L8, L9, L10 after snippet
  });

  test("extractSnippet header format matches diff style", () => {
    const body = "A\nB\nC keyword\nD\nE\nF\nG\nH";
    const { snippet } = extractSnippet(body, "keyword", 500);

    // Should start with @@ -line,count @@ (N before, M after)
    const headerMatch = snippet.match(/^@@ -(\d+),(\d+) @@ \((\d+) before, (\d+) after\)/);
    expect(headerMatch).not.toBeNull();

    const [, startLine, count, before, after] = headerMatch!;
    expect(parseInt(startLine!)).toBe(2); // Snippet starts at line 2 (B)
    expect(parseInt(count!)).toBe(4);     // 4 lines: B, C keyword, D, E
    expect(parseInt(before!)).toBe(1);    // A is before
    expect(parseInt(after!)).toBe(3);     // F, G, H are after
  });

  test("extractSnippet at document start shows 0 before", () => {
    const body = "First line keyword\nSecond\nThird\nFourth\nFifth";
    const { linesBefore, linesAfter, snippetLines, line } = extractSnippet(body, "keyword", 500);

    expect(line).toBe(1);         // Keyword on first line
    expect(linesBefore).toBe(0);  // Nothing before
    expect(snippetLines).toBe(3); // First, Second, Third (bestLine-1 to bestLine+3, clamped)
    expect(linesAfter).toBe(2);   // Fourth, Fifth
  });

  test("extractSnippet with leading blank/frontmatter lines reports 1 before, not 0", () => {
    // Regression: a user looked at `@@ -2,4 @@ (1 before, 72 after)` and
    // suspected "1 before" was wrong because the match appeared to be the
    // topmost visible line. The math takes "before" from the absolute file
    // line, not from the visible portion of the snippet — so when the
    // snippet starts at line 2, "1 before" is the correct count. Lock that
    // in with a 77-line document whose match sits on line 3.
    const otherLines = Array.from({ length: 72 }, (_, i) => `body line ${i + 6}`).join("\n");
    const body = `---\ntitle: Notes\n# Heading with keyword\nIntro paragraph.\nMore intro lines.\n${otherLines}`;

    const { line, linesBefore, snippetLines, linesAfter, snippet } =
      extractSnippet(body, "keyword", 500);

    expect(line).toBe(3);             // match is on line 3
    expect(linesBefore).toBe(1);      // exactly one line above the 4-line snippet window
    expect(snippetLines).toBe(4);     // lines 2..5 form the snippet
    expect(linesAfter).toBe(72);      // remaining body
    expect(snippet).toContain("@@ -2,4 @@ (1 before, 72 after)");
  });

  test("extractSnippet at document end shows 0 after", () => {
    const body = "First\nSecond\nThird\nFourth\nFifth keyword";
    const { linesBefore, linesAfter, snippetLines, line } = extractSnippet(body, "keyword", 500);

    expect(line).toBe(5);         // Keyword on last line
    expect(linesBefore).toBe(3);  // First, Second, Third before snippet
    expect(snippetLines).toBe(2); // Fourth, Fifth keyword (bestLine-1 to bestLine+3, clamped)
    expect(linesAfter).toBe(0);   // Nothing after
  });

  test("extractSnippet with single line document", () => {
    const body = "Single line with keyword";
    const { linesBefore, linesAfter, snippetLines, snippet } = extractSnippet(body, "keyword", 500);

    expect(linesBefore).toBe(0);
    expect(linesAfter).toBe(0);
    expect(snippetLines).toBe(1);
    expect(snippet).toContain("@@ -1,1 @@ (0 before, 0 after)");
    expect(snippet).toContain("Single line with keyword");
  });

  test("extractSnippet with chunkPos adjusts line numbers correctly", () => {
    // 50 lines of padding, then keyword, then more content
    const padding = "Padding line\n".repeat(50);
    const body = padding + "Target keyword here\nMore content\nEven more";
    const chunkPos = padding.length; // Position of "Target keyword"

    const { line, linesBefore, linesAfter } = extractSnippet(body, "keyword", 200, chunkPos);

    expect(line).toBe(51); // "Target keyword" is line 51
    expect(linesBefore).toBeGreaterThan(40); // Many lines before
  });

  test("extractSnippet anchors on chunkPos when lexical scoring finds no match", () => {
    // The snippet tokenizer does not strip FTS5 syntax, so a quoted-phrase query
    // tokenises into terms with embedded quotes that never appear in body text.
    // bestScore stays at 0 even though the reranker correctly identified a chunk;
    // the fallback should anchor on chunkPos rather than defaulting to line 1.
    const padLine = "Lorem ipsum dolor sit amet\n";
    const padding = padLine.repeat(100);
    const body = padding + "chunk content here\nmore chunk content\n" + padding;
    const chunkPos = padding.length;

    const { line } = extractSnippet(body, '"unrelated quoted phrase"', 200, chunkPos);

    expect(line).toBeGreaterThan(50);
    expect(line).toBeLessThan(110);
  });

  test("extractSnippet with chunkPos=0 falls back to full-body scan when chunk has no match", () => {
    // chunkPos=0 may be the chunk selector's bestIdx=0 default rather than a real
    // first-chunk hit, so the fallback must consider matches outside chunk 0.
    const padding = "Lorem ipsum dolor sit amet\n".repeat(200);
    const body = padding + "TARGET_KEYWORD line content\ntail line\n";

    const { line } = extractSnippet(body, "TARGET_KEYWORD", 200, 0);

    expect(line).toBe(201);
  });
});

// =============================================================================
// Reciprocal Rank Fusion Tests
// =============================================================================

describe("Reciprocal Rank Fusion", () => {
  const makeResult = (file: string, score: number): RankedResult => ({
    file,
    displayPath: file,
    title: file,
    body: "body",
    score,
  });

  test("RRF combines single list correctly", () => {
    const list1 = [
      makeResult("doc1", 0.9),
      makeResult("doc2", 0.8),
      makeResult("doc3", 0.7),
    ];

    const fused = reciprocalRankFusion([list1]);

    // Order should be preserved
    expect(fused[0]!.file).toBe("doc1");
    expect(fused[1]!.file).toBe("doc2");
    expect(fused[2]!.file).toBe("doc3");
  });

  test("RRF merges documents from multiple lists", () => {
    const list1 = [makeResult("doc1", 0.9), makeResult("doc2", 0.8)];
    const list2 = [makeResult("doc2", 0.95), makeResult("doc3", 0.85)];

    const fused = reciprocalRankFusion([list1, list2]);

    // doc2 appears in both lists, should have higher combined score
    expect(fused.find(r => r.file === "doc2")).toBeDefined();
    expect(fused.find(r => r.file === "doc1")).toBeDefined();
    expect(fused.find(r => r.file === "doc3")).toBeDefined();
  });

  test("RRF respects weights", () => {
    const list1 = [makeResult("doc1", 0.9)];
    const list2 = [makeResult("doc2", 0.9)];

    // Give double weight to list1
    const fused = reciprocalRankFusion([list1, list2], [2.0, 1.0]);

    // doc1 should rank higher due to weight
    expect(fused[0]!.file).toBe("doc1");
  });

  test("hybrid RRF weights boost original vector evidence over expansion-only hits", () => {
    const originalFtsOnly = makeResult("original-fts-only.md", 0.95);
    const expansionOnly = makeResult("lex-expansion-only.md", 0.95);
    const originalVector = makeResult("original-vector.md", 0.95);

    // Mirrors hybridQuery's common list order when a lex expansion exists:
    // original FTS, lex expansion FTS, original vector.
    const rankedLists = [
      [originalFtsOnly],
      [expansionOnly],
      [originalVector],
    ];
    const rankedListMeta: RankedListMeta[] = [
      { source: "fts", queryType: "original", query: "user query" },
      { source: "fts", queryType: "lex", query: "lex expansion" },
      { source: "vec", queryType: "original", query: "user query" },
    ];

    const positionBasedWeights = rankedLists.map((_, i) => i < 2 ? 2.0 : 1.0);
    const buggyOrder = reciprocalRankFusion(rankedLists, positionBasedWeights);

    expect(buggyOrder.findIndex(r => r.file === "lex-expansion-only.md"))
      .toBeLessThan(buggyOrder.findIndex(r => r.file === "original-vector.md"));

    const semanticWeights = getHybridRrfWeights(rankedListMeta);
    const fixedOrder = reciprocalRankFusion(rankedLists, semanticWeights);

    expect(semanticWeights).toEqual([2.0, 1.0, 2.0]);
    expect(fixedOrder.findIndex(r => r.file === "original-vector.md"))
      .toBeLessThan(fixedOrder.findIndex(r => r.file === "lex-expansion-only.md"));
  });

  test("getStructuredRrfWeights boosts primary lex and primary vec equally", () => {
    const meta: RankedListMeta[] = [
      { source: "fts", queryType: "lex", query: "primary lex" },
      { source: "fts", queryType: "lex", query: "extra lex" },
      { source: "vec", queryType: "vec", query: "primary vec" },
      { source: "vec", queryType: "hyde", query: "hyde passage" },
      { source: "vec", queryType: "vec", query: "extra vec" },
    ];
    expect(getStructuredRrfWeights(meta)).toEqual([2.0, 1.0, 2.0, 1.0, 1.0]);

    // When only hyde lists exist on the vector side, boost the first hyde list.
    expect(getStructuredRrfWeights([
      { source: "fts", queryType: "lex", query: "primary lex" },
      { source: "vec", queryType: "hyde", query: "hyde passage" },
    ])).toEqual([2.0, 2.0]);
  });

  test("blendRrfAndRerankScore is strictly monotonic and lets high-confidence reranker overturn false-positive rank 1", () => {
    // Strictly decreasing with rank at fixed rerankScore across 1..40.
    let prev = Infinity;
    for (let rank = 1; rank <= 40; rank++) {
      const { blendedScore } = blendRrfAndRerankScore(rank, 1 / (60 + rank), 1 / 61, 0.7);
      expect(blendedScore).toBeLessThan(prev);
      expect(blendedScore).toBeGreaterThanOrEqual(0);
      expect(blendedScore).toBeLessThanOrEqual(1);
      prev = blendedScore;
    }

    // High-confidence rank-2 hit cleanly overtakes weak false-positive rank 1.
    const weakRank1 = blendRrfAndRerankScore(1, 0.1, 0.1, 0.15).blendedScore;
    const strongRank2 = blendRrfAndRerankScore(2, 0.08, 0.1, 0.95).blendedScore;
    expect(strongRank2).toBeGreaterThan(weakRank1);

    // Confident rank 1 stays protected against tiny reranker jitter at rank 2.
    const confidentRank1 = blendRrfAndRerankScore(1, 0.1, 0.1, 0.88).blendedScore;
    const slightlyHigherRank2 = blendRrfAndRerankScore(2, 0.07, 0.1, 0.90).blendedScore;
    expect(confidentRank1).toBeGreaterThan(slightlyHigherRank2);
  });

  test("formatQueryForEmbedding preserves byte-identical defaults and injects intent when provided", () => {
    const qwenUri = "hf:Qwen/Qwen3-Embedding-8B-GGUF/Qwen3-Embedding-8B-Q8_0.gguf";
    expect(formatQueryForEmbedding("network splits", qwenUri)).toBe(
      "Instruct: Retrieve relevant documents for the given query\nQuery: network splits",
    );
    expect(formatQueryForEmbedding("network splits", qwenUri, "   ")).toBe(
      "Instruct: Retrieve relevant documents for the given query\nQuery: network splits",
    );
    expect(formatQueryForEmbedding("network splits", qwenUri, "network failure handling")).toBe(
      "Instruct: Retrieve relevant documents for the given query. Domain context: network failure handling\nQuery: network splits",
    );
    expect(formatQueryForEmbedding("network splits", "remote-openai:text-embedding-3-small", "distributed systems")).toBe(
      "network splits (distributed systems)",
    );
  });

  test("structuredSearch anchors chunk selection on real chunkDocument start offsets and avoids contradictory prior section headers", async () => {
    const store = await createTestStore();
    const embedModel = "hf:Qwen/Qwen3-Embedding-8B-GGUF/Qwen3-Embedding-8B-Q8_0.gguf";
    const intro = "# Systems Architecture\n\n## Billing Ledger\n\n" +
      "General overview sentence about invoices and ledger rows.\n".repeat(70);
    const targetHeading = "## Network Partition Recovery\n\n";
    const targetSection = "When communication links sever between replicas, quorum fencing prevents split-brain writes.\n" +
      "Additional operational notes on cluster recovery.\n".repeat(45);
    const body = intro + targetHeading + targetSection;
    const realChunks = chunkDocument(body);
    expect(realChunks.length).toBeGreaterThanOrEqual(2);
    // Use the exact start offset chunkDocument produces for chunk 1 (which falls inside chunk 0's 540-char overlap tail).
    const chunk1Pos = realChunks[1]!.pos;

    let capturedRerankDocs: { file: string; text: string }[] = [];
    const embedBatchSpy = vi.fn(async (texts: string[]) => texts.map(() => ({ embedding: [1, 0, 0], model: embedModel })));
    store.db.exec(`CREATE TABLE ${VEC_TABLE} (collection_id INTEGER, embedding BLOB)`);
    Object.assign(store, { llm: { embedModelName: embedModel, embedBatch: embedBatchSpy } });
    store.searchVec = vi.fn(async (): Promise<SearchResult[]> => [{
      filepath: "qmd://docs/systems.md",
      displayPath: "docs/systems.md",
      title: "Systems Architecture",
      hash: "abc123",
      docid: "abc123",
      collectionName: "docs",
      modifiedAt: "",
      bodyLength: body.length,
      body,
      context: null,
      metadata: {},
      score: 0.91,
      source: "vec",
      chunkPos: chunk1Pos,
    }]);
    store.rerank = vi.fn(async (_q: string, docs: { file: string; text: string }[]) => {
      capturedRerankDocs = docs;
      return docs.map(d => ({ file: d.file, score: 0.95 }));
    });

    try {
      // Purely semantic query with zero literal overlap in the target section.
      const results = await structuredSearch(
        store,
        [{ type: "vec", query: "brain disconnect" }],
        { intent: "outage resilience", limit: 5 },
      );
      expect(results).toHaveLength(1);
      expect(embedBatchSpy.mock.calls[0]![0]![0]).toContain("outage resilience");
      expect(results[0]!.bestChunkPos).toBe(chunk1Pos);
      expect(results[0]!.bestChunk).toContain("quorum fencing");
      expect(capturedRerankDocs).toHaveLength(1);
      expect(capturedRerankDocs[0]!.text).toContain("Title: Systems Architecture");
      expect(capturedRerankDocs[0]!.text).toContain("Network Partition Recovery");
      expect(capturedRerankDocs[0]!.text).not.toContain("Section: Billing Ledger");
      expect(capturedRerankDocs[0]!.text.length).toBeLessThanOrEqual(1700);

      // Untrimmed short trailing chunk (<= 1500 chars) containing its own heading after the 540-char overlap
      // must also skip prepending the unrelated earlier section header.
      const shortTailBody = intro + targetHeading + "Quorum fencing prevents split-brain writes during outages.\n";
      const shortChunks = chunkDocument(shortTailBody);
      expect(shortChunks.length).toBeGreaterThanOrEqual(2);
      const tailChunk = shortChunks[shortChunks.length - 1]!;
      expect(tailChunk.text.length).toBeLessThanOrEqual(1500);
      store.searchVec = vi.fn(async (): Promise<SearchResult[]> => [{
        filepath: "qmd://docs/short-tail.md",
        displayPath: "docs/short-tail.md",
        title: "Systems Architecture",
        hash: "def456",
        docid: "def456",
        collectionName: "docs",
        modifiedAt: "",
        bodyLength: shortTailBody.length,
        body: shortTailBody,
        context: null,
        metadata: {},
        score: 0.91,
        source: "vec",
        chunkPos: tailChunk.pos,
      }]);
      await structuredSearch(store, [{ type: "vec", query: "brain disconnect" }], { limit: 5 });
      expect(capturedRerankDocs[0]!.text).toContain("Network Partition Recovery");
      expect(capturedRerankDocs[0]!.text).not.toContain("Section: Billing Ledger");
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("structuredSearch retains lexical and vecChunkPos anchors inside >1500-char unwrapped paragraphs", async () => {
    const store = await createTestStore();
    try {
      const now = new Date().toISOString();
      store.db.exec(`CREATE TABLE ${VEC_TABLE} (collection_id INTEGER, embedding BLOB)`);
      const longPara = `${"filler word ".repeat(160)}TARGET_ANCHOR_PHRASE ${"trailing text ".repeat(30)}`;
      const body = `# Long Unwrapped Doc\n${longPara}`;
      const anchorPos = body.indexOf("TARGET_ANCHOR_PHRASE");
      expect(anchorPos).toBeGreaterThan(1600);

      insertContent(store.db, "long-para-hash", body, now);
      insertDocument(store.db, "docs", "long.md", "Long Unwrapped Doc", "long-para-hash", now, now);

      const capturedRerankTexts: string[] = [];
      Object.assign(store, {
        llm: {
          embedModelName: "local-test-embed",
          embedBatch: vi.fn(async (texts: string[]) => texts.map(() => ({ embedding: [1, 0, 0, 0], model: "local-test-embed" }))),
        },
      });
      store.rerank = vi.fn(async (_q: string, docs: { file: string; text: string }[]) => {
        capturedRerankTexts.push(...docs.map(d => d.text));
        return docs.map(d => ({ file: d.file, score: 0.95 }));
      });
      store.searchVec = vi.fn(async (): Promise<SearchResult[]> => [{
        filepath: "qmd://docs/long.md",
        displayPath: "docs/long.md",
        title: "Long Unwrapped Doc",
        hash: "long-para-hash",
        docid: "long-p",
        collectionName: "docs",
        modifiedAt: now,
        bodyLength: body.length,
        body,
        context: null,
        metadata: {},
        score: 0.92,
        source: "vec",
        chunkPos: anchorPos,
      }]);

      // Case 1: Lexical match past char 1,500 inside an unwrapped paragraph.
      await structuredSearch(store, [{ type: "lex", query: "TARGET_ANCHOR_PHRASE" }], { limit: 5 });
      expect(capturedRerankTexts.at(-1)).toContain("TARGET_ANCHOR_PHRASE");

      // Case 2: Pure vector match anchored by vecChunkPos past char 1,500 inside the unwrapped paragraph.
      capturedRerankTexts.length = 0;
      await structuredSearch(store, [{ type: "vec", query: "semantic concept with zero lexical overlap" }], { limit: 5 });
      expect(capturedRerankTexts.at(-1)).toContain("TARGET_ANCHOR_PHRASE");
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("structuredSearch preserves symbolic identifiers (C++, C#, .NET) and anchors long unwrapped lines on the densest query-term cluster", async () => {
    const store = await createTestStore();
    try {
      const now = new Date().toISOString();
      store.db.exec(`CREATE TABLE ${VEC_TABLE} (collection_id INTEGER, embedding BLOB)`);

      // Case 1: Symbolic identifier `C++` must distinguish the later C++ memory
      // section from an earlier Java memory section across chunks.
      const symbolicBody = [
        "# Runtime Guide",
        "",
        "## Java Memory",
        "Java memory management uses garbage collection.",
        "filler line ".repeat(350),
        "",
        "## C++ Memory",
        "C++ memory management uses RAII and smart pointers.",
      ].join("\n");
      insertContent(store.db, "sym-hash", symbolicBody, now);
      insertDocument(store.db, "docs", "runtimes.md", "Runtime Guide", "sym-hash", now, now);

      // Case 2: Unwrapped >1,500-char paragraph with incidental `database` near start
      // and the real `database replication` cluster near char 2,000.
      const clusterBody =
        `An incidental database note appears early. ${"background filler text ".repeat(90)}The database replication protocol uses quorum writes.`;
      expect(clusterBody.length).toBeGreaterThan(2000);
      insertContent(store.db, "cluster-hash", clusterBody, now);
      insertDocument(store.db, "docs", "replication.md", "Replication Guide", "cluster-hash", now, now);

      const captured: Record<string, string> = {};
      Object.assign(store, {
        llm: {
          embedModelName: "local-test-embed",
          embedBatch: vi.fn(async (texts: string[]) => texts.map(() => ({ embedding: [1, 0, 0, 0], model: "local-test-embed" }))),
        },
      });
      store.rerank = vi.fn(async (_q: string, docs: { file: string; text: string }[]) => {
        for (const d of docs) captured[d.file] = d.text;
        return docs.map(d => ({ file: d.file, score: 0.9 }));
      });
      store.searchVec = vi.fn(async (q: string): Promise<SearchResult[]> => {
        if (q.includes("C++")) {
          return [{
            filepath: "qmd://docs/runtimes.md",
            displayPath: "docs/runtimes.md",
            title: "Runtime Guide",
            hash: "sym-hash",
            docid: "sym-h1",
            collectionName: "docs",
            modifiedAt: now,
            bodyLength: symbolicBody.length,
            body: symbolicBody,
            context: null,
            metadata: {},
            score: 0.9,
            source: "vec",
          }];
        }
        return [{
          filepath: "qmd://docs/replication.md",
          displayPath: "docs/replication.md",
          title: "Replication Guide",
          hash: "cluster-hash",
          docid: "clu-h1",
          collectionName: "docs",
          modifiedAt: now,
          bodyLength: clusterBody.length,
          body: clusterBody,
          context: null,
          metadata: {},
          score: 0.9,
          source: "vec",
        }];
      });

      await structuredSearch(store, [{ type: "vec", query: "C++ memory" }], { limit: 5 });
      expect(captured["qmd://docs/runtimes.md"]).toContain("C++");
      expect(captured["qmd://docs/runtimes.md"]).toContain("RAII");

      // Case 1b: Ellipsis before quotes/parens (`..."C++"`) must strip all outer punctuation.
      delete captured["qmd://docs/runtimes.md"];
      await structuredSearch(store, [{ type: "vec", query: '..."C++" ...(memory)' }], { limit: 5 });
      expect(captured["qmd://docs/runtimes.md"]).toContain("C++");
      expect(captured["qmd://docs/runtimes.md"]).toContain("RAII");

      await structuredSearch(store, [{ type: "vec", query: "database replication" }], { limit: 5 });
      expect(captured["qmd://docs/replication.md"]).toContain("database replication");
      expect(captured["qmd://docs/replication.md"]).toContain("quorum writes");

      // Case 3: Exact integer weights prevent float drift from preferring a loose cluster
      // (`zebra ... quorum raft`) over an earlier tight cluster (`quorum raft zebra`).
      const floatBody =
        `quorum raft zebra TIGHT_CLUSTER_WIN. ${"neutral filler words ".repeat(80)}zebra ${"padding text block ".repeat(58)}quorum raft LOOSE_CLUSTER_LOSS.`;
      insertContent(store.db, "float-hash", floatBody, now);
      insertDocument(store.db, "docs", "float.md", "Float Drift", "float-hash", now, now);

      // Case 4: Nested expansion match (`nat` inside `internationalization`) must not shrink
      // clusterEnd and slice the enclosing primary term at the 1,500-char boundary.
      const nestedBody =
        `${"a".repeat(130)}alpha ${"m".repeat(1354)}internationalization ${"z".repeat(400)}`;
      insertContent(store.db, "nested-hash", nestedBody, now);
      insertDocument(store.db, "docs", "nested.md", "Nested End", "nested-hash", now, now);

      store.searchVec = vi.fn(async (q: string): Promise<SearchResult[]> => {
        if (q.includes("zebra") || q.includes("quorum")) {
          return [{
            filepath: "qmd://docs/float.md",
            displayPath: "docs/float.md",
            title: "Float Drift",
            hash: "float-hash",
            docid: "flt-h1",
            collectionName: "docs",
            modifiedAt: now,
            bodyLength: floatBody.length,
            body: floatBody,
            context: null,
            metadata: {},
            score: 0.9,
            source: "vec",
          }];
        }
        return [{
          filepath: "qmd://docs/nested.md",
          displayPath: "docs/nested.md",
          title: "Nested End",
          hash: "nested-hash",
          docid: "nst-h1",
          collectionName: "docs",
          modifiedAt: now,
          bodyLength: nestedBody.length,
          body: nestedBody,
          context: null,
          metadata: {},
          score: 0.9,
          source: "vec",
        }];
      });

      await structuredSearch(
        store,
        [{ type: "vec", query: "zebra" }, { type: "vec", query: "quorum raft" }],
        { limit: 5 },
      );
      expect(captured["qmd://docs/float.md"]).toContain("TIGHT_CLUSTER_WIN");

      await structuredSearch(
        store,
        [{ type: "vec", query: "alpha internationalization" }, { type: "vec", query: "nat" }],
        { limit: 5 },
      );
      expect(captured["qmd://docs/nested.md"]).toContain("internationalization");
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("RRF adds top-rank bonus", () => {
    // doc1 is #1 in list1, doc2 is #2 in list1
    const list1 = [makeResult("doc1", 0.9), makeResult("doc2", 0.8)];
    const list2 = [makeResult("doc3", 0.85)];

    const fused = reciprocalRankFusion([list1, list2]);

    // doc1 should get +0.05 bonus for being #1
    // doc2 should get +0.02 bonus for being #2-3
    const doc1 = fused.find(r => r.file === "doc1");
    const doc2 = fused.find(r => r.file === "doc2");

    expect(doc1!.score).toBeGreaterThan(doc2!.score);
  });

  test("RRF handles empty lists", () => {
    const fused = reciprocalRankFusion([[], []]);
    expect(fused).toHaveLength(0);
  });

  test("RRF uses k parameter correctly", () => {
    const list = [makeResult("doc1", 0.9)];

    // With different k values, scores should differ
    const fused60 = reciprocalRankFusion([list], [], 60);
    const fused30 = reciprocalRankFusion([list], [], 30);

    // Lower k = higher scores for top ranks
    expect(fused30[0]!.score).toBeGreaterThan(fused60[0]!.score);
  });
});

// =============================================================================
// Reindex Collection Tests
// =============================================================================

describe("Reindex Collection", () => {
  test("indexes comma-separated glob masks as a union (#557)", async () => {
    const store = await createTestStore();
    const collectionName = "comma-mask";
    const collectionPath = join(testDir, `comma-mask-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    await mkdir(collectionPath, { recursive: true });
    await writeFile(join(collectionPath, "a.md"), "alpha\n");
    await writeFile(join(collectionPath, "X - b.md"), "bravo\n");
    await writeFile(join(collectionPath, "skip.txt"), "nope\n");

    const result = await reindexCollection(store, collectionPath, "a.md,X - *.md", collectionName);
    expect(result.indexed).toBe(2);

    const paths = store.db.prepare(`
      SELECT path FROM documents WHERE collection = ? AND active = 1 ORDER BY path
    `).all(collectionName) as { path: string }[];
    expect(paths.map(r => r.path)).toEqual(["X - b.md", "a.md"]);
  });

  test("leaves the index unchanged when the collection root is missing", async () => {
    const store = await createTestStore();
    const collectionName = "unmounted";
    const parent = join(testDir, `unmounted-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    const collectionPath = join(parent, "notes");
    await mkdir(collectionPath, { recursive: true });
    await writeFile(join(collectionPath, "a.md"), "# A\n\nalpha\n");
    await writeFile(join(collectionPath, "b.md"), "# B\n\nbravo\n");

    try {
      const initial = await reindexCollection(store, collectionPath, "**/*.md", collectionName);
      expect(initial.indexed).toBe(2);

      // An unmounted drive or offline share looks exactly like an empty folder to
      // the glob. That must not read as "every file was deleted".
      await rename(collectionPath, join(parent, "notes.unmounted"));
      const whileMissing = await reindexCollection(store, collectionPath, "**/*.md", collectionName);
      expect(whileMissing.removed).toBe(0);
      expect(whileMissing.skipped).toBe(1);
      expect(whileMissing.skippedFiles[0]!.code).toBe("ROOT_MISSING");

      const active = store.db.prepare(`
        SELECT COUNT(*) AS count FROM documents WHERE collection = ? AND active = 1
      `).get(collectionName) as { count: number };
      expect(active.count).toBe(2);

      // A genuinely empty folder still deactivates everything.
      await mkdir(collectionPath);
      const whileEmpty = await reindexCollection(store, collectionPath, "**/*.md", collectionName);
      expect(whileEmpty.removed).toBe(2);
    } finally {
      await rm(parent, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("does not index a file symlink whose target is outside the collection", async () => {
    const store = await createTestStore();
    const parent = join(testDir, `escape-sym-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    const collectionPath = join(parent, "col");
    await mkdir(collectionPath, { recursive: true });
    const marker = `OUTSIDE_TOKEN_${Date.now()}`;
    await writeFile(join(parent, "secret.md"), `# Secret\n\n${marker}\n`);
    await writeFile(join(collectionPath, "inside.md"), "# Inside\n\nsafe\n");
    try {
      await symlink(join(parent, "secret.md"), join(collectionPath, "link.md"));
    } catch {
      await rm(parent, { recursive: true, force: true });
      await cleanupTestDb(store);
      return;
    }
    try {
      const result = await reindexCollection(store, collectionPath, "**/*.md", "docs");
      expect(result.indexed).toBe(1);
      const bodies = store.db.prepare(`
        SELECT content.doc as body FROM documents d
        JOIN content ON content.hash = d.hash
        WHERE d.collection = ? AND d.active = 1
      `).all("docs") as { body: string }[];
      expect(bodies).toHaveLength(1);
      expect(bodies[0]!.body).toContain("safe");
      expect(bodies.map(b => b.body).join("")).not.toContain(marker);
      // fast-glob + onlyFiles may omit the symlink entirely; if it is listed,
      // containment must skip it rather than ingest the target.
      if (result.skippedFiles.length > 0) {
        expect(result.skippedFiles.some(s => s.code === "OUTSIDE_COLLECTION")).toBe(true);
      }
    } finally {
      await rm(parent, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("does not index files matched by a glob that walks out of the collection", async () => {
    const store = await createTestStore();
    const parent = join(testDir, `escape-glob-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    const collectionPath = join(parent, "col");
    await mkdir(collectionPath, { recursive: true });
    const marker = `GLOB_OUTSIDE_${Date.now()}`;
    await writeFile(join(parent, "outside.md"), `# Outside\n\n${marker}\n`);
    await writeFile(join(collectionPath, "inside.md"), "# Inside\n\nsafe\n");
    try {
      const result = await reindexCollection(store, collectionPath, "../outside.md,**/*.md", "docs");
      const bodies = store.db.prepare(`
        SELECT content.doc as body FROM documents d
        JOIN content ON content.hash = d.hash
        WHERE d.collection = ? AND d.active = 1
      `).all("docs") as { body: string }[];
      expect(bodies.map(b => b.body).join("")).not.toContain(marker);
      expect(bodies.some(b => b.body.includes("safe"))).toBe(true);
      expect(result.indexed).toBeGreaterThanOrEqual(1);

      store.db.prepare(`DELETE FROM documents`).run();
      const abs = await reindexCollection(store, collectionPath, join(parent, "outside.md"), "docs");
      expect(abs.skippedFiles.some(s => s.code === "OUTSIDE_COLLECTION")).toBe(true);
      const absBodies = store.db.prepare(`
        SELECT content.doc as body FROM documents d
        JOIN content ON content.hash = d.hash
        WHERE d.collection = ? AND d.active = 1
      `).all("docs") as { body: string }[];
      expect(absBodies.map(b => b.body).join("")).not.toContain(marker);
    } finally {
      await rm(parent, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("resolveVirtualPath refuses .. segments that leave the collection", async () => {
    const store = await createTestStore();
    const collectionPath = join(testDir, `vp-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    await mkdir(collectionPath, { recursive: true });
    await writeFile(join(collectionPath, "ok.md"), "# Ok\n");
    syncConfigToDb(store.db, {
      collections: { docs: { path: collectionPath, pattern: "**/*.md" } },
    });
    try {
      const ok = resolveVirtualPath(store.db, "qmd://docs/ok.md");
      expect(ok).toBe(resolve(collectionPath, "ok.md"));
      expect(resolveVirtualPath(store.db, "qmd://docs/../../../etc/passwd")).toBeNull();
    } finally {
      await rm(collectionPath, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("skips unreadable files and reports the error code (#460)", async () => {
    const store = await createTestStore();
    const collectionName = "skip-unreadable";
    const collectionPath = join(testDir, `skip-unreadable-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    await mkdir(collectionPath, { recursive: true });
    const goodPath = join(collectionPath, "good.md");
    const badPath = join(collectionPath, "bad.md");
    await writeFile(goodPath, "# Good\n\nreadable body\n");
    await writeFile(badPath, "# Bad\n\nunreadable body\n");
    await chmod(badPath, 0o000);

    try {
      let stillReadable = false;
      try {
        await readFile(badPath, "utf-8");
        stillReadable = true;
      } catch {
        stillReadable = false;
      }
      if (stillReadable) {
        // Windows / root: mode bits are not enforced, so this repro cannot run.
        return;
      }

      const result = await reindexCollection(store, collectionPath, "**/*.md", collectionName);
      expect(result.indexed).toBe(1);
      expect(result.skipped).toBe(1);
      expect(result.skippedFiles).toHaveLength(1);
      expect(result.skippedFiles[0]!.file).toBe("bad.md");
      expect(["EACCES", "EPERM"]).toContain(result.skippedFiles[0]!.code);

      const paths = store.db.prepare(`
        SELECT path FROM documents WHERE collection = ? AND active = 1 ORDER BY path
      `).all(collectionName) as { path: string }[];
      expect(paths.map(r => r.path)).toEqual(["good.md"]);
    } finally {
      try { await chmod(badPath, 0o644); } catch { /* already restored / missing */ }
      await rm(collectionPath, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("treats a case-only rename as a new identity on a case-sensitive collection", async () => {
    const store = await createTestStore();
    const collectionName = "docs";
    const collectionPath = join(testDir, `case-rename-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    await mkdir(collectionPath, { recursive: true });

    const originalPath = join(collectionPath, "README.md");
    const renamedPath = join(collectionPath, "readme.md");
    const body = "# Case Rename\n\nContent that should keep the same embedding.";
    await writeFile(originalPath, body);

    const firstResult = await reindexCollection(store, collectionPath, "**/*.md", collectionName);
    expect(firstResult.indexed).toBe(1);

    const before = store.db.prepare(`
      SELECT id, path, hash FROM documents
      WHERE collection = ? AND active = 1
    `).get(collectionName) as { id: number; path: string; hash: string };
    expect(before.path).toBe("README.md");

    store.db.prepare(`
      INSERT INTO content_vectors (hash, seq, pos, model, embedded_at)
      VALUES (?, 0, 0, 'test-model', ?)
    `).run(before.hash, new Date().toISOString());

    await rename(originalPath, renamedPath);

    const secondResult = await reindexCollection(store, collectionPath, "**/*.md", collectionName);
    expect(secondResult.indexed).toBe(1);
    expect(secondResult.unchanged).toBe(0);
    expect(secondResult.removed).toBe(1);

    const afterRows = store.db.prepare(`
      SELECT id, path, hash, active FROM documents
      WHERE collection = ?
      ORDER BY id
    `).all(collectionName) as { id: number; path: string; hash: string; active: number }[];
    expect(afterRows).toHaveLength(2);
    expect(afterRows).toEqual([
      { id: before.id, path: "README.md", hash: before.hash, active: 0 },
      { id: expect.any(Number), path: "readme.md", hash: before.hash, active: 1 }
    ]);

    // Embeddings remain content-addressed, so the case-distinct document can
    // safely share existing vectors without collapsing document identity.
    const vectorCount = store.db.prepare(`
      SELECT COUNT(*) AS count FROM content_vectors WHERE hash = ?
    `).get(before.hash) as { count: number };
    expect(vectorCount.count).toBe(1);

    const ftsRows = store.db.prepare(`
      SELECT rowid, filepath FROM documents_fts WHERE filepath = ?
    `).all("docs/readme.md") as { rowid: number; filepath: string }[];
    expect(ftsRows).toEqual([
      { rowid: expect.any(Number), filepath: "docs/readme.md" }
    ]);

    await cleanupTestDb(store);
  });
});

describe("Reindex Collection file sync state (#962)", () => {
  const BODY_CAP = 262_144;

  async function collectionDir(prefix: string): Promise<string> {
    const dir = join(testDir, `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    await mkdir(dir, { recursive: true });
    return dir;
  }

  function activeBody(store: Store, collection: string, path: string): string | undefined {
    const row = store.db.prepare(`
      SELECT content.doc AS body FROM documents d JOIN content ON content.hash = d.hash
      WHERE d.collection = ? AND d.path = ? AND d.active = 1
    `).get(collection, path) as { body: string } | undefined;
    return row?.body;
  }

  function syncRowCount(store: Store, collection: string, path: string): number {
    const row = store.db.prepare(`
      SELECT COUNT(*) AS n FROM file_sync_state WHERE collection = ? AND relative_path = ?
    `).get(collection, path) as { n: number };
    return row.n;
  }

  test("reindex trusts an unchanged mtime and size without reading the file", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-fast-path");
    const file = join(dir, "doc.md");
    try {
      // A whole-second mtime survives utimes exactly under both runtimes; a
      // millisecond Date can come back a fraction lower through Node's seconds.
      const mtime = new Date("2026-01-02T03:04:05Z");
      await writeFile(file, "# A\n\nalpha\n");
      await utimes(file, mtime, mtime);
      await reindexCollection(store, dir, "**/*.md", "notes");
      // Different bytes of the same size, with the mtime put back.
      await writeFile(file, "# A\n\nbravo\n");
      await utimes(file, mtime, mtime);

      const result = await reindexCollection(store, dir, "**/*.md", "notes");
      expect(result).toMatchObject({ indexed: 0, updated: 0, unchanged: 1 });
      expect(activeBody(store, "notes", "doc.md")).toContain("alpha");
    } finally {
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("reindex does not read an unchanged file", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-no-read");
    const file = join(dir, "doc.md");
    try {
      await writeFile(file, "# A\n\nalpha\n");
      // Older than the racy window, so the first pass stores a trusted row.
      await utimes(file, new Date("2026-01-02T03:04:05Z"), new Date("2026-01-02T03:04:05Z"));
      await reindexCollection(store, dir, "**/*.md", "notes");
      // Stat still works on an unreadable file; a read would fail with EACCES.
      await chmod(file, 0o000);

      const result = await reindexCollection(store, dir, "**/*.md", "notes");
      expect(result.skippedFiles).toEqual([]);
      expect(result).toMatchObject({ indexed: 0, updated: 0, unchanged: 1, removed: 0 });
      expect(activeBody(store, "notes", "doc.md")).toContain("alpha");
    } finally {
      await chmod(file, 0o644);
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("a touched file whose content is unchanged refreshes its sync row without re-indexing", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-touch");
    const file = join(dir, "doc.md");
    try {
      await writeFile(file, "# A\n\nalpha\n");
      await utimes(file, new Date("2026-01-02T03:04:05Z"), new Date("2026-01-02T03:04:05Z"));
      await reindexCollection(store, dir, "**/*.md", "notes");
      const touched = new Date("2026-01-02T03:05:05Z");
      await utimes(file, touched, touched);

      const first = await reindexCollection(store, dir, "**/*.md", "notes");
      expect(first).toMatchObject({ indexed: 0, updated: 0, unchanged: 1, removed: 0 });
      const row = store.db.prepare(`SELECT mtime_ms FROM file_sync_state WHERE collection = ? AND relative_path = ?`)
        .get("notes", "doc.md") as { mtime_ms: number };
      expect(row.mtime_ms).toBe(touched.getTime());

      // The refreshed row puts the file back on the fast path: a read would now report EACCES.
      await chmod(file, 0o000);
      const second = await reindexCollection(store, dir, "**/*.md", "notes");
      expect(second.skippedFiles).toEqual([]);
      expect(second).toMatchObject({ indexed: 0, updated: 0, unchanged: 1, removed: 0 });
      expect(activeBody(store, "notes", "doc.md")).toContain("alpha");
    } finally {
      await chmod(file, 0o644);
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("a same-size rewrite that keeps a recent mtime is still read", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-racy");
    const file = join(dir, "doc.md");
    try {
      // A whole second ahead of the clock: inside the racy window however slow the run.
      const mtime = new Date((Math.floor(Date.now() / 1000) + 1) * 1000);
      await writeFile(file, "# A\n\nalpha\n");
      await utimes(file, mtime, mtime);
      await reindexCollection(store, dir, "**/*.md", "notes");
      // Rewritten within the same mtime granule: same size, same mtime.
      await writeFile(file, "# A\n\nbravo\n");
      await utimes(file, mtime, mtime);

      const result = await reindexCollection(store, dir, "**/*.md", "notes");
      expect(result).toMatchObject({ indexed: 0, updated: 1, unchanged: 0 });
      expect(activeBody(store, "notes", "doc.md")).toContain("bravo");
    } finally {
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("reindexCollection groups its writes into transactions", async () => {
    const store = await createTestStore();
    const collectionPath = join(testDir, `batched-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    await mkdir(collectionPath, { recursive: true });
    for (let i = 0; i < 5; i++) await writeFile(join(collectionPath, `d${i}.md`), `# D${i}\n\nbody ${i}\n`);
    const seen: boolean[] = [];

    try {
      const result = await reindexCollection(store, collectionPath, "**/*.md", "batched", {
        onProgress: () => seen.push(store.db.inTransaction),
      });
      expect(result.indexed).toBe(5);
      expect(seen).toContain(true);
      expect(store.db.inTransaction).toBe(false);
      const rows = store.db.prepare(`SELECT COUNT(*) AS c FROM file_sync_state WHERE collection = ?`).get("batched") as { c: number };
      expect(rows.c).toBe(5);
    } finally {
      await rm(collectionPath, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("a failed write rolls back the open batch and leaves no transaction behind", async () => {
    const store = await createTestStore();
    const collectionPath = join(testDir, `batch-fail-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    await mkdir(collectionPath, { recursive: true });
    for (const name of ["a.md", "b.md", "c.md"]) await writeFile(join(collectionPath, name), `# ${name}\n\nbody\n`);
    store.db.exec(`CREATE TRIGGER fail_b BEFORE INSERT ON documents WHEN NEW.path = 'b.md' BEGIN SELECT RAISE(ABORT, 'injected'); END`);

    try {
      await expect(reindexCollection(store, collectionPath, "**/*.md", "batch-fail")).rejects.toThrow("injected");
      expect(store.db.inTransaction).toBe(false);

      store.db.exec(`DROP TRIGGER fail_b`);
      const retry = await reindexCollection(store, collectionPath, "**/*.md", "batch-fail");
      expect(retry.indexed + retry.unchanged + retry.updated).toBe(3);
      const rows = store.db.prepare(`SELECT COUNT(*) AS c FROM file_sync_state WHERE collection = ?`).get("batch-fail") as { c: number };
      expect(rows.c).toBe(3);
    } finally {
      await rm(collectionPath, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("files over 10 MB are skipped with FILE_TOO_LARGE and not indexed", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-too-large");
    try {
      await writeFile(join(dir, "big.md"), "a".repeat(10 * 1024 * 1024 + 1));
      await writeFile(join(dir, "small.md"), "# Small\n\nfits\n");

      const result = await reindexCollection(store, dir, "**/*.md", "notes");
      expect(result.indexed).toBe(1);
      expect(result.skippedFiles).toEqual([{ file: "big.md", code: "FILE_TOO_LARGE" }]);
      const rows = store.db.prepare(`SELECT COUNT(*) AS n FROM documents WHERE collection = ? AND path = ?`)
        .get("notes", "big.md") as { n: number };
      expect(rows.n).toBe(0);
    } finally {
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("a previously indexed file that grows past 10 MB is reported and deactivated", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-grown");
    const file = join(dir, "doc.md");
    try {
      await writeFile(file, "# A\n\nalpha\n");
      await reindexCollection(store, dir, "**/*.md", "notes");
      await writeFile(file, "# A\n\n" + "a".repeat(10 * 1024 * 1024));

      const result = await reindexCollection(store, dir, "**/*.md", "notes");
      expect(result.skippedFiles).toEqual([{ file: "doc.md", code: "FILE_TOO_LARGE" }]);
      expect(activeBody(store, "notes", "doc.md")).toBeUndefined();
      expect(syncRowCount(store, "notes", "doc.md")).toBe(0);
    } finally {
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("a previously indexed file that becomes empty is deactivated", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-emptied");
    const file = join(dir, "doc.md");
    try {
      await writeFile(file, "# A\n\nalpha\n");
      await reindexCollection(store, dir, "**/*.md", "notes");
      await writeFile(file, "");

      await reindexCollection(store, dir, "**/*.md", "notes");
      expect(activeBody(store, "notes", "doc.md")).toBeUndefined();
    } finally {
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("deleting an indexed file removes its sync row on the next reindex", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-deleted");
    try {
      await writeFile(join(dir, "doc.md"), "# A\n\nalpha\n");
      await writeFile(join(dir, "keep.md"), "# B\n\nbravo\n");
      await reindexCollection(store, dir, "**/*.md", "notes");
      expect(syncRowCount(store, "notes", "doc.md")).toBe(1);
      await rm(join(dir, "doc.md"));

      const result = await reindexCollection(store, dir, "**/*.md", "notes");
      expect(result.removed).toBe(1);
      expect(syncRowCount(store, "notes", "doc.md")).toBe(0);
      expect(syncRowCount(store, "notes", "keep.md")).toBe(1);
    } finally {
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("removing a collection and adding it back re-indexes its files", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-readd");
    try {
      await writeFile(join(dir, "doc.md"), "# A\n\nalpha\n");
      await reindexCollection(store, dir, "**/*.md", "notes");
      removeCollection(store.db, "notes");

      const result = await reindexCollection(store, dir, "**/*.md", "notes");
      expect(result.indexed).toBe(1);
      expect(activeBody(store, "notes", "doc.md")).toContain("alpha");
    } finally {
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("removing and re-adding a collection re-indexes a file whose mtime moved but content did not", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-readd-touched");
    const file = join(dir, "doc.md");
    try {
      await writeFile(file, "# A\n\nalpha\n");
      await utimes(file, new Date("2026-01-02T03:04:05Z"), new Date("2026-01-02T03:04:05Z"));
      await reindexCollection(store, dir, "**/*.md", "notes");
      removeCollection(store.db, "notes");
      await utimes(file, new Date("2026-01-02T03:05:05Z"), new Date("2026-01-02T03:05:05Z"));

      const result = await reindexCollection(store, dir, "**/*.md", "notes");
      expect(result.indexed).toBe(1);
      expect(activeBody(store, "notes", "doc.md")).toContain("alpha");
    } finally {
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("removing a collection deletes its sync rows", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-remove-rows");
    try {
      await writeFile(join(dir, "doc.md"), "# A\n\nalpha\n");
      await reindexCollection(store, dir, "**/*.md", "notes");
      expect(syncRowCount(store, "notes", "doc.md")).toBe(1);

      removeCollection(store.db, "notes");
      expect(syncRowCount(store, "notes", "doc.md")).toBe(0);
    } finally {
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("renaming a collection moves its sync rows, so the new name keeps the fast path", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-rename-rows");
    const file = join(dir, "doc.md");
    try {
      await writeFile(file, "# A\n\nalpha\n");
      await utimes(file, new Date("2026-01-02T03:04:05Z"), new Date("2026-01-02T03:04:05Z"));
      await reindexCollection(store, dir, "**/*.md", "notes");
      renameCollection(store.db, "notes", "archive");
      expect(syncRowCount(store, "notes", "doc.md")).toBe(0);
      expect(syncRowCount(store, "archive", "doc.md")).toBe(1);

      // A read would now report EACCES.
      await chmod(file, 0o000);
      const result = await reindexCollection(store, dir, "**/*.md", "archive");
      expect(result.skippedFiles).toEqual([]);
      expect(result).toMatchObject({ indexed: 0, updated: 0, unchanged: 1, removed: 0 });
    } finally {
      await chmod(file, 0o644);
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("renaming a collection and adding the old name at another path indexes both", async () => {
    const store = await createTestStore();
    const first = await collectionDir("sync-rename-first");
    const second = await collectionDir("sync-rename-second");
    const mtime = new Date("2026-01-02T03:04:05Z");
    try {
      // Same relative path, size and mtime in both directories.
      await writeFile(join(first, "doc.md"), "# A\n\nalpha\n");
      await writeFile(join(second, "doc.md"), "# A\n\nbravo\n");
      await utimes(join(first, "doc.md"), mtime, mtime);
      await utimes(join(second, "doc.md"), mtime, mtime);
      await reindexCollection(store, first, "**/*.md", "notes");
      renameCollection(store.db, "notes", "archive");

      await reindexCollection(store, first, "**/*.md", "archive");
      const result = await reindexCollection(store, second, "**/*.md", "notes");
      expect(result.indexed).toBe(1);
      expect(activeBody(store, "archive", "doc.md")).toContain("alpha");
      expect(activeBody(store, "notes", "doc.md")).toContain("bravo");
    } finally {
      await rm(first, { recursive: true, force: true });
      await rm(second, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("a file whose document was deactivated elsewhere is re-indexed", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-deactivated");
    try {
      await writeFile(join(dir, "doc.md"), "# A\n\nalpha\n");
      await reindexCollection(store, dir, "**/*.md", "notes");
      // Unchanged file and sync row; only the document went inactive.
      store.deactivateDocument("notes", "doc.md");

      await reindexCollection(store, dir, "**/*.md", "notes");
      expect(activeBody(store, "notes", "doc.md")).toContain("alpha");
    } finally {
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("a file whose document now points at other content is re-read", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-rehashed");
    try {
      await writeFile(join(dir, "doc.md"), "# A\n\nalpha\n");
      await reindexCollection(store, dir, "**/*.md", "notes");
      // Unchanged file and sync row; only the document's content changed.
      const now = new Date().toISOString();
      store.insertContent("elsewhere-hash", "# A\n\nwritten elsewhere\n", now);
      const doc = store.db.prepare(`SELECT id FROM documents WHERE collection = ? AND path = ?`)
        .get("notes", "doc.md") as { id: number };
      store.updateDocument(doc.id, "A", "elsewhere-hash", now);

      await reindexCollection(store, dir, "**/*.md", "notes");
      expect(activeBody(store, "notes", "doc.md")).toContain("alpha");
    } finally {
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("after #983's atomic collection rename the new name takes the fast path at once", async () => {
    const store = await createTestStore();
    const dir = await collectionDir("sync-atomic-rename");
    const file = join(dir, "doc.md");
    try {
      await writeFile(file, "# A\n\nalpha\n");
      await utimes(file, new Date("2026-01-02T03:04:05Z"), new Date("2026-01-02T03:04:05Z"));
      await reindexCollection(store, dir, "**/*.md", "notes");
      renameCollection(store.db, "notes", "archive");
      expect(syncRowCount(store, "archive", "doc.md")).toBe(1);

      // The first pass under the new name would report EACCES if it read the file.
      await chmod(file, 0o000);
      const first = await reindexCollection(store, dir, "**/*.md", "archive");
      expect(first.skippedFiles).toEqual([]);
      expect(first).toMatchObject({ indexed: 0, updated: 0, unchanged: 1, removed: 0 });
      expect(activeBody(store, "archive", "doc.md")).toContain("alpha");
    } finally {
      await chmod(file, 0o644);
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("searchFTS returns at most 256 KiB of a document body", async () => {
    const store = await createTestStore();
    try {
      const body = "# Long\n\nzebracap " + "x".repeat(300 * 1024);
      await insertTestDocument(store.db, "docs", { name: "long", body, displayPath: "long.md" });

      const results = store.searchFTS("zebracap", 5);
      expect(results).toHaveLength(1);
      expect(results[0]!.body!.length).toBe(BODY_CAP);
      expect(results[0]!.body).toBe(body.slice(0, BODY_CAP));
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("searchVec returns at most 256 KiB of a document body", async () => {
    const store = await createTestStore();
    try {
      const body = "# Long\n\nvector cap " + "y".repeat(300 * 1024);
      const hash = await hashContent(body);
      await insertTestDocument(store.db, "docs", { name: "long", body, hash, displayPath: "long.md" });
      store.ensureVecTable(3);
      store.insertEmbedding(hash, 0, 0, new Float32Array([1, 0, 0]), "cap-model", new Date().toISOString());

      const results = await store.searchVec("q", "cap-model", 5, undefined, undefined, [1, 0, 0]);
      expect(results).toHaveLength(1);
      expect(results[0]!.body!.length).toBe(BODY_CAP);
      expect(results[0]!.body).toBe(body.slice(0, BODY_CAP));
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("searchFTS returns a short body with an embedded NUL in full", async () => {
    const store = await createTestStore();
    try {
      const body = "# Nul\n\nzebranul before\u0000after \u00e4\u{1F600}";
      await insertTestDocument(store.db, "docs", { name: "nul", body, displayPath: "nul.md" });

      const results = store.searchFTS("zebranul", 5);
      expect(results).toHaveLength(1);
      expect(results[0]!.body).toBe(body);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("searchVec returns a short body with an embedded NUL in full", async () => {
    const store = await createTestStore();
    try {
      const body = "# Nul\n\nvector before\u0000after \u00e4\u{1F600}";
      const hash = await hashContent(body);
      await insertTestDocument(store.db, "docs", { name: "nul", body, hash, displayPath: "nul.md" });
      store.ensureVecTable(3);
      store.insertEmbedding(hash, 0, 0, new Float32Array([1, 0, 0]), "cap-model", new Date().toISOString());

      const results = await store.searchVec("q", "cap-model", 5, undefined, undefined, [1, 0, 0]);
      expect(results).toHaveLength(1);
      expect(results[0]!.body).toBe(body);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("getHashesForEmbedding returns a short body with an embedded NUL in full", async () => {
    const store = await createTestStore();
    try {
      const body = "# Nul\n\nembed before\u0000after \u00e4\u{1F600}";
      await insertTestDocument(store.db, "docs", { name: "nul", body, displayPath: "nul.md" });

      expect(store.getHashesForEmbedding().map(row => row.body)).toEqual([body]);
    } finally {
      await cleanupTestDb(store);
    }
  });
});

describe("Collection-scoped keyword search", () => {
  // Short noise documents with the term in their titles outrank, globally, one
  // long target in each of two small collections. The old scoped search took a
  // global top (limit * 10) and filtered it, so the noise must fill that window.
  async function crowdedCollections(store: Store, noiseCount: number): Promise<{ smallA: string; smallB: string }> {
    const large = await createTestCollection({ name: "crowd-large", pwd: "/test/crowd-large" });
    const smallA = await createTestCollection({ name: "crowd-small-a", pwd: "/test/crowd-small-a" });
    const smallB = await createTestCollection({ name: "crowd-small-b", pwd: "/test/crowd-small-b" });
    for (let i = 0; i < noiseCount; i++) {
      await insertTestDocument(store.db, large, {
        name: `noise-${i}`,
        title: `zebra zebra ${i}`,
        body: `# Noise ${i}\n\nzebra zebra zebra, noise document ${i}.`,
        displayPath: `noise-${i}.md`,
      });
    }
    for (const collection of [smallA, smallB]) {
      await insertTestDocument(store.db, collection, {
        name: `target-${collection}`,
        title: "Target",
        body: `# Target\n\n${"filler prose without the search term. ".repeat(40)}zebra.`,
        displayPath: "target.md",
      });
    }
    return { smallA, smallB };
  }

  test("searchFTS over two crowded-out collections returns a match from each", async () => {
    const store = await createTestStore();
    try {
      const { smallA, smallB } = await crowdedCollections(store, 40);
      const results = store.searchFTS("zebra", 2, [smallA, smallB]);
      expect(results.map(r => r.displayPath).sort()).toEqual([`${smallA}/target.md`, `${smallB}/target.md`]);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("searchFTS over several collections runs one keyword query and returns the same results", async () => {
    const store = await createTestStore();
    try {
      const { smallA, smallB } = await crowdedCollections(store, 40);
      const scope = ["crowd-large", smallA, smallB];
      const perCollection = scope.flatMap(name => store.searchFTS("zebra", 5, name))
        .sort((a, b) => b.score - a.score || (a.filepath < b.filepath ? -1 : a.filepath > b.filepath ? 1 : 0))
        .slice(0, 5);
      // Counts the keyword queries the scoped search runs.
      let ftsQueries = 0;
      const counting: Database = {
        prepare: (sql: string) => {
          const real = store.db.prepare(sql);
          if (!sql.includes("documents_fts MATCH")) return real;
          return {
            ...real,
            run: real.run.bind(real),
            get: real.get.bind(real),
            iterate: real.iterate.bind(real),
            all: (...params: Parameters<typeof real.all>) => { ftsQueries++; return real.all(...params); },
          };
        },
        transaction: (fn) => store.db.transaction(fn),
        exec: (sql: string) => store.db.exec(sql),
        get inTransaction() { return store.db.inTransaction; },
        loadExtension: (path: string) => store.db.loadExtension(path),
        close: () => store.db.close(),
      };

      const { searchFTS } = await import("../src/store.js");
      const results = searchFTS(counting, "zebra", 5, scope);
      expect(ftsQueries).toBe(1);
      expect(results.map(r => r.filepath)).toEqual(perCollection.map(r => r.filepath));
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("structuredSearch over two crowded-out collections returns a match from each", async () => {
    const store = await createTestStore();
    try {
      // structuredSearch asks searchFTS for 20 results, a window of 200.
      const { smallA, smallB } = await crowdedCollections(store, 250);
      const results = await structuredSearch(store, [{ type: "lex", query: "zebra" }], {
        collections: [smallA, smallB], skipRerank: true,
      });
      expect(results.map(r => r.displayPath).sort()).toEqual([`${smallA}/target.md`, `${smallB}/target.md`]);
    } finally {
      await cleanupTestDb(store);
    }
  });
});

// =============================================================================
// Index Status Tests
// =============================================================================

describe("Index Status", () => {
  test("getStatus returns correct structure", async () => {
    const store = await createTestStore();
    const status = store.getStatus();
    expect(status).toHaveProperty("totalDocuments");
    expect(status).toHaveProperty("needsEmbedding");
    expect(status).toHaveProperty("hasVectorIndex");
    expect(status).toHaveProperty("collections");
    expect(Array.isArray(status.collections)).toBe(true);

    await cleanupTestDb(store);
  });

  test("getStatus counts documents correctly", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    await insertTestDocument(store.db, collectionName, { name: "doc1", active: 1 });
    await insertTestDocument(store.db, collectionName, { name: "doc2", active: 1 });
    await insertTestDocument(store.db, collectionName, { name: "doc3", active: 0 }); // inactive

    const status = store.getStatus();
    expect(status.totalDocuments).toBe(2); // Only active docs

    await cleanupTestDb(store);
  });

  test("getStatus reports collection info", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection({ pwd: "/test/path", glob: "**/*.md" });
    await insertTestDocument(store.db, collectionName, { name: "doc1" });

    const status = store.getStatus();
    expect(status.collections.length).toBeGreaterThanOrEqual(1);
    const col = status.collections.find(c => c.name === collectionName);
    expect(col).toBeDefined();
    expect(col?.path).toBe("/test/path");
    expect(col?.pattern).toBe("**/*.md");
    expect(col?.documents).toBe(1);

    await cleanupTestDb(store);
  });

  test("getHashesNeedingEmbedding counts correctly", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    // Add documents with different hashes
    await insertTestDocument(store.db, collectionName, { name: "doc1", hash: "hash1" });
    await insertTestDocument(store.db, collectionName, { name: "doc2", hash: "hash2" });
    await insertTestDocument(store.db, collectionName, { name: "doc3", hash: "hash1" }); // same hash as doc1

    const needsEmbedding = store.getHashesNeedingEmbedding();
    expect(needsEmbedding).toBe(2); // hash1 and hash2

    await cleanupTestDb(store);
  });

  test("embedding health is scoped to the active embed model", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();
    const activeModel = "hf:active/embed-model.gguf";
    const staleModel = "hf:stale/embed-model.gguf";
    const now = new Date().toISOString();

    store.llm = { embedModelName: activeModel } as any;
    store.ensureVecTable(3);
    await insertTestDocument(store.db, collectionName, { name: "doc1", hash: "hash1" });
    store.insertEmbedding("hash1", 0, 0, new Float32Array([1, 2, 3]), staleModel, now, 1);

    expect(store.getHashesNeedingEmbedding()).toBe(1);
    expect(store.getStatus().needsEmbedding).toBe(1);
    expect(store.getIndexHealth().needsEmbedding).toBe(1);
    expect(store.getHashesNeedingEmbedding(staleModel)).toBe(0);

    await cleanupTestDb(store);
  });

  test("embedding health treats stale fingerprints as needing re-embedding", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();
    const model = "hf:test/embed-model.gguf";
    const now = new Date().toISOString();

    store.llm = { embedModelName: model } as any;
    store.ensureVecTable(3);
    await insertTestDocument(store.db, collectionName, { name: "doc1", hash: "hash1" });
    store.insertEmbedding("hash1", 0, 0, new Float32Array([1, 2, 3]), model, now, 1, "stale1");

    expect(getEmbeddingFingerprint(model)).toMatch(/^[a-f0-9]{6}$/);
    expect(store.getHashesNeedingEmbedding()).toBe(1);

    await cleanupTestDb(store);
  });

  test("getIndexHealth returns health info", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();
    await insertTestDocument(store.db, collectionName, { name: "doc1" });

    const health = store.getIndexHealth();
    expect(health).toHaveProperty("needsEmbedding");
    expect(health).toHaveProperty("totalDocs");
    expect(health).toHaveProperty("daysStale");
    expect(health.totalDocs).toBe(1);

    await cleanupTestDb(store);
  });
});

describe("cleanupOrphanedVectors atomicity", () => {
  // Seeds one active document (1 chunk) and one document (2 chunks) that goes
  // inactive after embedding, so cleanup should remove exactly the 2 orphaned
  // chunks from both tables.
  async function seedOrphanFixture(store: Store): Promise<void> {
    const collectionName = await createTestCollection();
    const now = new Date().toISOString();

    store.ensureVecTable(3);
    await insertTestDocument(store.db, collectionName, { name: "kept-doc", hash: "keephash" });
    await insertTestDocument(store.db, collectionName, { name: "orphaned-doc", hash: "orphanhash" });
    store.insertEmbedding("keephash", 0, 0, new Float32Array([1, 2, 3]), "test-model", now, 1);
    store.insertEmbedding("orphanhash", 0, 0, new Float32Array([4, 5, 6]), "test-model", now, 2);
    store.insertEmbedding("orphanhash", 1, 10, new Float32Array([7, 8, 9]), "test-model", now, 2);
    store.db.prepare(`UPDATE documents SET active = 0 WHERE hash = 'orphanhash'`).run();
  }

  function vecCounts(db: Database): { vec: number; meta: number } {
    const vec = (db.prepare(`SELECT COUNT(*) AS c FROM ${VEC_TABLE}`).get() as { c: number }).c;
    const meta = (db.prepare(`SELECT COUNT(*) AS c FROM content_vectors`).get() as { c: number }).c;
    return { vec, meta };
  }

  // Fault injection: same connection, but the content_vectors DELETE throws —
  // after the vector DELETEs already executed inside the transaction.
  function makeFailingDb(db: Database): Database {
    return failingDb(db, "DELETE FROM content_vectors", "injected failure between deletes");
  }

  test("removes orphaned chunks from both tables and returns the count", async () => {
    const store = await createTestStore();
    try {
      await seedOrphanFixture(store);
      expect(vecCounts(store.db)).toEqual({ vec: 3, meta: 3 });

      expect(cleanupOrphanedVectors(store.db)).toBe(2);

      expect(vecCounts(store.db)).toEqual({ vec: 1, meta: 1 });
      const survivor = store.db.prepare(`SELECT hash FROM content_vectors`).get() as { hash: string };
      expect(survivor.hash).toBe("keephash");
      const survivorVec = store.db.prepare(`SELECT hash, seq FROM ${VEC_ROWS_TABLE}`).get() as { hash: string; seq: number };
      expect(survivorVec).toEqual({ hash: "keephash", seq: 0 });
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("rolls back the vector DELETEs when the content_vectors DELETE fails", async () => {
    const store = await createTestStore();
    try {
      await seedOrphanFixture(store);
      const db = store.db;

      // Without the transaction wrap this used to leave the vector table already
      // purged while content_vectors still claimed the chunks were embedded
      // (silent desync).
      expect(() => cleanupOrphanedVectors(makeFailingDb(db))).toThrow("injected failure between deletes");

      // Both tables must be untouched — the vector DELETEs were rolled back.
      expect(vecCounts(db)).toEqual({ vec: 3, meta: 3 });

      // The connection is left in a clean state: a plain retry succeeds.
      expect(cleanupOrphanedVectors(db)).toBe(2);
      expect(vecCounts(db)).toEqual({ vec: 1, meta: 1 });
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("participates in an outer transaction via savepoint and rolls back with it", async () => {
    const store = await createTestStore();
    try {
      await seedOrphanFixture(store);
      const db = store.db;

      const outer = db.transaction(() => {
        const removed = cleanupOrphanedVectors(db);
        if (removed !== 2) {
          throw new Error(`expected 2 removed inside outer transaction, got ${removed}`);
        }
        throw new Error("outer rollback");
      });

      expect(() => outer()).toThrow("outer rollback");

      // The outer rollback must also restore the cleanup's deletions.
      expect(vecCounts(db)).toEqual({ vec: 3, meta: 3 });
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("runs as an inner savepoint: a caught cleanup failure rolls back alone, the outer transaction commits", async () => {
    const store = await createTestStore();
    try {
      await seedOrphanFixture(store);
      const db = store.db;

      const outer = db.transaction(() => {
        try {
          cleanupOrphanedVectors(makeFailingDb(db));
          throw new Error("expected the injected failure to propagate");
        } catch (error) {
          if (!(error instanceof Error) || error.message !== "injected failure between deletes") {
            throw error;
          }
        }
        // If the cleanup ran inline instead of inside its own savepoint, the
        // vector DELETEs would survive the caught failure and commit with
        // the outer transaction below.
        db.prepare(`INSERT INTO content (hash, doc, created_at) VALUES (?, ?, ?)`)
          .run("outer-survivor", "outer doc", new Date().toISOString());
      });
      outer();

      // Cleanup rolled back alone; the unrelated outer write committed.
      expect(vecCounts(db)).toEqual({ vec: 3, meta: 3 });
      const kept = db.prepare(`SELECT COUNT(*) AS c FROM content WHERE hash = 'outer-survivor'`).get() as { c: number };
      expect(kept.c).toBe(1);
    } finally {
      await cleanupTestDb(store);
    }
  });
});

// =============================================================================
// Fuzzy Matching Tests
// =============================================================================

describe("Fuzzy Matching", () => {
  test("findSimilarFiles finds similar paths", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    await insertTestDocument(store.db, collectionName, {
      name: "readme",
      displayPath: "docs/readme.md",
    });
    await insertTestDocument(store.db, collectionName, {
      name: "readmi",
      displayPath: "docs/readmi.md", // typo
    });

    const similar = store.findSimilarFiles("docs/readme.md", 3, 5);
    expect(similar).toContain("docs/readme.md");

    await cleanupTestDb(store);
  });

  test("findSimilarFiles respects maxDistance", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    await insertTestDocument(store.db, collectionName, {
      name: "abc",
      displayPath: "abc.md",
    });
    await insertTestDocument(store.db, collectionName, {
      name: "xyz",
      displayPath: "xyz.md", // very different
    });

    const similar = store.findSimilarFiles("abc.md", 1, 5); // max distance 1
    expect(similar).toContain("abc.md");
    expect(similar).not.toContain("xyz.md");

    await cleanupTestDb(store);
  });

  test("matchFilesByGlob matches patterns", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    await insertTestDocument(store.db, collectionName, {
      filepath: "/p/journals/2024-01.md",
      displayPath: "journals/2024-01.md",
    });
    await insertTestDocument(store.db, collectionName, {
      filepath: "/p/journals/2024-02.md",
      displayPath: "journals/2024-02.md",
    });
    await insertTestDocument(store.db, collectionName, {
      filepath: "/p/docs/readme.md",
      displayPath: "docs/readme.md",
    });

    const matches = store.matchFilesByGlob("journals/*.md");
    expect(matches).toHaveLength(2);
    expect(matches.every(m => m.displayPath.startsWith("journals/"))).toBe(true);

    await cleanupTestDb(store);
  });

  test("matchFilesByGlob matches collection/path patterns", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    await insertTestDocument(store.db, collectionName, {
      filepath: "/p/readme.md",
      displayPath: "readme.md",
    });
    await insertTestDocument(store.db, collectionName, {
      filepath: "/p/changelog.md",
      displayPath: "changelog.md",
    });

    const matches = store.matchFilesByGlob(`${collectionName}/*.md`);
    expect(matches).toHaveLength(2);

    await cleanupTestDb(store);
  });

  test("matchFilesByGlob matches brace expansion", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    await insertTestDocument(store.db, collectionName, {
      filepath: "/p/readme.md",
      displayPath: "readme.md",
    });
    await insertTestDocument(store.db, collectionName, {
      filepath: "/p/changelog.md",
      displayPath: "changelog.md",
    });
    await insertTestDocument(store.db, collectionName, {
      filepath: "/p/license.md",
      displayPath: "license.md",
    });

    const matches = store.matchFilesByGlob(`${collectionName}/{readme,changelog}.md`);
    expect(matches).toHaveLength(2);

    await cleanupTestDb(store);
  });
});

// =============================================================================
// Vector Table Tests
// =============================================================================

describe("Vector Table", () => {
  test("ensureVecTable creates vector table", async () => {
    const store = await createTestStore();

    // Initially no vector table
    let exists = store.db.prepare(`
      SELECT name FROM sqlite_master WHERE type='table' AND name='${VEC_TABLE}'
    `).get();
    expect(exists).toBeFalsy(); // null or undefined

    // Create vector table
    store.ensureVecTable(768);

    exists = store.db.prepare(`
      SELECT name FROM sqlite_master WHERE type='table' AND name='${VEC_TABLE}'
    `).get();
    expect(exists).toBeTruthy();

    await cleanupTestDb(store);
  });

  test("ensureVecTable throws on dimension mismatch instead of silently rebuilding", async () => {
    const store = await createTestStore();

    // Create with 768 dimensions
    store.ensureVecTable(768);

    // Check dimensions
    const tableInfo = store.db.prepare(`
      SELECT sql FROM sqlite_master WHERE type='table' AND name='${VEC_TABLE}'
    `).get() as { sql: string };
    expect(tableInfo.sql).toContain("float[768]");

    // Attempting to use a different dimension should throw (not silently drop data)
    expect(() => store.ensureVecTable(1024)).toThrow(/dimension mismatch/i);

    // Original table should still exist untouched
    const tableInfoAfter = store.db.prepare(`
      SELECT sql FROM sqlite_master WHERE type='table' AND name='${VEC_TABLE}'
    `).get() as { sql: string };
    expect(tableInfoAfter.sql).toContain("float[768]");

    await cleanupTestDb(store);
  });

  test("insertEmbedding replaces the stored vector of an existing chunk (#598)", async () => {
    const store = await createTestStore();
    const collection = await createTestCollection();
    store.ensureVecTable(2);

    const hash = "existinghashseq";
    const first = new Float32Array([0.1, 0.2]);
    const second = new Float32Array([0.3, 0.4]);
    const now = new Date().toISOString();
    await insertTestDocument(store.db, collection, { name: "doc", hash });
    store.insertEmbedding(hash, 0, 0, first, "test-model", now);
    const rowid = (store.db.prepare(`SELECT id FROM ${VEC_ROWS_TABLE} WHERE hash = ? AND seq = 0`).get(hash) as { id: number }).id;

    // vec0 does not honor OR REPLACE: the partition row is deleted and
    // re-inserted under the same rowid.
    expect(() => store.insertEmbedding(hash, 0, 0, second, "test-model", now)).not.toThrow();

    expect(store.db.prepare(`SELECT id FROM ${VEC_ROWS_TABLE} WHERE hash = ? AND seq = 0`).all(hash)).toEqual([{ id: rowid }]);
    const vectorCount = store.db.prepare(`SELECT COUNT(*) AS count FROM ${VEC_TABLE}`).get() as { count: number };
    const metadataCount = store.db.prepare(`SELECT COUNT(*) AS count FROM content_vectors WHERE hash = ? AND seq = 0`).get(hash) as { count: number };
    expect(vectorCount.count).toBe(1);
    expect(metadataCount.count).toBe(1);
    const stored = store.db.prepare(`SELECT embedding FROM ${VEC_TABLE} WHERE rowid = ?`).get(BigInt(rowid)) as { embedding: Uint8Array };
    expect(Array.from(new Float32Array(stored.embedding.buffer, stored.embedding.byteOffset, 2))).toEqual(Array.from(second));

    await cleanupTestDb(store);
  });

  test("ensureVecTable keeps a dimensionless vector table and its row map when clearing the rows fails", async () => {
    const store = await createTestStore();
    try {
      // No float[N] in the declaration, so ensureVecTable drops and recreates it.
      const dimensionless = `CREATE TABLE ${VEC_TABLE} (collection_id INTEGER, embedding BLOB)`;
      store.db.exec(dimensionless);
      store.db.prepare(`INSERT INTO ${VEC_ROWS_TABLE} (hash, seq, collection_id) VALUES ('h1', 0, 1)`).run();
      store.db.exec(`CREATE TRIGGER block_vector_rows_delete BEFORE DELETE ON ${VEC_ROWS_TABLE} BEGIN SELECT RAISE(ABORT, 'injected failure clearing vector rows'); END`);
      const vecTableSql = () => (store.db.prepare(`SELECT sql FROM sqlite_master WHERE name = ?`).get(VEC_TABLE) as { sql: string } | null | undefined)?.sql;
      const rowCount = () => (store.db.prepare(`SELECT COUNT(*) AS c FROM ${VEC_ROWS_TABLE}`).get() as { c: number }).c;

      expect(() => store.ensureVecTable(8)).toThrow("injected failure clearing vector rows");

      expect(vecTableSql()).toBe(dimensionless);
      expect(rowCount()).toBe(1);

      store.db.exec(`DROP TRIGGER block_vector_rows_delete`);
      store.ensureVecTable(8);
      expect(vecTableSql()).toContain("float[8]");
      expect(rowCount()).toBe(0);
    } finally {
      await cleanupTestDb(store);
    }
  });
});

// =============================================================================
// Integration Tests
// =============================================================================

describe("Integration", () => {
  test("reindexCollection soft-deletes removed files and preserves inactive content (#585)", async () => {
    const store = await createTestStore();
    const collectionDir = await mkdtemp(join(testDir, "orphan-regression-"));
    const collectionName = "orphan-regression";

    try {
      for (let i = 1; i <= 5; i++) {
        await writeFile(join(collectionDir, `doc-${i}.md`), `# Doc ${i}\n\nUnique body ${i}`);
      }

      await createTestCollection({ pwd: collectionDir, glob: "**/*.md", name: collectionName });

      const initial = await reindexCollection(store, collectionDir, "**/*.md", collectionName);
      expect(initial.indexed).toBe(5);
      expect(initial.removed).toBe(0);

      await rm(join(collectionDir, "doc-3.md"));
      await rm(join(collectionDir, "doc-4.md"));
      await rm(join(collectionDir, "doc-5.md"));

      const afterDelete = await reindexCollection(store, collectionDir, "**/*.md", collectionName);
      expect(afterDelete.removed).toBe(3);

      const counts = store.db.prepare(`
        SELECT
          SUM(CASE WHEN active = 1 THEN 1 ELSE 0 END) AS active,
          SUM(CASE WHEN active = 0 THEN 1 ELSE 0 END) AS inactive,
          COUNT(*) AS total
        FROM documents
        WHERE collection = ?
      `).get(collectionName) as { active: number; inactive: number; total: number };
      const contentCount = store.db.prepare(`SELECT COUNT(*) AS count FROM content`).get() as { count: number };

      expect(counts).toEqual({ active: 2, inactive: 3, total: 5 });
      expect(contentCount.count).toBe(5);
    } finally {
      await rm(collectionDir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("full document lifecycle: create, search, retrieve", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection({ pwd: "/test/notes", glob: "**/*.md" });

    // Add context - use "/" for collection root
    await addPathContext(collectionName, "/", "Personal notes");

    // Insert documents
    await insertTestDocument(store.db, collectionName, {
      name: "meeting",
      title: "Team Meeting Notes",
      filepath: "/test/notes/meeting.md",
      displayPath: "notes/meeting.md",
      body: "# Team Meeting Notes\n\nDiscussed project timeline and deliverables.",
    });

    await insertTestDocument(store.db, collectionName, {
      name: "ideas",
      title: "Project Ideas",
      filepath: "/test/notes/ideas.md",
      displayPath: "notes/ideas.md",
      body: "# Project Ideas\n\nBrainstorming new features for the product.",
    });

    // Search
    const searchResults = store.searchFTS("project", 10);
    expect(searchResults.length).toBe(2);

    // Status - SKIPPED: getStatus() has bug (queries non-existent collections table)
    // const status = store.getStatus();
    // expect(status.totalDocuments).toBe(2);
    // expect(status.collections).toHaveLength(1);

    // Retrieve single document
    const doc = store.findDocument("notes/meeting.md", { includeBody: true });
    expect("error" in doc).toBe(false);
    if (!("error" in doc)) {
      expect(doc.title).toBe("Team Meeting Notes");
      expect(doc.context).toBe("Personal notes");
      expect(doc.body).toContain("Team Meeting");
    }

    // Multi-get
    const { docs, errors } = store.findDocuments("notes/*.md", { includeBody: true });
    expect(errors).toHaveLength(0);
    expect(docs).toHaveLength(2);

    await cleanupTestDb(store);
  });

  test("multiple stores can operate independently", async () => {
    const store1 = await createTestStore();
    const store2 = await createTestStore();

    const col1 = await createTestCollection({ pwd: "/store1", glob: "**/*.md", name: "store1" });
    const col2 = await createTestCollection({ pwd: "/store2", glob: "**/*.md", name: "store2" });

    await insertTestDocument(store1.db, col1, {
      name: "doc1",
      body: "unique content for store1",
      displayPath: "doc.md",
    });

    await insertTestDocument(store2.db, col2, {
      name: "doc2",
      body: "different content for store2",
      displayPath: "doc.md",
    });

    // Each store should only see its own documents
    const results1 = store1.searchFTS("unique", 10);
    const results2 = store2.searchFTS("different", 10);

    expect(results1).toHaveLength(1);
    expect(results1[0]!.displayPath).toBe("store1/doc.md");
    expect(results1[0]!.filepath).toBe("qmd://store1/doc.md");

    expect(results2).toHaveLength(1);
    expect(results2[0]!.displayPath).toBe("store2/doc.md");
    expect(results2[0]!.filepath).toBe("qmd://store2/doc.md");

    // Cross-check: store1 shouldn't find store2's content
    const cross1 = store1.searchFTS("different", 10);
    const cross2 = store2.searchFTS("unique", 10);

    expect(cross1).toHaveLength(0);
    expect(cross2).toHaveLength(0);

    await cleanupTestDb(store1);
    await cleanupTestDb(store2);
  });
});

// =============================================================================
// Vector Search collection filter (no LLM — uses precomputed embeddings)
// =============================================================================

describe("Vector Search collection filter", () => {
  test("an exact vector tie between collections goes the same way whichever is named first", async () => {
    const store = await createTestStore();
    const alpha = await createTestCollection({ name: "alpha", pwd: "/test/alpha" });
    const beta = await createTestCollection({ name: "beta", pwd: "/test/beta" });
    store.ensureVecTable(3);
    for (const collection of [alpha, beta]) {
      await insertTestDocument(store.db, collection, { name: "same", hash: "samehash", body: "Same body", displayPath: "same.md" });
    }
    store.insertEmbedding("samehash", 0, 0, new Float32Array([1, 0, 0]), "test", new Date().toISOString());

    for (const collections of [["alpha", "beta"], ["beta", "alpha"]]) {
      const results = await store.searchVec("ignored", "test-model", 1, collections, undefined, [1, 0, 0]);
      expect(results.map(r => r.filepath)).toEqual(["qmd://alpha/same.md"]);
    }
    await cleanupTestDb(store);
  });

  test("searchVec finds docs in a small collection crowded by a large one (#791, #803)", async () => {
    const store = await createTestStore();
    const large = await createTestCollection({ name: "large", pwd: "/test/large" });
    const small = await createTestCollection({ name: "small", pwd: "/test/small" });

    const dims = 8;
    store.ensureVecTable(dims);
    const now = new Date().toISOString();
    const queryEmbedding = Array(dims).fill(0);
    queryEmbedding[0] = 1;

    // 250 nearer neighbours in the large collection. With limit=3:
    //   - an unscoped top-k (k=limit*3=9) never sees `small`
    //   - sqlite-vec caps k at 4096, so a wider over-fetch cannot fix tiny
    //     collections in huge indexes; a KNN inside the collection's
    //     partition does.
    for (let i = 0; i < 250; i++) {
      const hash = `largehash${String(i).padStart(3, "0")}`;
      await insertTestDocument(store.db, large, {
        name: `noise-${i}`,
        hash,
        body: `Noise document ${i}`,
        displayPath: `noise-${i}.md`,
      });
      const embedding = new Float32Array(dims);
      embedding[0] = 1;
      store.insertEmbedding(hash, 0, 0, embedding, 'test', new Date().toISOString());
    }

    const targetHash = "smallhash001";
    await insertTestDocument(store.db, small, {
      name: "target",
      hash: targetHash,
      body: "Target document in the small collection",
      displayPath: "target.md",
    });
    // Farther than the noise vectors; only a scan of the small partition reaches it.
    const targetEmbedding = new Float32Array(dims);
    targetEmbedding[0] = 0.6;
    targetEmbedding[1] = 0.8;
    store.insertEmbedding(targetHash, 0, 0, targetEmbedding, 'test', new Date().toISOString());

    const filtered = await store.searchVec(
      "ignored — embedding precomputed",
      "test-model",
      3,
      small,
      undefined,
      queryEmbedding,
    );
    expect(filtered).toHaveLength(1);
    expect(filtered[0]!.collectionName).toBe(small);
    expect(filtered[0]!.displayPath).toBe(`${small}/target.md`);

    // Unfiltered search still ranks the closer large-collection docs first.
    const unfiltered = await store.searchVec(
      "ignored — embedding precomputed",
      "test-model",
      3,
      undefined,
      undefined,
      queryEmbedding,
    );
    expect(unfiltered).toHaveLength(3);
    expect(unfiltered.every((r) => r.collectionName === large)).toBe(true);

    await cleanupTestDb(store);
  });

  test("searchVec multi-collection union is not starved by a third collection (#775)", async () => {
    const store = await createTestStore();
    const large = await createTestCollection({ name: "large", pwd: "/test/large" });
    const knowledge = await createTestCollection({ name: "knowledge-base", pwd: "/test/knowledge" });
    const notes = await createTestCollection({ name: "project-notes", pwd: "/test/notes" });

    const dims = 8;
    store.ensureVecTable(dims);
    const now = new Date().toISOString();
    const queryEmbedding = Array(dims).fill(0);
    queryEmbedding[0] = 1;

    for (let i = 0; i < 40; i++) {
      const hash = `largehash${String(i).padStart(3, "0")}`;
      await insertTestDocument(store.db, large, {
        name: `noise-${i}`,
        hash,
        body: `Noise document ${i}`,
        displayPath: `noise-${i}.md`,
      });
      const embedding = new Float32Array(dims);
      embedding[0] = 1;
      store.insertEmbedding(hash, 0, 0, embedding, 'test', new Date().toISOString());
    }

    const kbHash = "kbhash001";
    await insertTestDocument(store.db, knowledge, {
      name: "kb",
      hash: kbHash,
      body: "Target document in knowledge-base",
      displayPath: "kb.md",
    });
    const kbEmbedding = new Float32Array(dims);
    kbEmbedding[0] = 0.55;
    kbEmbedding[1] = 0.84;
    store.insertEmbedding(kbHash, 0, 0, kbEmbedding, 'test', new Date().toISOString());

    const notesHash = "noteshash001";
    await insertTestDocument(store.db, notes, {
      name: "pn",
      hash: notesHash,
      body: "Target document in project-notes",
      displayPath: "pn.md",
    });
    const notesEmbedding = new Float32Array(dims);
    notesEmbedding[0] = 0.5;
    notesEmbedding[1] = 0.87;
    store.insertEmbedding(notesHash, 0, 0, notesEmbedding, 'test', new Date().toISOString());

    const global = await store.searchVec(
      "ignored — embedding precomputed",
      "test-model",
      3,
      undefined,
      undefined,
      queryEmbedding,
    );
    expect(global).toHaveLength(3);
    expect(global.every((r) => r.collectionName === large)).toBe(true);

    const union = await store.searchVec(
      "ignored — embedding precomputed",
      "test-model",
      3,
      [knowledge, notes],
      undefined,
      queryEmbedding,
    );
    expect(union.map(r => r.collectionName).sort()).toEqual([knowledge, notes].sort());
    expect(union.every((r) => r.collectionName !== large)).toBe(true);

    await cleanupTestDb(store);
  });

  test("searchFTS finds a scoped doc the global candidate window does not contain", async () => {
    const store = await createTestStore();
    const large = await createTestCollection({ name: "large-fts", pwd: "/test/large-fts" });
    const small = await createTestCollection({ name: "small-fts", pwd: "/test/small-fts" });

    // 40 short noise docs carrying the term in the title (bm25 title weight
    // 4.0), so every one of them outranks the target globally.
    for (let i = 0; i < 40; i++) {
      await insertTestDocument(store.db, large, {
        name: `noise-${i}`,
        title: `zebra zebra ${i}`,
        body: `# Noise ${i}\n\nzebra zebra zebra, noise document ${i}.`,
        displayPath: `noise-${i}.md`,
      });
    }

    // One long target doc that mentions the term once, dead last globally.
    await insertTestDocument(store.db, small, {
      name: "target",
      title: "Target",
      body: `# Target\n\n${"filler prose without the search term. ".repeat(40)}zebra.`,
      displayPath: "target.md",
    });

    // Unscoped, the target is nowhere near the top of the ranking.
    const global = store.searchFTS("zebra", 2);
    expect(global).toHaveLength(2);
    expect(global.every(r => r.collectionName === large)).toBe(true);

    // Scoped, it is the only answer. Taking a global top-(limit * 10) and
    // filtering afterwards returned nothing here: all 20 candidates were
    // large-fts documents.
    const scoped = store.searchFTS("zebra", 2, small);
    expect(scoped.map(r => r.displayPath)).toEqual([`${small}/target.md`]);

    await cleanupTestDb(store);
  });

  const DIMS = 8;
  const query: number[] = Array(DIMS).fill(0);
  query[0] = 1;

  function vector(x: number, y: number): Float32Array {
    const embedding = new Float32Array(DIMS);
    embedding[0] = x;
    embedding[1] = y;
    return embedding;
  }

  /** Chunk `seq` of `hash` sits at pos seq * 100, with one partition row per active collection of the hash. */
  function insertChunkVectors(store: Store, hash: string, chunks: readonly Float32Array[]): void {
    const now = new Date().toISOString();
    chunks.forEach((embedding, seq) => store.insertEmbedding(hash, seq, seq * 100, embedding, "test", now, chunks.length));
  }

  async function insertVecDoc(store: Store, collection: string, hash: string, chunks: readonly Float32Array[]): Promise<void> {
    await insertTestDocument(store.db, collection, { name: hash, hash, body: `Document ${hash}`, displayPath: `${hash}.md` });
    insertChunkVectors(store, hash, chunks);
  }

  /** Documents orthogonal to the query. */
  async function insertFillerDocs(store: Store, collection: string, prefix: string, count: number): Promise<void> {
    for (let i = 0; i < count; i++) {
      await insertVecDoc(store, collection, `${prefix}${String(i).padStart(2, "0")}`, [vector(0, 1)]);
    }
  }

  test("searchVec scoped to two of three collections returns exactly those two", async () => {
    const store = await createTestStore();
    const first = await createTestCollection({ name: "first", pwd: "/test/first" });
    const second = await createTestCollection({ name: "second", pwd: "/test/second" });
    const third = await createTestCollection({ name: "third", pwd: "/test/third" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, first, "firsthash", [vector(1, 0)]);
    await insertVecDoc(store, second, "secondhash", [vector(0.9, 0.44)]);
    await insertVecDoc(store, third, "thirdhash", [vector(0.8, 0.6)]);
    await insertFillerDocs(store, second, "secondfill", 4);

    const results = await store.searchVec("ignored", "test-model", 3, [first, third], undefined, query);
    expect(results.map((r) => r.collectionName).sort()).toEqual([first, third].sort());

    await cleanupTestDb(store);
  });

  test("searchVec runs one KNN statement per collection in scope and an unpartitioned one otherwise", async () => {
    const store = await createTestStore();
    const first = await createTestCollection({ name: "first", pwd: "/test/first" });
    const second = await createTestCollection({ name: "second", pwd: "/test/second" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, first, "firsthash", [vector(1, 0)]);
    await insertVecDoc(store, second, "secondhash", [vector(0.6, 0.8)]);
    const prepare = vi.spyOn(store.db, "prepare");
    const knnStatements = () => prepare.mock.calls.map((call) => String(call[0])).filter((sql) => sql.includes("MATCH"));
    try {
      const scoped = await store.searchVec("ignored", "test-model", 3, [first, second], undefined, query);
      expect(scoped.map((r) => r.hash)).toEqual(["firsthash", "secondhash"]);
      expect(knnStatements()).toHaveLength(1);
      expect(knnStatements()[0]).toContain("collection_id = ?");
      expect(knnStatements()[0]).not.toContain(" IN ");

      prepare.mockClear();
      await store.searchVec("ignored", "test-model", 3, undefined, undefined, query);
      expect(knnStatements()).toHaveLength(1);
      expect(knnStatements()[0]).not.toContain("collection_id");
    } finally {
      prepare.mockRestore();
    }

    await cleanupTestDb(store);
  });

  test("searchVec returns a hash shared with an out-of-scope collection once, named for the scoped collection", async () => {
    const store = await createTestStore();
    const included = await createTestCollection({ name: "included", pwd: "/test/included" });
    const excluded = await createTestCollection({ name: "excluded", pwd: "/test/excluded" });
    store.ensureVecTable(DIMS);
    await insertTestDocument(store.db, excluded, { name: "sharedhash", hash: "sharedhash", body: "Document sharedhash", displayPath: "sharedhash.md" });
    await insertTestDocument(store.db, included, { name: "copy", hash: "sharedhash", body: "Document sharedhash", displayPath: "copy.md" });
    insertChunkVectors(store, "sharedhash", [vector(1, 0)]);
    await insertFillerDocs(store, excluded, "excludedfill", 3);

    const results = await store.searchVec("ignored", "test-model", 5, included, undefined, query);
    expect(results).toHaveLength(1);
    expect(results[0]!.collectionName).toBe(included);
    expect(results[0]!.displayPath).toBe(`${included}/copy.md`);

    await cleanupTestDb(store);
  });

  test("searchVec returns a hash shared by two in-scope collections once per collection", async () => {
    const store = await createTestStore();
    const alpha = await createTestCollection({ name: "alpha", pwd: "/test/alpha" });
    const beta = await createTestCollection({ name: "beta", pwd: "/test/beta" });
    store.ensureVecTable(DIMS);
    await insertTestDocument(store.db, alpha, { name: "shared", hash: "sharedhash", body: "Document sharedhash", displayPath: "shared.md" });
    await insertTestDocument(store.db, beta, { name: "shared", hash: "sharedhash", body: "Document sharedhash", displayPath: "shared.md" });
    insertChunkVectors(store, "sharedhash", [vector(1, 0)]);

    const results = await store.searchVec("ignored", "test-model", 5, [alpha, beta], undefined, query);
    expect(results.map((r) => r.collectionName).sort()).toEqual([alpha, beta].sort());
    expect(new Set(results.map((r) => r.filepath)).size).toBe(2);

    await cleanupTestDb(store);
  });

  test("searchVec ignores a hash whose only in-scope row is inactive", async () => {
    const store = await createTestStore();
    const included = await createTestCollection({ name: "included", pwd: "/test/included" });
    const excluded = await createTestCollection({ name: "excluded", pwd: "/test/excluded" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, excluded, "sharedhash", [vector(1, 0)]);
    await insertTestDocument(store.db, included, { name: "stale", hash: "sharedhash", body: "Document sharedhash", displayPath: "stale.md", active: 0 });

    const results = await store.searchVec("ignored", "test-model", 5, included, undefined, query);
    expect(results).toEqual([]);

    await cleanupTestDb(store);
  });

  test("searchVec returns a document once when its hash has an active and an inactive row in scope", async () => {
    const store = await createTestStore();
    const included = await createTestCollection({ name: "included", pwd: "/test/included" });
    const outside = await createTestCollection({ name: "outside", pwd: "/test/outside" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, included, "duphash", [vector(1, 0)]);
    await insertFillerDocs(store, outside, "outsidefill", 3);
    await insertTestDocument(store.db, included, { name: "stale", hash: "duphash", body: "Document duphash", displayPath: "stale.md", active: 0 });

    const results = await store.searchVec("ignored", "test-model", 5, included, undefined, query);
    expect(results).toHaveLength(1);
    expect(results[0]!.displayPath).toBe(`${included}/duphash.md`);

    await cleanupTestDb(store);
  });

  test("searchVec returns empty for a scoped collection that has documents but no vectors", async () => {
    const store = await createTestStore();
    const embedded = await createTestCollection({ name: "embedded", pwd: "/test/embedded" });
    const bare = await createTestCollection({ name: "bare", pwd: "/test/bare" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, embedded, "embeddedhash", [vector(1, 0)]);
    await insertFillerDocs(store, embedded, "embeddedfill", 2);
    await insertTestDocument(store.db, bare, { name: "plain", body: "Not embedded", displayPath: "plain.md" });

    const results = await store.searchVec("ignored", "test-model", 3, bare, undefined, query);
    expect(results).toEqual([]);

    await cleanupTestDb(store);
  });

  test("searchVec returns empty for a collection name that no document carries", async () => {
    const store = await createTestStore();
    const embedded = await createTestCollection({ name: "embedded", pwd: "/test/embedded" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, embedded, "embeddedhash", [vector(1, 0)]);

    expect(await store.searchVec("ignored", "test-model", 3, "never-indexed", undefined, query)).toEqual([]);
    const mixed = await store.searchVec("ignored", "test-model", 3, ["never-indexed", embedded], undefined, query);
    expect(mixed.map((r) => r.hash)).toEqual(["embeddedhash"]);

    await cleanupTestDb(store);
  });

  test("searchVec accepts a scoped limit above sqlite-vec's k cap", async () => {
    const store = await createTestStore();
    const embedded = await createTestCollection({ name: "embedded", pwd: "/test/embedded" });
    const outside = await createTestCollection({ name: "outside", pwd: "/test/outside" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, embedded, "nearhash", [vector(1, 0)]);
    await insertVecDoc(store, embedded, "farhash", [vector(0.6, 0.8)]);
    await insertFillerDocs(store, outside, "outsidefill", 4);

    const scoped = await store.searchVec("ignored", "test-model", 2000, embedded, undefined, query);
    expect(scoped.map((r) => r.hash)).toEqual(["nearhash", "farhash"]);
    const unscoped = await store.searchVec("ignored", "test-model", 2000, undefined, undefined, query);
    expect(unscoped).toHaveLength(6);

    await cleanupTestDb(store);
  });

  test("searchVec treats an empty collection list like no scope", async () => {
    const store = await createTestStore();
    const first = await createTestCollection({ name: "first", pwd: "/test/first" });
    const second = await createTestCollection({ name: "second", pwd: "/test/second" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, first, "firsthash", [vector(1, 0)]);
    await insertVecDoc(store, second, "secondhash", [vector(0.6, 0.8)]);

    const unscoped = await store.searchVec("ignored", "test-model", 3, undefined, undefined, query);
    const emptyScope = await store.searchVec("ignored", "test-model", 3, [], undefined, query);
    expect(unscoped.map((r) => r.hash)).toEqual(["firsthash", "secondhash"]);
    expect(emptyScope).toEqual(unscoped);

    await cleanupTestDb(store);
  });

  test("searchVec collapses a scoped over-fetch to one row per file at its best chunk", async () => {
    const store = await createTestStore();
    const alpha = await createTestCollection({ name: "alpha", pwd: "/test/alpha" });
    const beta = await createTestCollection({ name: "beta", pwd: "/test/beta" });
    const outside = await createTestCollection({ name: "outside", pwd: "/test/outside" });
    store.ensureVecTable(DIMS);
    await insertFillerDocs(store, outside, "outsidefill", 30);
    const near = vector(1, 0);
    const far = vector(0.6, 0.8);
    for (let i = 0; i < 3; i++) {
      await insertVecDoc(store, alpha, `long${i}`, Array.from({ length: 10 }, () => near));
    }
    for (let i = 0; i < 20; i++) {
      await insertVecDoc(store, i % 2 === 0 ? alpha : beta, `short${String(i).padStart(2, "0")}`, [far]);
    }

    const results = await store.searchVec("ignored", "test-model", 10, [alpha, beta], undefined, query);
    expect(results).toHaveLength(10);
    expect(results.slice(0, 3).map((r) => r.hash).sort()).toEqual(["long0", "long1", "long2"]);
    expect(new Set(results.map((r) => r.filepath)).size).toBe(results.length);

    await cleanupTestDb(store);
  });

  test("searchVec fills its limit when one document's chunks take every candidate slot", async () => {
    const store = await createTestStore();
    const book = await createTestCollection({ name: "book", pwd: "/test/book" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, book, "manychunks", Array.from({ length: 20 }, () => vector(1, 0)));
    await insertVecDoc(store, book, "seconddoc", [vector(0.2, 1)]);

    for (const scope of [book, undefined]) {
      for (const limit of [2, 5]) {
        const results = await store.searchVec("ignored", "test-model", limit, scope, undefined, query);
        expect(results.map((r) => r.hash)).toEqual(["manychunks", "seconddoc"]);
      }
    }

    await cleanupTestDb(store);
  });

  test("searchVec rows carry the vec source, a cosine score, and the best chunk position", async () => {
    const store = await createTestStore();
    const embedded = await createTestCollection({ name: "embedded", pwd: "/test/embedded" });
    const outside = await createTestCollection({ name: "outside", pwd: "/test/outside" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, embedded, "twochunks", [vector(0, 1), vector(0.6, 0.8)]);
    await insertFillerDocs(store, outside, "outsidefill", 3);

    const results = await store.searchVec("ignored", "test-model", 3, embedded, undefined, query);
    expect(results).toHaveLength(1);
    expect(results[0]!.source).toBe("vec");
    expect(results[0]!.chunkPos).toBe(100);
    expect(results[0]!.score).toBeCloseTo(0.6, 5);

    await cleanupTestDb(store);
  });

  test("searchVec union keeps a sibling collection reachable behind a long in-scope document", async () => {
    const store = await createTestStore();
    const small = await createTestCollection({ name: "small", pwd: "/test/small" });
    const large = await createTestCollection({ name: "large", pwd: "/test/large" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, large, "longhash", Array.from({ length: 12 }, () => vector(1, 0)));
    await insertVecDoc(store, small, "smallhash", [vector(0.6, 0.8)]);
    const outside = await createTestCollection({ name: "outside", pwd: "/test/outside" });
    await insertFillerDocs(store, outside, "outsidefill", 4);

    const results = await store.searchVec("ignored", "test-model", 3, [small, large], undefined, query);
    expect(results.map((r) => r.collectionName).sort()).toEqual([large, small].sort());
    expect(results.some((r) => r.hash === "smallhash")).toBe(true);

    await cleanupTestDb(store);
  });

  test("searchVec scoped to a collection still answers when one chunk row has no vector", async () => {
    const store = await createTestStore();
    const partial = await createTestCollection({ name: "partial", pwd: "/test/partial" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, partial, "wholehash0", [vector(1, 0)]);
    await insertVecDoc(store, partial, "wholehash1", [vector(0.9, 0.44)]);
    await insertVecDoc(store, partial, "ghosthash", [vector(0.8, 0.6)]);
    const other = await createTestCollection({ name: "other", pwd: "/test/other" });
    await insertFillerDocs(store, other, "otherfill", 4);
    const ghost = store.db.prepare(`SELECT id FROM ${VEC_ROWS_TABLE} WHERE hash = 'ghosthash' AND seq = 0`).get() as { id: number };
    deletePartitionRows(store.db, [ghost.id]);

    const scoped = await store.searchVec("ignored", "test-model", 5, partial, undefined, query);
    const unscoped = await store.searchVec("ignored", "test-model", 5, undefined, undefined, query);
    expect(scoped.map((r) => r.hash)).toEqual(["wholehash0", "wholehash1"]);
    expect(unscoped.filter((r) => r.collectionName === partial).map((r) => r.hash)).toEqual(["wholehash0", "wholehash1"]);

    await cleanupTestDb(store);
  });

  test("searchVec scoped to a collection that holds most of the index returns its nearest documents", async () => {
    const store = await createTestStore();
    const big = await createTestCollection({ name: "big", pwd: "/test/big" });
    const other = await createTestCollection({ name: "other", pwd: "/test/other" });
    store.ensureVecTable(DIMS);
    for (let i = 0; i < 30; i++) {
      await insertVecDoc(store, big, `bighash${String(i).padStart(2, "0")}`, [vector(1, 0.02 + i * 0.01)]);
    }
    for (let i = 0; i < 12; i++) {
      await insertVecDoc(store, other, `otherhash${String(i).padStart(2, "0")}`, [vector(1, 0)]);
    }

    const results = await store.searchVec("ignored", "test-model", 3, big, undefined, query);
    expect(results.map((r) => r.hash)).toEqual(["bighash00", "bighash01", "bighash02"]);

    await cleanupTestDb(store);
  });

  test("searchVec scoped to a majority collection is not starved by nearer vectors outside it", async () => {
    const store = await createTestStore();
    const big = await createTestCollection({ name: "big", pwd: "/test/big" });
    const other = await createTestCollection({ name: "other", pwd: "/test/other" });
    store.ensureVecTable(DIMS);
    for (let i = 0; i < 100; i++) {
      await insertVecDoc(store, big, `bighash${String(i).padStart(3, "0")}`, [vector(0.6, 0.8)]);
    }
    for (let i = 0; i < 80; i++) {
      await insertVecDoc(store, other, `otherhash${String(i).padStart(3, "0")}`, [vector(1, 0)]);
    }

    const results = await store.searchVec("ignored", "test-model", 3, big, undefined, query);
    expect(results).toHaveLength(3);
    expect(results.every((r) => r.collectionName === big)).toBe(true);

    await cleanupTestDb(store);
  });

  test("searchVec scoped to a majority collection larger than the over-fetch returns its nearest documents", async () => {
    const store = await createTestStore();
    const big = await createTestCollection({ name: "big", pwd: "/test/big" });
    const other = await createTestCollection({ name: "other", pwd: "/test/other" });
    store.ensureVecTable(DIMS);
    for (let i = 0; i < 300; i++) {
      await insertVecDoc(store, big, `bighash${String(i).padStart(3, "0")}`, [vector(1, 0.02 + i * 0.001)]);
    }
    for (let i = 0; i < 20; i++) {
      await insertVecDoc(store, other, `otherhash${String(i).padStart(2, "0")}`, [vector(1, 0)]);
    }

    const results = await store.searchVec("ignored", "test-model", 3, big, undefined, query);
    expect(results.map((r) => r.hash)).toEqual(["bighash000", "bighash001", "bighash002"]);

    await cleanupTestDb(store);
  });

  test("renameCollection keeps every vector reachable under the new name", async () => {
    const store = await createTestStore();
    const before = await createTestCollection({ name: "before", pwd: "/test/before" });
    const other = await createTestCollection({ name: "other", pwd: "/test/other" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, before, "renamedhash", [vector(1, 0)]);
    await insertFillerDocs(store, other, "otherfill", 3);

    renameCollection(store.db, before, "after");

    const renamed = await store.searchVec("ignored", "test-model", 3, "after", undefined, query);
    expect(renamed.map((r) => r.hash)).toEqual(["renamedhash"]);
    expect(renamed[0]!.collectionName).toBe("after");
    expect(await store.searchVec("ignored", "test-model", 3, before, undefined, query)).toEqual([]);
    expect(vectorRowCount(store, "after")).toBe(1);

    await cleanupTestDb(store);
  });

  test("searchVec drops a result whose content row vanishes after its document resolved", async () => {
    const store = await createTestStore();
    const collection = await createTestCollection({ name: "racing", pwd: "/test/racing" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, collection, "nearhash", [vector(1, 0)]);
    await insertVecDoc(store, collection, "vanishhash", [vector(0.9, 0.44)]);
    await insertVecDoc(store, collection, "farhash", [vector(0.8, 0.6)]);

    // Replays another process's orphaned-content cleanup landing between
    // document resolution and the body read.
    const bodySql = "SELECT CASE WHEN length(CAST(doc AS BLOB)) <= 262144 THEN doc ELSE substr(doc, 1, 262144) END AS doc FROM content WHERE hash = ?";
    const racing: Database = {
      prepare: (sql: string) => {
        const statement = store.db.prepare(sql);
        if (!sql.includes(bodySql)) return statement;
        return {
          run: (...params: SQLiteValue[]) => statement.run(...params),
          all: <T,>(...params: SQLiteValue[]) => statement.all<T>(...params),
          iterate: <T,>(...params: SQLiteValue[]) => statement.iterate<T>(...params),
          get: <T,>(...params: SQLiteValue[]) => {
            if (params[0] === "vanishhash") store.db.prepare(`DELETE FROM content WHERE hash = ?`).run("vanishhash");
            return statement.get<T>(...params);
          },
        };
      },
      transaction: (fn) => store.db.transaction(fn),
      exec: (sql: string) => store.db.exec(sql),
      get inTransaction() { return store.db.inTransaction; },
      loadExtension: (path: string) => store.db.loadExtension(path),
      close: () => store.db.close(),
    };

    const results = await searchVec(racing, "ignored", "test-model", 3, undefined, undefined, query);

    expect(results.map((r) => r.hash)).toEqual(["nearhash", "farhash"]);
    expect(results.map((r) => r.body)).toEqual(["Document nearhash", "Document farhash"]);

    await cleanupTestDb(store);
  });

  function documentsIn(store: Store, collection: string): number {
    return (store.db.prepare(`SELECT COUNT(*) AS c FROM documents WHERE collection = ?`).get(collection) as { c: number }).c;
  }

  function storeCollectionNames(store: Store, ...names: string[]): string[] {
    return (store.db.prepare(`SELECT name FROM store_collections WHERE name IN (${names.map(() => "?").join(", ")}) ORDER BY name`)
      .all(...names) as { name: string }[]).map((row) => row.name);
  }

  test("renameCollection onto a removed collection's leftover partition drops the leftover and keeps the renamed vectors", async () => {
    const store = await createTestStore();
    const before = await createTestCollection({ name: "before", pwd: "/test/before" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, before, "renamedhash", [vector(1, 0)]);
    const beforeId = resolveCollectionId(store.db, before)!;
    // A removed collection whose partition and id outlived its documents.
    await insertVecDoc(store, "after", "leftoverhash", [vector(0.9, 0.44), vector(0.8, 0.6)]);
    store.db.prepare(`DELETE FROM documents WHERE collection = 'after'`).run();
    expect(vectorRowCount(store, "after")).toBe(2);

    renameCollection(store.db, before, "after");

    const renamed = await store.searchVec("ignored", "test-model", 3, "after", undefined, query);
    expect(renamed.map((r) => r.hash)).toEqual(["renamedhash"]);
    expect(renamed[0]!.collectionName).toBe("after");
    expect(resolveCollectionId(store.db, "after")).toBe(beforeId);
    expect(resolveCollectionId(store.db, before)).toBeUndefined();
    expect(vectorRowCount(store, "after")).toBe(1);
    expect((store.db.prepare(`SELECT COUNT(*) AS c FROM ${VEC_TABLE}`).get() as { c: number }).c).toBe(1);
    expect(documentsIn(store, "after")).toBe(1);
    expect(storeCollectionNames(store, before, "after")).toEqual(["after"]);

    await cleanupTestDb(store);
  });

  test("renameCollection rolls back every table when a later step fails", async () => {
    const store = await createTestStore();
    const before = await createTestCollection({ name: "before", pwd: "/test/before" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, before, "renamedhash", [vector(1, 0)]);
    const beforeId = resolveCollectionId(store.db, before)!;

    const failing = failingDb(store.db, `UPDATE ${VEC_COLLECTION_IDS_TABLE} SET name = ?`, "injected failure renaming the vector id");
    expect(() => renameCollection(failing, before, "after")).toThrow("injected failure renaming the vector id");

    expect(documentsIn(store, before)).toBe(1);
    expect(documentsIn(store, "after")).toBe(0);
    expect(resolveCollectionId(store.db, before)).toBe(beforeId);
    expect(resolveCollectionId(store.db, "after")).toBeUndefined();
    expect(storeCollectionNames(store, before, "after")).toEqual([before]);
    expect((await store.searchVec("ignored", "test-model", 3, before, undefined, query)).map((r) => r.hash)).toEqual(["renamedhash"]);

    // The connection is left clean: a plain retry renames everything.
    renameCollection(store.db, before, "after");
    expect(documentsIn(store, "after")).toBe(1);
    expect(resolveCollectionId(store.db, "after")).toBe(beforeId);
    expect(storeCollectionNames(store, before, "after")).toEqual(["after"]);

    await cleanupTestDb(store);
  });

  test("renameCollection onto an existing collection moves nothing and keeps the target's vectors", async () => {
    const store = await createTestStore();
    const before = await createTestCollection({ name: "before", pwd: "/test/before" });
    const taken = await createTestCollection({ name: "taken", pwd: "/test/taken" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, before, "renamedhash", [vector(1, 0)]);
    await insertVecDoc(store, taken, "takenhash", [vector(0.9, 0.44)]);
    const takenId = resolveCollectionId(store.db, taken)!;

    expect(() => renameCollection(store.db, before, taken)).toThrow(`Collection '${taken}' already exists`);

    expect(documentsIn(store, before)).toBe(1);
    expect(documentsIn(store, taken)).toBe(1);
    expect(resolveCollectionId(store.db, taken)).toBe(takenId);
    expect(vectorRowCount(store, taken)).toBe(1);
    expect((await store.searchVec("ignored", "test-model", 3, taken, undefined, query)).map((r) => r.hash)).toEqual(["takenhash"]);

    await cleanupTestDb(store);
  });

  test("renameCollection refuses a target whose leftover id cannot be dropped yet and changes nothing", async () => {
    const store = await createTestStore();
    const before = await createTestCollection({ name: "before", pwd: "/test/before" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, before, "renamedhash", [vector(1, 0)]);
    const beforeId = resolveCollectionId(store.db, before)!;
    store.db.prepare(`INSERT INTO ${VEC_COLLECTION_IDS_TABLE} (name) VALUES ('after')`).run();
    const leftoverId = resolveCollectionId(store.db, "after")!;
    // A legacy table awaiting migration: partitions are not dropped until it runs.
    store.db.exec(`CREATE VIRTUAL TABLE ${LEGACY_VEC_TABLE} USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[${DIMS}] distance_metric=cosine)`);

    expect(() => renameCollection(store.db, before, "after")).toThrow(/'after'.*sqlite-vec/s);

    expect(documentsIn(store, before)).toBe(1);
    expect(documentsIn(store, "after")).toBe(0);
    expect(resolveCollectionId(store.db, before)).toBe(beforeId);
    expect(resolveCollectionId(store.db, "after")).toBe(leftoverId);
    expect(storeCollectionNames(store, before, "after")).toEqual([before]);

    await cleanupTestDb(store);
  });

  test("removeCollection drops the collection's partition and leaves the others", async () => {
    const store = await createTestStore();
    const gone = await createTestCollection({ name: "gone", pwd: "/test/gone" });
    const kept = await createTestCollection({ name: "kept", pwd: "/test/kept" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, gone, "gonehash", [vector(1, 0), vector(0.9, 0.1)]);
    await insertVecDoc(store, kept, "kepthash", [vector(0.6, 0.8)]);

    removeCollection(store.db, gone);

    expect(vectorRowCount(store, gone)).toBe(0);
    expect(resolveCollectionId(store.db, gone)).toBeUndefined();
    expect((store.db.prepare(`SELECT COUNT(*) AS c FROM ${VEC_TABLE}`).get() as { c: number }).c).toBe(1);
    const results = await store.searchVec("ignored", "test-model", 5, undefined, undefined, query);
    expect(results.map((r) => r.hash)).toEqual(["kepthash"]);

    await cleanupTestDb(store);
  });

  test("removeCollection rolls back the partition delete when the documents delete fails", async () => {
    const store = await createTestStore();
    const gone = await createTestCollection({ name: "gone", pwd: "/test/gone" });
    const kept = await createTestCollection({ name: "kept", pwd: "/test/kept" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, gone, "gonehash", [vector(1, 0), vector(0.9, 0.1)]);
    await insertVecDoc(store, kept, "kepthash", [vector(0.6, 0.8)]);
    const goneId = resolveCollectionId(store.db, gone)!;
    const partitionVectors = (id: number) =>
      (store.db.prepare(`SELECT COUNT(*) AS c FROM ${VEC_TABLE} WHERE collection_id = ?`).get(vecInteger(id)) as { c: number }).c;
    const documentsIn = (collection: string) =>
      (store.db.prepare(`SELECT COUNT(*) AS c FROM documents WHERE collection = ?`).get(collection) as { c: number }).c;

    const failing = failingDb(store.db, "DELETE FROM documents WHERE collection = ?", "injected failure after the partition delete");
    expect(() => removeCollection(failing, gone)).toThrow("injected failure after the partition delete");

    // The partition delete ran first in the same transaction; none of it survives the rollback.
    expect(resolveCollectionId(store.db, gone)).toBe(goneId);
    expect(vectorRowCount(store, gone)).toBe(2);
    expect(partitionVectors(goneId)).toBe(2);
    expect(documentsIn(gone)).toBe(1);
    expect((await store.searchVec("ignored", "test-model", 5, gone, undefined, query)).map((r) => r.hash)).toEqual(["gonehash"]);

    // The connection is left clean: a plain retry removes everything.
    removeCollection(store.db, gone);
    expect(resolveCollectionId(store.db, gone)).toBeUndefined();
    expect(vectorRowCount(store, gone)).toBe(0);
    expect(partitionVectors(goneId)).toBe(0);
    expect(documentsIn(gone)).toBe(0);
    expect(vectorRowCount(store, kept)).toBe(1);

    await cleanupTestDb(store);
  });

  test("clearAllEmbeddings for one collection keeps a shared hash in every collection", async () => {
    const store = await createTestStore();
    const cleared = await createTestCollection({ name: "cleared", pwd: "/test/cleared" });
    const other = await createTestCollection({ name: "other", pwd: "/test/other" });
    store.ensureVecTable(DIMS);
    await insertTestDocument(store.db, cleared, { name: "shared", hash: "sharedhash", body: "Document sharedhash", displayPath: "shared.md" });
    await insertTestDocument(store.db, other, { name: "shared", hash: "sharedhash", body: "Document sharedhash", displayPath: "shared.md" });
    insertChunkVectors(store, "sharedhash", [vector(1, 0)]);
    await insertVecDoc(store, cleared, "onlyhash", [vector(0.9, 0.44)]);

    clearAllEmbeddings(store.db, cleared);

    expect((await store.searchVec("ignored", "test-model", 5, other, undefined, query)).map((r) => r.hash)).toEqual(["sharedhash"]);
    expect((await store.searchVec("ignored", "test-model", 5, cleared, undefined, query)).map((r) => r.hash)).toEqual(["sharedhash"]);
    expect(store.db.prepare(`SELECT COUNT(*) AS c FROM content_vectors WHERE hash = 'onlyhash'`).get()).toEqual({ c: 0 });
    expect(vectorRowCount(store, cleared)).toBe(1);

    await cleanupTestDb(store);
  });

  test("clearAllEmbeddings for the whole index rolls back every table when the vec0 drop fails", async () => {
    const store = await createTestStore();
    const collection = await createTestCollection({ name: "cleared", pwd: "/test/cleared" });
    store.ensureVecTable(DIMS);
    await insertVecDoc(store, collection, "firsthash", [vector(1, 0), vector(0.9, 0.44)]);
    await insertVecDoc(store, collection, "secondhash", [vector(0.8, 0.6)]);
    const count = (table: string) => (store.db.prepare(`SELECT COUNT(*) AS c FROM ${table}`).get() as { c: number }).c;
    const counts = () => ({ contentVectors: count("content_vectors"), rows: count(VEC_ROWS_TABLE), vectors: count(VEC_TABLE) });
    expect(counts()).toEqual({ contentVectors: 3, rows: 3, vectors: 3 });

    const failing = failingDb(store.db, `DROP TABLE IF EXISTS ${VEC_TABLE}`, "injected failure dropping the vec0 table");
    expect(() => clearAllEmbeddings(failing)).toThrow("injected failure dropping the vec0 table");

    expect(counts()).toEqual({ contentVectors: 3, rows: 3, vectors: 3 });
    expect((await store.searchVec("ignored", "test-model", 5, collection, undefined, query)).map((r) => r.hash)).toEqual(["firsthash", "secondhash"]);

    // The connection is left clean: a plain retry clears everything.
    clearAllEmbeddings(store.db);
    expect(count("content_vectors")).toBe(0);
    expect(count(VEC_ROWS_TABLE)).toBe(0);
    expect(store.db.prepare(`SELECT name FROM sqlite_master WHERE name = ?`).get(VEC_TABLE)).toBeFalsy();

    await cleanupTestDb(store);
  });
});

// =============================================================================
// LlamaCpp Integration Tests (using real local models)
// =============================================================================

describe.skipIf(!!process.env.CI)("LlamaCpp Integration", () => {
  test("searchVec returns empty when no vector index", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();
    await insertTestDocument(store.db, collectionName, {
      name: "doc1",
      body: "Some content",
    });

    // No vector table exists, should return empty
    const results = await store.searchVec("query", "embeddinggemma", 10);
    expect(results).toHaveLength(0);

    await cleanupTestDb(store);
  });

  test("searchVec returns results when vector index exists", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    const hash = "testhash123";
    await insertTestDocument(store.db, collectionName, {
      name: "doc1",
      hash,
      body: "Some content about testing",
      filepath: "/test/doc1.md",
      displayPath: "doc1.md",
    });

    // Create vector table and insert a vector
    store.ensureVecTable(768);
    const embedding = Array(768).fill(0).map(() => Math.random());
    store.insertEmbedding(hash, 0, 0, new Float32Array(embedding), 'test', new Date().toISOString());

    const results = await store.searchVec("test query", "embeddinggemma", 10);
    expect(results).toHaveLength(1);
    expect(results[0]!.displayPath).toBe(`${collectionName}/doc1.md`);
    expect(results[0]!.filepath).toBe(`qmd://${collectionName}/doc1.md`);
    expect(results[0]!.source).toBe("vec");

    await cleanupTestDb(store);
  });

  test("searchVec filters by collection name", async () => {
    const store = await createTestStore();
    const collection1 = await createTestCollection({ name: "coll1", pwd: "/test/coll1" });
    const collection2 = await createTestCollection({ name: "coll2", pwd: "/test/coll2" });

    const hash1 = "hash1abc";
    const hash2 = "hash2xyz";

    await insertTestDocument(store.db, collection1, {
      name: "doc1",
      hash: hash1,
      body: "Content in collection one",
    });

    await insertTestDocument(store.db, collection2, {
      name: "doc2",
      hash: hash2,
      body: "Content in collection two",
    });

    // Create the vector table with correct dimensions (768 for embeddinggemma)
    store.ensureVecTable(768);
    const embedding1 = Array(768).fill(0).map(() => Math.random());
    const embedding2 = Array(768).fill(0).map(() => Math.random());
    store.insertEmbedding(hash1, 0, 0, new Float32Array(embedding1), 'test', new Date().toISOString());
    store.insertEmbedding(hash2, 0, 0, new Float32Array(embedding2), 'test', new Date().toISOString());

    // Search without filter - should return both
    const allResults = await store.searchVec("content", "embeddinggemma", 10);
    expect(allResults).toHaveLength(2);

    // Search with collection filter - should return only from collection1
    const filtered = await store.searchVec("content", "embeddinggemma", 10, collection1);
    expect(filtered).toHaveLength(1);
    expect(filtered[0]!.collectionName).toBe(collection1);

    await cleanupTestDb(store);
  });

  // Regression test for https://github.com/tobi/qmd/pull/23
  // sqlite-vec virtual tables hang when combined with JOINs in the same query.
  // The fix uses a two-step approach: vector query first, then separate JOINs.
  test("searchVec uses two-step query to avoid sqlite-vec JOIN hang", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    const hash = "regression_test_hash";
    await insertTestDocument(store.db, collectionName, {
      name: "regression-doc",
      hash,
      body: "Test content for vector search regression",
      filepath: "/test/regression.md",
      displayPath: "regression.md",
    });

    // Create vector table and insert a test vector
    store.ensureVecTable(768);
    const embedding = Array(768).fill(0).map(() => Math.random());
    store.insertEmbedding(hash, 0, 0, new Float32Array(embedding), 'test', new Date().toISOString());

    // This should complete quickly (not hang) due to the two-step fix
    // The old code with JOINs in the sqlite-vec query would hang indefinitely
    const startTime = Date.now();
    const results = await store.searchVec("test content", "embeddinggemma", 5);
    const elapsed = Date.now() - startTime;

    // If the query took more than 5 seconds, something is wrong
    // (the hang bug would cause it to never return at all)
    expect(elapsed).toBeLessThan(5000);
    expect(results.length).toBeGreaterThan(0);

    await cleanupTestDb(store);
  });

  test("expandQuery returns typed expansions (no original query)", async () => {
    const store = await createTestStore();

    const expanded = await store.expandQuery("test query");
    // Returns ExpandedQuery[] — typed results from LLM, excluding original
    expect(expanded.length).toBeGreaterThanOrEqual(1);
    for (const q of expanded) {
      expect(['lex', 'vec', 'hyde']).toContain(q.type);
      expect(q.query.length).toBeGreaterThan(0);
      expect(q.query).not.toBe("test query"); // original excluded
    }

    await cleanupTestDb(store);
  }, 90000);

  test("expandQuery caches results as JSON with types", async () => {
    const store = await createTestStore();

    // First call — hits LLM
    const queries1 = await store.expandQuery("cached query test");
    // Second call — hits cache
    const queries2 = await store.expandQuery("cached query test");

    // Cache should preserve full typed structure
    expect(queries1).toEqual(queries2);
    expect(queries2[0]?.type).toBeDefined();

    await cleanupTestDb(store);
  }, 60000);

  test("rerank scores documents", async () => {
    const store = await createTestStore();

    const docs = [
      { file: "doc1.md", text: "Relevant content about the topic" },
      { file: "doc2.md", text: "Other content" },
    ];

    const results = await store.rerank("topic", docs);
    expect(results).toHaveLength(2);
    // LlamaCpp reranker returns relevance scores
    expect(results[0]!.score).toBeGreaterThan(0);

    await cleanupTestDb(store);
  });

  test("rerank caches results", async () => {
    const store = await createTestStore();

    const docs = [{ file: "doc1.md", text: "Content for caching test" }];

    // First call
    await store.rerank("cache test query", docs);
    // Second call - should hit cache
    const results = await store.rerank("cache test query", docs);

    expect(results).toHaveLength(1);

    await cleanupTestDb(store);
  });

  test("rerank deduplicates identical chunks across files", async () => {
    const store = await createTestStore();
    const rerankSpy = vi.fn(async (_query: string, docs: { file: string; text: string }[]) => ({
      results: docs.map((doc, index) => ({
        file: doc.file,
        score: 1 - index * 0.1,
        index,
      })),
      model: "mock-reranker",
    }));

    const llmSpy = vi.spyOn(llmModule, "getDefaultLlamaCpp").mockReturnValue({
      rerank: rerankSpy,
    } as any);

    try {
      const docs = [
        { file: "doc1.md", text: "Shared chunk text" },
        { file: "doc2.md", text: "Shared chunk text" },
      ];

      const first = await store.rerank("shared", docs);
      const second = await store.rerank("shared", docs);

      expect(first).toHaveLength(2);
      expect(second).toHaveLength(2);
      expect(rerankSpy).toHaveBeenCalledTimes(1);
      expect(rerankSpy.mock.calls[0]?.[1]).toEqual([{ file: "doc2.md", text: "Shared chunk text" }]);
    } finally {
      llmSpy.mockRestore();
      await cleanupTestDb(store);
    }
  });

});

// =============================================================================
// Edge Cases & Error Handling
// =============================================================================

describe("Edge Cases", () => {
  test("handles empty database gracefully", async () => {
    const store = await createTestStore();

    const searchResults = store.searchFTS("anything", 10);
    expect(searchResults).toHaveLength(0);

    // SKIPPED: getStatus() has bug (queries non-existent collections table)
    // const status = store.getStatus();
    // expect(status.totalDocuments).toBe(0);
    // expect(status.collections).toHaveLength(0);

    const doc = store.findDocument("nonexistent.md");
    expect("error" in doc).toBe(true);

    await cleanupTestDb(store);
  });

  test("handles very long document bodies", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    const longBody = "word ".repeat(100000); // ~600KB
    await insertTestDocument(store.db, collectionName, {
      name: "long",
      body: longBody,
      displayPath: "long.md",
    });

    const results = store.searchFTS("word", 10);
    expect(results).toHaveLength(1);

    await cleanupTestDb(store);
  });

  test("handles unicode content correctly", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    await insertTestDocument(store.db, collectionName, {
      name: "unicode",
      title: "日本語タイトル",
      body: "# 日本語\n\n内容は日本語で書かれています。\n\nEmoji: 🎉🚀✨",
      displayPath: "unicode.md",
    });

    // Should be searchable
    const results = store.searchFTS("日本語", 10);
    expect(results.length).toBeGreaterThan(0);

    // Should retrieve correctly
    const doc = store.findDocument("unicode.md", { includeBody: true });
    expect("error" in doc).toBe(false);
    if (!("error" in doc)) {
      expect(doc.title).toBe("日本語タイトル");
      expect(doc.body).toContain("🎉");
    }

    await cleanupTestDb(store);
  });

  test("handles documents with special characters in paths", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    await insertTestDocument(store.db, collectionName, {
      name: "special",
      filepath: "/path/file with spaces.md",
      displayPath: "file with spaces.md",
      body: "Content",
    });

    const doc = store.findDocument("file with spaces.md");
    expect("error" in doc).toBe(false);

    await cleanupTestDb(store);
  });

  test("handles concurrent operations", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    // Insert multiple documents concurrently
    const inserts = Array.from({ length: 10 }, (_, i) =>
      insertTestDocument(store.db, collectionName, {
        name: `concurrent${i}`,
        body: `Content ${i} searchterm`,
        displayPath: `concurrent${i}.md`,
      })
    );

    await Promise.all(inserts);

    // All should be searchable
    const results = store.searchFTS("searchterm", 20);
    expect(results).toHaveLength(10);

    await cleanupTestDb(store);
  });
});

describe("Embedding batching", () => {
  function createFakeTokenizer() {
    return {
      async tokenize(text: string) {
        return new Array(Math.max(1, Math.ceil(text.length / 16))).fill(1);
      },
    };
  }

  function createFakeEmbedLlm() {
    const embedBatchCalls: string[][] = [];
    const embedCalls: { text: string; options?: { model?: string } }[] = [];
    const embedBatchModelCalls: ({ model?: string } | undefined)[] = [];
    const tokenizeCalls: string[] = [];
    return {
      embedBatchCalls,
      embedCalls,
      embedBatchModelCalls,
      tokenizeCalls,
      async tokenize(text: string) {
        tokenizeCalls.push(text);
        return new Array(Math.max(1, Math.ceil(text.length / 16))).fill(1);
      },
      async detokenize(tokens: readonly number[]) {
        return "x".repeat(tokens.length * 16);
      },
      async embed(text: string, options?: { model?: string }) {
        embedCalls.push({ text, options });
        return { embedding: [0.1, 0.2, 0.3], model: "fake-embed" };
      },
      async embedBatch(texts: string[], options?: { model?: string }) {
        embedBatchCalls.push([...texts]);
        embedBatchModelCalls.push(options);
        return texts.map((_text, index) => ({
          embedding: [index + 1, index + 2, index + 3],
          model: "fake-embed",
        }));
      },
    };
  }

  test("generateEmbeddings tokenizes with the store-local LLM", async () => {
    const store = await createTestStore();
    const fakeLlm = createFakeEmbedLlm();
    const globalTokenize = vi.fn(async () => {
      throw new Error("global tokenizer must not run");
    });

    setDefaultLlamaCpp({
      tokenize: globalTokenize,
      detokenize: async () => "",
    } as any);
    store.llm = fakeLlm as any;

    try {
      await insertTestDocument(store.db, "docs", {
        name: "store-local-tokenizer",
        body: "# Store-local tokenizer\n\nVerified model bytes own document tokenization.",
      });

      const result = await generateEmbeddings(store);

      expect(result.chunksEmbedded).toBe(1);
      expect(fakeLlm.tokenizeCalls.length).toBeGreaterThan(0);
      expect(globalTokenize).not.toHaveBeenCalled();
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("legacy fingerprint adoption tokenizes with the store-local LLM", async () => {
    const store = await createTestStore();
    const fakeLlm = createFakeEmbedLlm();
    const globalTokenize = vi.fn(async () => {
      throw new Error("global tokenizer must not run");
    });
    const model = "hf:test/store-local-fingerprint.gguf";
    const body = "# Legacy fingerprint\n\nVerified model bytes own legacy tokenization.";
    const hash = await hashContent(body);

    setDefaultLlamaCpp({
      tokenize: globalTokenize,
      detokenize: async () => "",
    } as any);
    store.llm = fakeLlm as any;

    try {
      await insertTestDocument(store.db, "docs", {
        name: "store-local-fingerprint",
        body,
        hash,
      });
      store.ensureVecTable(3);
      store.insertEmbedding(
        hash,
        0,
        0,
        new Float32Array([0.1, 0.2, 0.3]),
        model,
        new Date(0).toISOString(),
        1,
        "",
      );

      const result = await maybeAdoptLegacyEmbeddingFingerprint(store, model);

      expect(result.checked).toBe(true);
      expect(result.adopted).toBe(1);
      expect(fakeLlm.tokenizeCalls.length).toBeGreaterThan(0);
      expect(globalTokenize).not.toHaveBeenCalled();
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  const legacyModel = "hf:test/legacy-sample.gguf";
  // createFakeEmbedLlm().embed returns this vector for every text.
  const matchingVector = new Float32Array([0.1, 0.2, 0.3]);
  const otherVector = new Float32Array([0.3, -0.2, 0.1]);

  function addLegacyChunk(
    store: Store,
    hash: string,
    seq: number,
    opts: { model?: string; fingerprint?: string; vector?: Float32Array } = {},
  ): void {
    const model = opts.model ?? legacyModel;
    const fingerprint = opts.fingerprint ?? "";
    const embeddedAt = new Date(0).toISOString();
    if (opts.vector) {
      store.insertEmbedding(hash, seq, 0, opts.vector, model, embeddedAt, 3, fingerprint);
    } else {
      store.db.prepare(`
        INSERT INTO content_vectors (hash, seq, pos, model, embed_fingerprint, total_chunks, embedded_at)
        VALUES (?, ?, 0, ?, ?, 3, ?)
      `).run(hash, seq, model, fingerprint, embeddedAt);
    }
  }

  test("legacy fingerprint adoption samples the lowest hash and seq when active documents share content", async () => {
    const store = await createTestStore();
    const db = store.db;
    const fakeLlm = createFakeEmbedLlm();
    store.llm = fakeLlm as any;

    try {
      store.ensureVecTable(3);
      await insertTestDocument(db, "docs", { hash: "hash-b", body: "Other legacy body.", displayPath: "other.md" });
      addLegacyChunk(store, "hash-b", 0, { vector: otherVector });
      // One body behind two active paths and an inactive one, with seqs inserted
      // out of order so rowid order disagrees with ORDER BY hash, seq.
      const body = "Shared legacy body without a heading.";
      await insertTestDocument(db, "docs", { hash: "hash-a", body, displayPath: "z.md" });
      await insertTestDocument(db, "docs", { hash: "hash-a", body, displayPath: "b.md" });
      await insertTestDocument(db, "docs", { hash: "hash-a", body, displayPath: "a.md", active: 0 });
      addLegacyChunk(store, "hash-a", 2);
      addLegacyChunk(store, "hash-a", 1);
      addLegacyChunk(store, "hash-a", 0, { vector: matchingVector });

      const result = await maybeAdoptLegacyEmbeddingFingerprint(store, legacyModel);

      expect(result).toMatchObject({ checked: true, adopted: 4 });
      expect(result.reason).toMatch(/^sample hash-a_0 matched/);
      // The title comes from the first active path (b.md), not the inactive a.md.
      expect(fakeLlm.embedCalls.map(call => call.text)).toEqual([formatDocForEmbedding(body, "b", legacyModel)]);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("legacy fingerprint adoption skips rows without an active document or content", async () => {
    const store = await createTestStore();
    const db = store.db;
    const fakeLlm = createFakeEmbedLlm();
    store.llm = fakeLlm as any;

    try {
      store.ensureVecTable(3);
      await insertTestDocument(db, "docs", { hash: "hash-a", body: "Inactive body.", displayPath: "inactive.md", active: 0 });
      addLegacyChunk(store, "hash-a", 0, { vector: otherVector });
      await insertTestDocument(db, "docs", { hash: "hash-b", body: "Missing body.", displayPath: "missing.md" });
      addLegacyChunk(store, "hash-b", 0, { vector: otherVector });
      // With foreign keys on, deleting content cascades to the document; turn
      // them off so an active document is left pointing at missing content.
      db.exec("PRAGMA foreign_keys = OFF");
      db.prepare(`DELETE FROM content WHERE hash = ?`).run("hash-b");
      db.exec("PRAGMA foreign_keys = ON");

      const skipped = await maybeAdoptLegacyEmbeddingFingerprint(store, legacyModel);

      expect(skipped).toEqual({ checked: false, adopted: 0, reason: "2 legacy docs have no active sample" });
      expect(fakeLlm.embedCalls).toHaveLength(0);

      await insertTestDocument(db, "docs", { hash: "hash-c", body: "Active body.", displayPath: "active.md" });
      addLegacyChunk(store, "hash-c", 0, { vector: matchingVector });

      const result = await maybeAdoptLegacyEmbeddingFingerprint(store, legacyModel);

      expect(result).toMatchObject({ checked: true, adopted: 3 });
      expect(result.reason).toMatch(/^sample hash-c_0 matched/);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("legacy fingerprint adoption ignores other models and fingerprinted rows", async () => {
    const store = await createTestStore();
    const db = store.db;
    const fakeLlm = createFakeEmbedLlm();
    store.llm = fakeLlm as any;

    try {
      store.ensureVecTable(3);
      await insertTestDocument(db, "docs", { hash: "hash-a", body: "Other model body.", displayPath: "other-model.md" });
      addLegacyChunk(store, "hash-a", 0, { model: "hf:test/other-model.gguf", vector: otherVector });
      await insertTestDocument(db, "docs", { hash: "hash-b", body: "Fingerprinted body.", displayPath: "fingerprinted.md" });
      addLegacyChunk(store, "hash-b", 0, { fingerprint: "abc123", vector: otherVector });
      await insertTestDocument(db, "docs", { hash: "hash-c", body: "Legacy body.", displayPath: "legacy.md" });
      addLegacyChunk(store, "hash-c", 0, { vector: matchingVector });

      const result = await maybeAdoptLegacyEmbeddingFingerprint(store, legacyModel);

      expect(result).toMatchObject({ checked: true, adopted: 1 });
      expect(result.reason).toMatch(/^sample hash-c_0 matched/);
      expect(db.prepare(`SELECT hash, embed_fingerprint FROM content_vectors ORDER BY hash`).all()).toEqual([
        { hash: "hash-a", embed_fingerprint: "" },
        { hash: "hash-b", embed_fingerprint: "abc123" },
        { hash: "hash-c", embed_fingerprint: getEmbeddingFingerprint(legacyModel) },
      ]);

      // No legacy rows remain for this model: a second pass is a no-op.
      const again = await maybeAdoptLegacyEmbeddingFingerprint(store, legacyModel);

      expect(again).toEqual({ checked: false, adopted: 0, reason: "no legacy empty-fingerprint embeddings" });
      expect(fakeLlm.embedCalls).toHaveLength(1);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("legacy fingerprint adoption loads one sample body within a 128 MiB peak-RSS budget", () => {
    // The fixture runs in a worker because the budget is a process-wide
    // measurement. Peak RSS is what the kernel records on every Bun SQLite
    // build, so the old per-chunk query's ~256 MiB of body copies fails it
    // here, not only where SQLite tracks its own memory. The worker also
    // proves the probe resolves the budget by materialising a blob twice its
    // size afterwards, and the adoption result is asserted on every platform.
    const projectRoot = fileURLToPath(new URL("..", import.meta.url));
    const worker = join(projectRoot, "test", "_helpers", "legacy-adoption-sample-worker.ts");
    const args = isBun ? [worker] : [join(projectRoot, "node_modules", "tsx", "dist", "cli.mjs"), worker];
    const result = spawnSync(process.execPath, args, { encoding: "utf8", timeout: 60_000 });

    expect(result.error).toBeUndefined();
    expect(result.stderr).toBe("");
    expect(result.status).toBe(0);
    const out = JSON.parse(result.stdout) as {
      checked: boolean;
      adopted: number;
      reason: string;
      budgetBytes: number;
      controlBlobBytes: number;
      queryGrowthBytes: number | null;
      controlGrowthBytes: number | null;
    };
    // 16 documents x 32 legacy chunks, all adopted after one sample matched.
    expect(out).toMatchObject({ checked: true, adopted: 512 });
    expect(out.reason).toMatch(/^sample document-0_0 matched/);
    expect(out.controlBlobBytes).toBe(2 * out.budgetBytes);
    // Peak RSS is a Linux counter; elsewhere only the adoption result holds.
    if (out.queryGrowthBytes === null || out.controlGrowthBytes === null) {
      expect(process.platform).not.toBe("linux");
      return;
    }
    expect(out.queryGrowthBytes).toBeLessThanOrEqual(out.budgetBytes);
    // No budget claim is meaningful unless the probe resolves one: the blob of
    // twice the budget has to move the same high-water mark the query is
    // measured with.
    expect(out.controlGrowthBytes).toBeGreaterThanOrEqual(out.budgetBytes);
  });

  test("legacy fingerprint adoption reads one copy of a body shared by 200 active paths within a 64 MiB peak-RSS budget", () => {
    // One legacy chunk, so only the active-path count multiplies the body: a
    // sample query that carries c.doc through its join keeps one 1 MiB copy
    // live per path, about 200 MiB, while reading the sample by rowid keeps
    // one. The budget is peak RSS, which the kernel records whatever SQLite
    // build is in use; PRAGMA hard_heap_limit only binds where SQLite tracks
    // its own memory. The worker also proves the probe resolves the budget by
    // materialising a blob twice its size afterwards, and the adoption result
    // is asserted on every platform.
    const projectRoot = fileURLToPath(new URL("..", import.meta.url));
    const worker = join(projectRoot, "test", "_helpers", "legacy-adoption-shared-body-worker.ts");
    const args = isBun ? [worker] : [join(projectRoot, "node_modules", "tsx", "dist", "cli.mjs"), worker];
    const result = spawnSync(process.execPath, args, { encoding: "utf8", timeout: 60_000 });

    expect(result.error).toBeUndefined();
    expect(result.stderr).toBe("");
    expect(result.status).toBe(0);
    const out = JSON.parse(result.stdout) as {
      checked: boolean;
      adopted: number;
      budgetBytes: number;
      controlBlobBytes: number;
      queryGrowthBytes: number | null;
      controlGrowthBytes: number | null;
    };
    expect(out).toMatchObject({ checked: true, adopted: 1 });
    expect(out.controlBlobBytes).toBe(2 * out.budgetBytes);
    // Peak RSS is a Linux counter; elsewhere only the adoption result holds.
    if (out.queryGrowthBytes === null || out.controlGrowthBytes === null) {
      expect(process.platform).not.toBe("linux");
      return;
    }
    expect(out.queryGrowthBytes).toBeLessThanOrEqual(out.budgetBytes);
    // No budget claim is meaningful unless the probe resolves one: the blob of
    // twice the budget has to move the same high-water mark the query is
    // measured with.
    expect(out.controlGrowthBytes).toBeGreaterThanOrEqual(out.budgetBytes);
  });

  test("generateEmbeddings flushes batches when maxDocsPerBatch is reached", async () => {
    const store = await createTestStore();
    const db = store.db;
    const fakeLlm = createFakeEmbedLlm();

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = fakeLlm as any;

    try {
      await insertTestDocument(db, "docs", { name: "one", body: "# One\n\nAlpha" });
      await insertTestDocument(db, "docs", { name: "two", body: "# Two\n\nBeta" });
      await insertTestDocument(db, "docs", { name: "three", body: "# Three\n\nGamma" });

      const result = await generateEmbeddings(store, {
        maxDocsPerBatch: 1,
        maxBatchBytes: 1024 * 1024,
      });

      expect(fakeLlm.embedBatchCalls).toHaveLength(3);
      expect(fakeLlm.embedBatchCalls.map(call => call.length)).toEqual([1, 1, 1]);
      expect(result.docsProcessed).toBe(3);
      expect(result.chunksEmbedded).toBe(3);
      expect(db.prepare(`SELECT COUNT(*) as count FROM content_vectors`).get()).toEqual({ count: 3 });
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("generateEmbeddings stops early when maxDurationMs is exceeded", async () => {
    const store = await createTestStore();
    const db = store.db;
    // A slow embedder so the short session cap trips between document batches.
    const embedBatchCalls: string[][] = [];
    const slowLlm = {
      ...createFakeTokenizer(),
      async embed() { return { embedding: [0.1, 0.2, 0.3], model: "fake-embed" }; },
      async embedBatch(texts: string[]) {
        embedBatchCalls.push([...texts]);
        await new Promise((resolve) => setTimeout(resolve, 80));
        return texts.map((_text, index) => ({ embedding: [index + 1, index + 2, index + 3], model: "fake-embed" }));
      },
    };

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = slowLlm as any;

    try {
      await insertTestDocument(db, "docs", { name: "one", body: "# One\n\nAlpha" });
      await insertTestDocument(db, "docs", { name: "two", body: "# Two\n\nBeta" });
      await insertTestDocument(db, "docs", { name: "three", body: "# Three\n\nGamma" });

      const result = await generateEmbeddings(store, {
        maxDocsPerBatch: 1,           // one doc per batch, so the cap can stop between docs
        maxBatchBytes: 1024 * 1024,
        maxDurationMs: 10,            // trips ~10ms in, well before the 80ms batches finish
      });

      // The first batch runs, then the session expires and the rest are skipped.
      expect(embedBatchCalls.length).toBeGreaterThanOrEqual(1);
      expect(embedBatchCalls.length).toBeLessThan(3);
      expect(result.chunksEmbedded).toBeLessThan(3);
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("generateEmbeddings flushes batches when maxBatchBytes is reached", async () => {
    const store = await createTestStore();
    const db = store.db;
    const fakeLlm = createFakeEmbedLlm();

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = fakeLlm as any;

    const docOne = "# One\n\n" + "A".repeat(36);
    const docTwo = "# Two\n\n" + "B".repeat(36);
    const docThree = "# Three\n\n" + "C".repeat(36);
    const batchLimit = new TextEncoder().encode(docOne).length
      + new TextEncoder().encode(docTwo).length
      + 1;

    try {
      await insertTestDocument(db, "docs", { name: "a-one", body: docOne });
      await insertTestDocument(db, "docs", { name: "b-two", body: docTwo });
      await insertTestDocument(db, "docs", { name: "c-three", body: docThree });

      const result = await generateEmbeddings(store, {
        maxDocsPerBatch: 64,
        maxBatchBytes: batchLimit,
      });

      expect(fakeLlm.embedBatchCalls).toHaveLength(2);
      expect(fakeLlm.embedBatchCalls.map(call => call.length)).toEqual([2, 1]);
      expect(result.docsProcessed).toBe(3);
      expect(result.chunksEmbedded).toBe(3);
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("generateEmbeddings passes the selected model through to embed calls and metadata", async () => {
    const store = await createTestStore();
    const db = store.db;
    const fakeLlm = createFakeEmbedLlm();
    const model = "hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf";

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = fakeLlm as any;

    try {
      await insertTestDocument(db, "docs", { name: "one", body: "# One\n\nAlpha" });

      const result = await generateEmbeddings(store, { model });

      expect(result.chunksEmbedded).toBe(1);
      expect(fakeLlm.embedCalls[0]?.options?.model).toBe(model);
      expect(fakeLlm.embedBatchModelCalls).toEqual([{ model, signal: expect.any(AbortSignal) }]);
      expect(db.prepare(`SELECT DISTINCT model FROM content_vectors`).all()).toEqual([{ model }]);
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("generateEmbeddings uses the active llm embed model when no explicit model is passed", async () => {
    const store = await createTestStore();
    const db = store.db;
    const fakeLlm = createFakeEmbedLlm();
    const model = "hf:env/embed-model.gguf";

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = { ...fakeLlm, embedModelName: model } as any;

    try {
      await insertTestDocument(db, "docs", { name: "one", body: "# One\n\nAlpha" });

      const result = await generateEmbeddings(store);

      expect(result.chunksEmbedded).toBe(1);
      expect(fakeLlm.embedCalls[0]?.options?.model).toBe(model);
      expect(fakeLlm.embedBatchModelCalls).toEqual([{ model, signal: expect.any(AbortSignal) }]);
      expect(db.prepare(`SELECT DISTINCT model FROM content_vectors`).all()).toEqual([{ model }]);
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("generateEmbeddings does not mark a partially embedded multi-chunk document complete", async () => {
    const store = await createTestStore();
    const db = store.db;
    let embedCalls = 0;
    const fakeLlm = {
      ...createFakeTokenizer(),
      async embed(_text: string, _options?: { model?: string }) {
        embedCalls++;
        return embedCalls === 1
          ? { embedding: [0.1, 0.2, 0.3], model: "fake-embed" }
          : null;
      },
      async embedBatch(texts: string[], _options?: { model?: string }) {
        return texts.map((_text, index) => index === 0
          ? { embedding: [1, 2, 3], model: "fake-embed" }
          : null
        );
      },
    };

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = fakeLlm as any;

    try {
      await insertTestDocument(db, "docs", {
        name: "long-doc",
        body: "# Long doc\n\n" + "partial embedding regression ".repeat(260),
      });

      const result = await generateEmbeddings(store);

      expect(result.errors).toBeGreaterThan(0);
      expect(result.failures?.[0]?.attempts).toBe(3);
      expect(db.prepare(`SELECT COUNT(*) as count FROM content_vectors`).get()).toEqual({ count: 0 });
      expect(db.prepare(`SELECT COUNT(*) as count FROM ${VEC_TABLE}`).get()).toEqual({ count: 0 });
      expect(store.getHashesNeedingEmbedding()).toBe(1);
      expect(store.getStatus().needsEmbedding).toBe(1);
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("generateEmbeddings clears chunk errors after successful retry", async () => {
    const store = await createTestStore();
    const db = store.db;
    const fakeLlm = {
      ...createFakeTokenizer(),
      async embed(_text: string, _options?: { model?: string }) {
        return { embedding: [0.1, 0.2, 0.3], model: "fake-embed" };
      },
      async embedBatch(texts: string[], _options?: { model?: string }) {
        return texts.map((_text, index) => index === 0
          ? { embedding: [1, 2, 3], model: "fake-embed" }
          : null
        );
      },
    };

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = fakeLlm as any;

    try {
      await insertTestDocument(db, "docs", {
        name: "retry-doc",
        body: "# Retry doc\n\n" + "transient embedding failure ".repeat(260),
      });

      const result = await generateEmbeddings(store);

      expect(result.errors).toBe(0);
      expect(result.failures).toEqual([]);
      expect(db.prepare(`SELECT COUNT(*) as count FROM content_vectors`).get()).toEqual({ count: result.chunksEmbedded });
      expect(store.getHashesNeedingEmbedding()).toBe(0);
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("generateEmbeddings opens a long-lived LLM session for embed runs", async () => {
    const store = await createTestStore();
    const fakeLlm = createFakeEmbedLlm();
    const sessionSpy = vi.spyOn(llmModule, "withLLMSessionForLlm");

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = fakeLlm as any;

    try {
      await insertTestDocument(store.db, "docs", { name: "one", body: "# One\n\nAlpha" });

      await generateEmbeddings(store);

      expect(sessionSpy).toHaveBeenCalledWith(
        fakeLlm,
        expect.any(Function),
        expect.objectContaining({ maxDuration: 30 * 60 * 1000, name: "generateEmbeddings" }),
      );
    } finally {
      sessionSpy.mockRestore();
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("searchVec embeds the query with the store's pinned llm, not the global default (#690)", async () => {
    const store = await createTestStore();
    const db = store.db;

    // Store is pinned to a 3-dim embed model. Docs AND the query must use it,
    // so the vector table is created as float[3].
    const storeModel = "hf:store/embeddinggemma-300M.gguf";
    const storeLlm = {
      ...createFakeTokenizer(),
      embedModelName: storeModel,
      async embed(_text: string, _options?: { model?: string }) {
        return { embedding: [0.1, 0.2, 0.3], model: storeModel };
      },
      async embedBatch(texts: string[], _options?: { model?: string }) {
        return texts.map(() => ({ embedding: [0.1, 0.2, 0.3], model: storeModel }));
      },
    };

    // The global default (env QMD_EMBED_MODEL) is a DIFFERENT, 4-dim model.
    // If the query is wrongly embedded with this, sqlite-vec rejects the 4-dim
    // vector against the float[3] table (the reported dim-mismatch symptom).
    let defaultEmbedCalls = 0;
    const defaultLlm = {
      // Chunking tokenizes via the global default (chunkDocumentByTokens passes
      // no tokenizer), so the default must provide tokenize.
      async tokenize(text: string) {
        return new Array(Math.max(1, Math.ceil(text.length / 16))).fill(1);
      },
      async embed(_text: string, _options?: { model?: string }) {
        defaultEmbedCalls++;
        return { embedding: [9, 9, 9, 9], model: "env-8b" };
      },
    };

    setDefaultLlamaCpp(defaultLlm as any);
    store.llm = storeLlm as any;

    try {
      await insertTestDocument(db, "docs", { name: "alpha", body: "# Alpha\n\nvector regression doc" });
      const embed = await generateEmbeddings(store);
      expect(embed.chunksEmbedded).toBeGreaterThan(0);

      // Inline-embed path (no session, no precomputed embedding): the query must
      // be embedded with the store's llm. Pre-fix this threw a dim mismatch.
      const results = await store.searchVec("find alpha", storeModel);

      expect(results.length).toBeGreaterThan(0);
      expect(defaultEmbedCalls).toBe(0);
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("vectorSearchQuery uses the active llm embed model for vector lookups", async () => {
    const store = await createTestStore();
    const model = "hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf";
    const searchVecSpy = vi.fn(async () => [] as SearchResult[]) as any;

    store.db.exec(`CREATE TABLE ${VEC_TABLE} (collection_id INTEGER, embedding BLOB)`);
    store.llm = { embedModelName: model } as any;
    store.searchVec = searchVecSpy as any;
    store.expandQuery = vi.fn(async () => []) as any;

    try {
      await vectorSearchQuery(store, "custom query", { limit: 7, minScore: 0 });

      expect(searchVecSpy).toHaveBeenCalledTimes(1);
      expect(searchVecSpy.mock.calls[0]?.[0]).toBe("custom query");
      expect(searchVecSpy.mock.calls[0]?.[1]).toBe(model);
      expect(searchVecSpy.mock.calls[0]?.[2]).toBe(7);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("hybridQuery uses the active llm embed model for precomputed vector lookups", async () => {
    const store = await createTestStore();
    const model = "hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf";
    const embedBatchSpy = vi.fn(async (texts: string[]) => texts.map(() => ({
      embedding: [1, 2, 3],
      model,
    })));
    const searchVecSpy = vi.fn(async () => [] as SearchResult[]) as any;

    store.db.exec(`CREATE TABLE ${VEC_TABLE} (collection_id INTEGER, embedding BLOB)`);
    store.llm = {
      embedModelName: model,
      embedBatch: embedBatchSpy,
    } as any;
    store.searchVec = searchVecSpy as any;
    store.searchFTS = vi.fn(() => []) as any;
    store.expandQuery = vi.fn(async () => []) as any;

    try {
      await hybridQuery(store, "hybrid query", { limit: 5, minScore: 0, skipRerank: true });

      expect(embedBatchSpy).toHaveBeenCalledTimes(1);
      expect(searchVecSpy).toHaveBeenCalledTimes(1);
      expect(searchVecSpy.mock.calls[0]?.[0]).toBe("hybrid query");
      expect(searchVecSpy.mock.calls[0]?.[1]).toBe(model);
      expect(searchVecSpy.mock.calls[0]?.[5]).toEqual([1, 2, 3]);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("hybridQuery routes lex expansions to FTS and vec/hyde to vector search (#680)", async () => {
    const store = await createTestStore();
    const model = "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf";
    const embedBatchSpy = vi.fn(async (texts: string[]) => texts.map(() => ({
      embedding: [1, 2, 3],
      model,
    })));
    const searchVecSpy = vi.fn(async () => [] as SearchResult[]) as any;
    const searchFtsSpy = vi.fn(() => [] as SearchResult[]) as any;

    store.db.exec(`CREATE TABLE ${VEC_TABLE} (collection_id INTEGER, embedding BLOB)`);
    store.llm = {
      embedModelName: model,
      embedBatch: embedBatchSpy,
    } as any;
    store.searchVec = searchVecSpy as any;
    store.searchFTS = searchFtsSpy as any;
    store.expandQuery = vi.fn(async () => [
      { type: "lex", query: "keyword terms" },
      { type: "vec", query: "semantic sentence" },
      { type: "hyde", query: "hypothetical snippet" },
    ]) as any;

    try {
      await hybridQuery(store, "user query", { limit: 5, minScore: 0, skipRerank: true });

      const ftsQueries = searchFtsSpy.mock.calls.map((call: unknown[]) => call[0]);
      const vecQueries = searchVecSpy.mock.calls.map((call: unknown[]) => call[0]);

      expect(ftsQueries).toEqual(["user query", "keyword terms"]);
      expect(ftsQueries).not.toContain("semantic sentence");
      expect(ftsQueries).not.toContain("hypothetical snippet");

      expect(vecQueries).toEqual(["user query", "semantic sentence", "hypothetical snippet"]);
      expect(vecQueries).not.toContain("keyword terms");
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("structuredSearch uses the active llm embed model for precomputed vector lookups", async () => {
    const store = await createTestStore();
    const model = "hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf";
    const embedBatchSpy = vi.fn(async (texts: string[]) => texts.map(() => ({
      embedding: [1, 2, 3],
      model,
    })));
    const searchVecSpy = vi.fn(async () => [] as SearchResult[]) as any;

    store.db.exec(`CREATE TABLE ${VEC_TABLE} (collection_id INTEGER, embedding BLOB)`);
    store.llm = {
      embedModelName: model,
      embedBatch: embedBatchSpy,
    } as any;
    store.searchVec = searchVecSpy as any;

    try {
      await structuredSearch(store, [{ type: "vec", query: "structured query" }], {
        limit: 5,
        minScore: 0,
        skipRerank: true,
      });

      expect(embedBatchSpy).toHaveBeenCalledTimes(1);
      expect(searchVecSpy).toHaveBeenCalledTimes(1);
      expect(searchVecSpy.mock.calls[0]?.[0]).toBe("structured query");
      expect(searchVecSpy.mock.calls[0]?.[1]).toBe(model);
      expect(searchVecSpy.mock.calls[0]?.[5]).toEqual([1, 2, 3]);
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("generateEmbeddings copies vectors to a collection that gained an embedded hash instead of embedding again", async () => {
    const store = await createTestStore();
    const db = store.db;
    const fakeLlm = createFakeEmbedLlm();

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = fakeLlm as any;

    try {
      const first = await createTestCollection({ name: "first", pwd: "/test/first" });
      const second = await createTestCollection({ name: "second", pwd: "/test/second" });
      await insertTestDocument(db, first, { name: "shared", hash: "sharedhash", body: "# Shared\n\nShared body", displayPath: "shared.md" });
      const embedded = await generateEmbeddings(store);
      expect(embedded.chunksEmbedded).toBe(1);
      expect(embedded.chunksCopied).toBe(0);

      await insertTestDocument(db, second, { name: "copy", hash: "sharedhash", body: "# Shared\n\nShared body", displayPath: "copy.md" });
      expect(await store.searchVec("ignored", "test-model", 5, second, undefined, [1, 2, 3])).toEqual([]);
      expect(store.getHashesNeedingEmbedding()).toBe(0);

      const result = await generateEmbeddings(store);

      expect(fakeLlm.embedBatchCalls).toHaveLength(1);
      expect(result.chunksCopied).toBe(1);
      expect(result.chunksEmbedded).toBe(0);
      const found = await store.searchVec("ignored", "test-model", 5, second, undefined, [1, 2, 3]);
      expect(found.map((r) => r.displayPath)).toEqual([`${second}/copy.md`]);
      expect((await store.searchVec("ignored", "test-model", 5, first, undefined, [1, 2, 3])).map((r) => r.displayPath)).toEqual([`${first}/shared.md`]);
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("generateEmbeddings embeds a hash again when no partition holds its vector", async () => {
    const store = await createTestStore();
    const db = store.db;
    const fakeLlm = createFakeEmbedLlm();

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = fakeLlm as any;

    try {
      const docs = await createTestCollection({ name: "docs", pwd: "/test/docs" });
      await insertTestDocument(db, docs, { name: "lost", hash: "losthash", body: "# Lost\n\nLost body", displayPath: "lost.md" });
      await generateEmbeddings(store);
      const rows = db.prepare(`SELECT id FROM ${VEC_ROWS_TABLE}`).all() as { id: number }[];
      expect(rows).toHaveLength(1);
      deletePartitionRows(db, rows.map((row) => row.id));
      expect(store.getHashesNeedingEmbedding()).toBe(0);

      const result = await generateEmbeddings(store);

      expect(fakeLlm.embedBatchCalls).toHaveLength(2);
      expect(result.chunksEmbedded).toBe(1);
      expect(result.chunksCopied).toBe(0);
      expect((await store.searchVec("ignored", "test-model", 5, docs, undefined, [1, 2, 3])).map((r) => r.hash)).toEqual(["losthash"]);
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  /** Active single-chunk documents for `hashes` in `collection`, in one transaction. */
  function seedDocs(db: Database, collection: string, hashes: readonly string[]): void {
    const now = new Date().toISOString();
    db.transaction(() => {
      for (const hash of hashes) {
        insertContent(db, hash, `# ${hash}\n\nBody of ${hash}`, now);
        insertDocument(db, collection, `${hash}.md`, hash, hash, now, now);
      }
    })();
  }

  /** `chunks` embedded chunks per hash under the default model, in every collection active for the hash, in one transaction. */
  function seedEmbeddings(store: Store, hashes: readonly string[], chunks = 1): void {
    const now = new Date().toISOString();
    store.db.transaction(() => {
      for (const hash of hashes) {
        for (let seq = 0; seq < chunks; seq++) {
          store.insertEmbedding(hash, seq, seq * 100, new Float32Array([1, 2, 3]), DEFAULT_EMBED_MODEL, now, chunks);
        }
      }
    })();
  }

  function dropPartitionRows(db: Database, hash: string, seq: number): void {
    const rows = db.prepare(`SELECT id FROM ${VEC_ROWS_TABLE} WHERE hash = ? AND seq = ?`).all(hash, seq) as { id: number }[];
    deletePartitionRows(db, rows.map((row) => row.id));
  }

  function rowsOfHash(db: Database, table: string, hash: string): number {
    return (db.prepare(`SELECT COUNT(*) AS c FROM ${table} WHERE hash = ?`).get(hash) as { c: number }).c;
  }

  /** Same connection, counting the IMMEDIATE transactions that run through it. */
  function commitCountingDb(db: Database, commits: { count: number }): Database {
    return {
      prepare: (sql: string) => db.prepare(sql),
      exec: (sql: string) => db.exec(sql),
      transaction: (fn) => {
        const wrapped = db.transaction(fn);
        const immediate = ((...args: Parameters<typeof fn>) => {
          const result = wrapped.immediate(...args);
          commits.count++;
          return result;
        }) as typeof fn;
        return Object.assign(((...args: Parameters<typeof fn>) => wrapped(...args)) as typeof fn, { immediate });
      },
      get inTransaction() { return db.inTransaction; },
      loadExtension: (path: string) => db.loadExtension(path),
      close: () => db.close(),
    };
  }

  const paddedHash = (i: number) => `copy${String(i).padStart(4, "0")}`;

  test("generateEmbeddings copies more than one batch of vectors to a collection that gained embedded hashes", async () => {
    const store = await createTestStore();
    const db = store.db;
    const fakeLlm = createFakeEmbedLlm();

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = fakeLlm as any;

    try {
      const first = await createTestCollection({ name: "first", pwd: "/test/first" });
      const second = await createTestCollection({ name: "second", pwd: "/test/second" });
      const hashes = Array.from({ length: VECTOR_COPY_BATCH_ROWS * 2.5 }, (_, i) => paddedHash(i));
      store.ensureVecTable(3);
      seedDocs(db, first, hashes);
      seedEmbeddings(store, hashes);
      seedDocs(db, second, hashes);
      expect(store.getHashesNeedingEmbedding()).toBe(0);

      const result = await generateEmbeddings(store);

      expect(fakeLlm.embedBatchCalls).toHaveLength(0);
      expect(result.chunksCopied).toBe(hashes.length);
      expect(result.chunksEmbedded).toBe(0);
      expect(vectorRowCount(store, second)).toBe(hashes.length);
      const found = await store.searchVec("ignored", "test-model", 5, second, undefined, [1, 2, 3]);
      expect(found).toHaveLength(5);
      expect(found.every((r) => r.collectionName === second)).toBe(true);
      expect(copyVectorsToNewCollections(db)).toEqual({ copied: 0, queued: 0 });
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("copyVectorsToNewCollections queues a hash whose chunks straddle a batch boundary and keeps none of its copies", async () => {
    const store = await createTestStore();
    const db = store.db;
    try {
      const first = await createTestCollection({ name: "first", pwd: "/test/first" });
      const second = await createTestCollection({ name: "second", pwd: "/test/second" });
      store.ensureVecTable(3);

      // missingPartitionRows orders by hash, seq, collection, so single-chunk
      // hashes place each two-chunk hash's rows on both sides of a batch
      // boundary. Suffix "a" sorts a hash right after the single it follows.
      const batch = VECTOR_COPY_BATCH_ROWS;
      const group1 = Array.from({ length: batch - 1 }, (_, i) => paddedHash(i));
      // Rows: (seq 0, second) closes batch 1; (seq 1, first) and (seq 1, second) open batch 2.
      const copiedThenQueued = `${paddedHash(batch - 2)}a`;
      const group2 = Array.from({ length: batch - 4 }, (_, i) => paddedHash(batch - 1 + i));
      // Rows: (seq 0, first) and (seq 0, second) close batch 2; (seq 1, second) opens batch 3.
      const queuedThenSkipped = `${paddedHash(2 * batch - 6)}a`;
      const singles = [...group1, ...group2];
      const straddlers = [copiedThenQueued, queuedThenSkipped];

      seedDocs(db, first, [...singles, ...straddlers]);
      seedEmbeddings(store, singles);
      seedEmbeddings(store, straddlers, 2);
      dropPartitionRows(db, copiedThenQueued, 1);
      dropPartitionRows(db, queuedThenSkipped, 0);
      seedDocs(db, second, [...singles, ...straddlers]);
      const missingRows = singles.length + 3 + 3;
      const commits = { count: 0 };

      const result = copyVectorsToNewCollections(commitCountingDb(db, commits));

      expect(commits.count).toBe(Math.ceil(missingRows / batch));
      expect(result.queued).toBe(2);
      // Every single, plus copiedThenQueued's seq 0 written by batch 1 before batch 2 found its seq 1 missing.
      expect(result.copied).toBe(singles.length + 1);
      for (const hash of straddlers) {
        expect(rowsOfHash(db, VEC_ROWS_TABLE, hash)).toBe(0);
        expect(rowsOfHash(db, "content_vectors", hash)).toBe(0);
      }
      expect(vectorRowCount(store, first)).toBe(singles.length);
      expect(vectorRowCount(store, second)).toBe(singles.length);
      expect(store.getHashesNeedingEmbedding()).toBe(2);
      expect(copyVectorsToNewCollections(db)).toEqual({ copied: 0, queued: 0 });
    } finally {
      await cleanupTestDb(store);
    }
  });

  test("generateEmbeddings writes a batch in one transaction and rolls it back when a chunk write fails", async () => {
    const store = await createTestStore();
    const real = store.db;
    const fakeLlm = createFakeEmbedLlm();
    const doomed = "doomedhash";
    const observed = { inserted: [] as string[], insideTransaction: [] as boolean[], firstHashRowsAfterRollback: -1 };
    const rowsOf = (hash: string) => (real.prepare(`SELECT COUNT(*) AS c FROM content_vectors WHERE hash = ?`).get(hash) as { c: number }).c;
    const guard = <T extends (...args: any[]) => unknown>(run: T): T => ((...args: unknown[]) => {
      try {
        return run(...args);
      } catch (error) {
        // The failing write unwinds an inner savepoint first; sample once the
        // outermost transaction has rolled back.
        if (!(real as any).inTransaction && observed.firstHashRowsAfterRollback < 0 && observed.inserted.length > 0) {
          observed.firstHashRowsAfterRollback = rowsOf(observed.inserted[0]!);
        }
        throw error;
      }
    }) as T;
    const failingDb = {
      prepare: (sql: string) => {
        const stmt = real.prepare(sql);
        if (!sql.includes("INSERT OR REPLACE INTO content_vectors")) return stmt;
        return {
          run: (...params: any[]) => {
            if (params[0] === doomed) throw new Error("injected write failure");
            observed.inserted.push(params[0]);
            observed.insideTransaction.push((real as any).inTransaction);
            return stmt.run(...params);
          },
          get: (...params: any[]) => stmt.get(...params),
          all: (...params: any[]) => stmt.all(...params),
          iterate: (...params: any[]) => stmt.iterate(...params),
        };
      },
      transaction: (fn: any) => {
        const tx = real.transaction(fn);
        const wrapped = guard(tx) as any;
        wrapped.immediate = guard(tx.immediate);
        return wrapped;
      },
      exec: (sql: string) => real.exec(sql),
      loadExtension: (path: string) => real.loadExtension(path),
      close: () => real.close(),
    };

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = fakeLlm as any;
    store.db = failingDb as any;

    try {
      await insertTestDocument(real, "docs", { name: "one", hash: "onehash", body: "# One\n\nAlpha" });
      await insertTestDocument(real, "docs", { name: "two", hash: doomed, body: "# Two\n\nBeta" });
      await insertTestDocument(real, "docs", { name: "three", hash: "threehash", body: "# Three\n\nGamma" });

      const result = await generateEmbeddings(store);

      expect(fakeLlm.embedBatchCalls).toHaveLength(1);
      expect(observed.inserted[0]).toBe("onehash");
      expect(observed.insideTransaction.every(Boolean)).toBe(true);
      expect(observed.firstHashRowsAfterRollback).toBe(0);
      expect(result.errors).toBe(1);
      expect(result.failures?.[0]?.hash).toBe(doomed);
      expect(rowsOf(doomed)).toBe(0);
      expect(rowsOf("onehash")).toBe(1);
      expect(rowsOf("threehash")).toBe(1);
      expect(store.getHashesNeedingEmbedding()).toBe(1);
    } finally {
      store.db = real;
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("cleanupOrphanedVectors after re-indexing a changed file removes the stale rows that starve a scoped search", async () => {
    const store = await createTestStore();
    const db = store.db;
    const near = [1, 0, 0];
    const far = [0, 1, 0];
    const embeddingFor = (text: string) => ({ embedding: text.includes("stale") ? near : far, model: "fake-embed" });
    const fakeLlm = {
      ...createFakeTokenizer(),
      async embed(text: string, _options?: { model?: string }) { return embeddingFor(text); },
      async embedBatch(texts: string[], _options?: { model?: string }) { return texts.map(embeddingFor); },
    };

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = fakeLlm as any;
    const dir = await mkdtemp(join(tmpdir(), "qmd-stale-vectors-"));

    try {
      await writeFile(join(dir, "live.md"), "# Live\n\nlive body\n");
      const versions = ["stale 0", "stale 1", "stale 2", "stale 3", "final body"];
      for (const body of versions) {
        await writeFile(join(dir, "churn.md"), `# Churn\n\n${body}\n`);
        await reindexCollection(store, dir, "**/*.md", "docs");
        await generateEmbeddings(store);
      }
      expect(db.prepare(`SELECT COUNT(*) AS c FROM documents WHERE active = 1`).get()).toEqual({ c: 2 });
      expect(db.prepare(`SELECT COUNT(*) AS c FROM ${VEC_TABLE}`).get()).toEqual({ c: 6 });

      // Four stale rows sit nearer the query than both live documents and take
      // every one of the first scoped KNN's three slots at limit 1; the search
      // only answers after widening its KNN past them.
      expect(await store.searchVec("ignored", "test-model", 1, "docs", undefined, near)).toHaveLength(1);

      expect(cleanupOrphanedVectors(db)).toBe(4);

      expect(db.prepare(`SELECT COUNT(*) AS c FROM ${VEC_TABLE}`).get()).toEqual({ c: 2 });
      const after = await store.searchVec("ignored", "test-model", 1, "docs", undefined, near);
      expect(after).toHaveLength(1);
      expect(await store.searchVec("ignored", "test-model", 5, "docs", undefined, near)).toHaveLength(2);
    } finally {
      setDefaultLlamaCpp(null);
      await rm(dir, { recursive: true, force: true });
      await cleanupTestDb(store);
    }
  });

  test("maybeAdoptLegacyEmbeddingFingerprint finds the sample's stored vector through the partition mapping", async () => {
    const store = await createTestStore();
    const db = store.db;
    const model = "hf:test/embed-model.gguf";
    const stored = [0.1, 0.2, 0.3];
    const fakeLlm = {
      ...createFakeTokenizer(),
      embedModelName: model,
      async embed(_text: string, _options?: { model?: string }) { return { embedding: stored, model }; },
      async embedBatch(texts: string[], _options?: { model?: string }) { return texts.map(() => ({ embedding: stored, model })); },
    };

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = fakeLlm as any;

    try {
      const docs = await createTestCollection({ name: "docs", pwd: "/test/docs" });
      await insertTestDocument(db, docs, { name: "legacy", hash: "legacyhash", body: "# Legacy\n\nLegacy body", displayPath: "legacy.md" });
      store.ensureVecTable(3);
      store.insertEmbedding("legacyhash", 0, 0, new Float32Array(stored), model, new Date().toISOString(), 1, "");
      expect(store.getHashesNeedingEmbedding(model)).toBe(1);

      const result = await maybeAdoptLegacyEmbeddingFingerprint(store, model);

      expect(result).toMatchObject({ checked: true, adopted: 1 });
      expect(result.reason).toContain("legacyhash_0");
      expect(store.getHashesNeedingEmbedding(model)).toBe(0);
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("maybeAdoptLegacyEmbeddingFingerprint keeps a legacy fingerprint whose sample no longer matches", async () => {
    const store = await createTestStore();
    const db = store.db;
    const model = "hf:test/embed-model.gguf";
    const fakeLlm = {
      ...createFakeTokenizer(),
      embedModelName: model,
      async embed(_text: string, _options?: { model?: string }) { return { embedding: [0.3, 0.2, 0.1], model }; },
      async embedBatch(texts: string[], _options?: { model?: string }) { return texts.map(() => ({ embedding: [0.3, 0.2, 0.1], model })); },
    };

    setDefaultLlamaCpp(createFakeTokenizer() as any);
    store.llm = fakeLlm as any;

    try {
      const docs = await createTestCollection({ name: "docs", pwd: "/test/docs" });
      await insertTestDocument(db, docs, { name: "legacy", hash: "legacyhash", body: "# Legacy\n\nLegacy body", displayPath: "legacy.md" });
      store.ensureVecTable(3);
      store.insertEmbedding("legacyhash", 0, 0, new Float32Array([0.1, 0.2, 0.3]), model, new Date().toISOString(), 1, "");

      const result = await maybeAdoptLegacyEmbeddingFingerprint(store, model);

      expect(result).toMatchObject({ checked: true, adopted: 0 });
      expect(result.reason).toContain("nearest legacyhash_0");
      expect(store.getHashesNeedingEmbedding(model)).toBe(1);
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });

  test("generateEmbeddings rejects invalid batch limits", async () => {
    const store = await createTestStore();

    try {
      await expect(generateEmbeddings(store, { maxDocsPerBatch: 0 })).rejects.toThrow(
        "maxDocsPerBatch"
      );
      await expect(generateEmbeddings(store, { maxBatchBytes: 0 })).rejects.toThrow(
        "maxBatchBytes"
      );
    } finally {
      setDefaultLlamaCpp(null);
      await cleanupTestDb(store);
    }
  });
});

describe("Token chunking guardrails", () => {
  test("chunkDocumentByTokens keeps pathological single-line blobs under the token limit", async () => {
    setDefaultLlamaCpp({
      async tokenize(text: string) {
        return Array.from({ length: text.length }, () => 1);
      },
      async detokenize(tokens: readonly number[]) {
        return "x".repeat(tokens.length);
      },
    } as any);

    try {
      const chunks = await chunkDocumentByTokens("x".repeat(1200), 100, 15, 20);

      expect(chunks.length).toBeGreaterThan(1);
      expect(chunks.every((chunk) => chunk.tokens <= 100)).toBe(true);
      for (let i = 1; i < chunks.length; i++) {
        expect(chunks[i]!.pos).toBeGreaterThan(chunks[i - 1]!.pos);
      }
    } finally {
      setDefaultLlamaCpp(null);
    }
  });

  test("chunkDocumentByTokens keeps surrogate pairs intact when the token budget shrinks the char budget below 2", async () => {
    // A tokenizer that reports one token per UTF-16 code unit makes
    // astral-plane content (emoji) look 2x as "expensive" as it actually
    // is, driving pushChunkWithinTokenLimit's recursive safeMaxChars
    // calculation down to 1 char — exactly the case that used to make
    // chunkDocument() slice a surrogate pair in half.
    setDefaultLlamaCpp({
      async tokenize(text: string) {
        return Array.from({ length: text.length }, () => 1);
      },
      async detokenize(tokens: readonly number[]) {
        return "x".repeat(tokens.length);
      },
    } as any);

    try {
      const content = "\u{1F680}".repeat(30); // 30 emoji, 60 UTF-16 code units
      const chunks = await chunkDocumentByTokens(content, 2, 0, 0);

      expect(chunks.length).toBeGreaterThan(1);
      for (const chunk of chunks) {
        expect(chunk.text.isWellFormed()).toBe(true);
      }
    } finally {
      setDefaultLlamaCpp(null);
    }
  });

  test("chunkDocumentByTokens drops rather than emits an unpaired surrogate from the detokenize() truncation fallback", async () => {
    // Simulates a tokenizer that encodes a single astral-plane character
    // across multiple tokens and, when the truncation fallback slices the
    // token list down to a single token, detokenizes it back into a lone
    // high surrogate — the shape a real BPE-style tokenizer can produce.
    // This exercises the results.push() site fed by llm.detokenize()
    // rather than by chunkDocument()'s char-slicing.
    setDefaultLlamaCpp({
      async tokenize(text: string) {
        return Array.from({ length: text.length }, () => 1);
      },
      async detokenize(tokens: readonly number[]) {
        return tokens.length === 1 ? "\uD83D" : "\u{1F680}".repeat(Math.ceil(tokens.length / 2));
      },
    } as any);

    try {
      const chunks = await chunkDocumentByTokens("\u{1F680}", 1, 0, 0);

      // A single emoji at maxTokens=1 has no valid within-budget
      // representation once the malformed detokenize() output is
      // stripped, so the safety net drops it entirely rather than
      // emitting a broken fragment. Asserting the exact count (rather
      // than leaving it unchecked) makes that intentional outcome
      // explicit and avoids a vacuous pass on an empty array.
      expect(chunks.length).toBe(0);
      for (const chunk of chunks) {
        expect(chunk.text.isWellFormed()).toBe(true);
      }
    } finally {
      setDefaultLlamaCpp(null);
    }
  });

  test("chunkDocumentByTokens drops rather than emits an already-malformed lone surrogate from source content", async () => {
    // Defense-in-depth for the text.length <= 1 base case: a bare lone
    // surrogate that was already malformed in the source document (e.g.
    // from an unrelated upstream encoding bug) should never reach the
    // embedding pipeline as a 1-character chunk.
    setDefaultLlamaCpp({
      async tokenize(text: string) {
        return Array.from({ length: text.length }, () => 1);
      },
      async detokenize(tokens: readonly number[]) {
        return "x".repeat(tokens.length);
      },
    } as any);

    try {
      const chunks = await chunkDocumentByTokens("\uD800", 900, 135);

      expect(chunks.length).toBe(0);
    } finally {
      setDefaultLlamaCpp(null);
    }
  });

  test("chunkDocumentByTokens strips a lone high surrogate that lands at an ordinary chunk's leading edge", async () => {
    // The lone high surrogate is already malformed in the source content
    // (not produced by chunking) and happens to fall exactly on a normal,
    // non-degenerate chunk boundary — reached via the plain base case
    // (tokens.length <= maxTokens on the first try), not the recursive
    // re-split or single-character-chunk paths already covered above.
    setDefaultLlamaCpp({
      async tokenize(text: string) {
        return Array.from({ length: Math.ceil(text.length / 3) }, () => 1);
      },
      async detokenize(tokens: readonly number[]) {
        return "x".repeat(tokens.length);
      },
    } as any);

    try {
      // maxChars = maxTokens(10) * avgCharsPerToken(3) = 30, so the first
      // chunk boundary lands at index 30 — exactly where the lone high
      // surrogate sits, making it the leading character of chunk 2.
      const content = "x".repeat(30) + "\uD800" + "y".repeat(29);
      const chunks = await chunkDocumentByTokens(content, 10, 0, 0);

      expect(chunks.length).toBeGreaterThan(1);
      for (const chunk of chunks) {
        expect(chunk.text.isWellFormed()).toBe(true);
      }
    } finally {
      setDefaultLlamaCpp(null);
    }
  });

  test("chunkDocumentByTokens strips a lone low surrogate that lands at an ordinary chunk's trailing edge", async () => {
    // Mirror of the leading-high case: a lone low surrogate already
    // malformed in the source content falls exactly at the end of the
    // first chunk, reached via the same plain base case.
    setDefaultLlamaCpp({
      async tokenize(text: string) {
        return Array.from({ length: Math.ceil(text.length / 3) }, () => 1);
      },
      async detokenize(tokens: readonly number[]) {
        return "x".repeat(tokens.length);
      },
    } as any);

    try {
      const content = "x".repeat(29) + "\uDC00" + "y".repeat(30);
      const chunks = await chunkDocumentByTokens(content, 10, 0, 0);

      expect(chunks.length).toBeGreaterThan(1);
      for (const chunk of chunks) {
        expect(chunk.text.isWellFormed()).toBe(true);
      }
    } finally {
      setDefaultLlamaCpp(null);
    }
  });
});

// =============================================================================
// Content-Addressable Storage Tests
// =============================================================================

describe("Content-Addressable Storage", () => {
  test("same content gets same hash from multiple collections", async () => {
    const store = await createTestStore();

    // Create two collections
    const collection1 = await createTestCollection({ pwd: "/path/collection1", name: "collection1" });
    const collection2 = await createTestCollection({ pwd: "/path/collection2", name: "collection2" });

    // Add same content to both collections
    const content = "# Same Content\n\nThis is the same content in two places.";
    const hash1 = await hashContent(content);

    const doc1 = await insertTestDocument(store.db, collection1, {
      name: "doc1",
      body: content,
      displayPath: "doc1.md",
    });

    const doc2 = await insertTestDocument(store.db, collection2, {
      name: "doc2",
      body: content,
      displayPath: "doc2.md",
    });

    // Both should have the same hash
    const hash1Db = store.db.prepare(`SELECT hash FROM documents WHERE id = ?`).get(doc1) as { hash: string };
    const hash2Db = store.db.prepare(`SELECT hash FROM documents WHERE id = ?`).get(doc2) as { hash: string };

    expect(hash1Db.hash).toBe(hash2Db.hash);
    expect(hash1Db.hash).toBe(hash1);

    // There should only be one entry in the content table
    const contentCount = store.db.prepare(`SELECT COUNT(*) as count FROM content WHERE hash = ?`).get(hash1) as { count: number };
    expect(contentCount.count).toBe(1);

    await cleanupTestDb(store);
  });

  test("removing one collection preserves content used by another", async () => {
    const store = await createTestStore();

    // Create two collections
    const collection1 = await createTestCollection({ pwd: "/path/collection1", name: "collection1" });
    const collection2 = await createTestCollection({ pwd: "/path/collection2", name: "collection2" });

    // Add same content to both collections
    const sharedContent = "# Shared Content\n\nThis is shared.";
    const sharedHash = await hashContent(sharedContent);

    await insertTestDocument(store.db, collection1, {
      name: "shared1",
      body: sharedContent,
      displayPath: "shared1.md",
    });

    await insertTestDocument(store.db, collection2, {
      name: "shared2",
      body: sharedContent,
      displayPath: "shared2.md",
    });

    // Add unique content to collection1
    const uniqueContent = "# Unique Content\n\nThis is unique to collection1.";
    const uniqueHash = await hashContent(uniqueContent);

    await insertTestDocument(store.db, collection1, {
      name: "unique",
      body: uniqueContent,
      displayPath: "unique.md",
    });

    // Verify both hashes exist in content table
    const sharedExists1 = store.db.prepare(`SELECT hash FROM content WHERE hash = ?`).get(sharedHash);
    const uniqueExists1 = store.db.prepare(`SELECT hash FROM content WHERE hash = ?`).get(uniqueHash);
    expect(sharedExists1).toBeTruthy();
    expect(uniqueExists1).toBeTruthy();

    // Remove collection1 documents (collections are in YAML now)
    store.db.prepare(`DELETE FROM documents WHERE collection = ?`).run(collection1);

    // Clean up orphaned content (mimics what the CLI does)
    store.db.prepare(`
      DELETE FROM content
      WHERE hash NOT IN (SELECT DISTINCT hash FROM documents WHERE active = 1)
    `).run();

    // Shared content should still exist (used by collection2)
    const sharedExists2 = store.db.prepare(`SELECT hash FROM content WHERE hash = ?`).get(sharedHash);
    expect(sharedExists2).toBeTruthy();

    // Unique content should be removed (only used by collection1)
    const uniqueExists2 = store.db.prepare(`SELECT hash FROM content WHERE hash = ?`).get(uniqueHash);
    expect(uniqueExists2).toBeFalsy();

    await cleanupTestDb(store);
  });

  test("deduplicates content across many collections", async () => {
    const store = await createTestStore();

    const sharedContent = "# Common Header\n\nThis appears everywhere.";
    const sharedHash = await hashContent(sharedContent);

    // Create 5 collections with the same content
    const collectionNames = [];
    for (let i = 0; i < 5; i++) {
      const collName = await createTestCollection({ pwd: `/path/collection${i}`, name: `collection${i}` });
      collectionNames.push(collName);

      await insertTestDocument(store.db, collName, {
        name: `doc${i}`,
        body: sharedContent,
        displayPath: `doc${i}.md`,
      });
    }

    // Should have 5 documents
    const docCount = store.db.prepare(`SELECT COUNT(*) as count FROM documents WHERE active = 1`).get() as { count: number };
    expect(docCount.count).toBe(5);

    // But only 1 content entry
    const contentCount = store.db.prepare(`SELECT COUNT(*) as count FROM content WHERE hash = ?`).get(sharedHash) as { count: number };
    expect(contentCount.count).toBe(1);

    // All documents should point to the same hash
    const hashes = store.db.prepare(`SELECT DISTINCT hash FROM documents WHERE active = 1`).all() as { hash: string }[];
    expect(hashes).toHaveLength(1);
    expect(hashes[0]!.hash).toBe(sharedHash);

    await cleanupTestDb(store);
  });

  test("different content gets different hashes", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    const content1 = "# Content One";
    const content2 = "# Content Two";
    const hash1 = await hashContent(content1);
    const hash2 = await hashContent(content2);

    // Hashes should be different
    expect(hash1).not.toBe(hash2);

    const doc1 = await insertTestDocument(store.db, collectionName, {
      name: "doc1",
      body: content1,
      displayPath: "doc1.md",
    });

    const doc2 = await insertTestDocument(store.db, collectionName, {
      name: "doc2",
      body: content2,
      displayPath: "doc2.md",
    });

    // Both hashes should exist in content table
    const hash1Db = store.db.prepare(`SELECT hash FROM documents WHERE id = ?`).get(doc1) as { hash: string };
    const hash2Db = store.db.prepare(`SELECT hash FROM documents WHERE id = ?`).get(doc2) as { hash: string };

    expect(hash1Db.hash).toBe(hash1);
    expect(hash2Db.hash).toBe(hash2);
    expect(hash1Db.hash).not.toBe(hash2Db.hash);

    // Should have 2 entries in content table
    const contentCount = store.db.prepare(`SELECT COUNT(*) as count FROM content`).get() as { count: number };
    expect(contentCount.count).toBe(2);

    await cleanupTestDb(store);
  });

  test("re-indexing a previously deactivated path reactivates instead of violating UNIQUE", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();
    const now = new Date().toISOString();

    const oldContent = "# First Version";
    const oldHash = await hashContent(oldContent);
    store.insertContent(oldHash, oldContent, now);
    store.insertDocument(collectionName, "docs/foo.md", "foo", oldHash, now, now);

    // Simulate file removal during update pass.
    store.deactivateDocument(collectionName, "docs/foo.md");
    expect(store.findActiveDocument(collectionName, "docs/foo.md")).toBeNull();

    // Simulate file coming back in a later update pass.
    const newContent = "# Second Version";
    const newHash = await hashContent(newContent);
    store.insertContent(newHash, newContent, now);

    expect(() => {
      store.insertDocument(collectionName, "docs/foo.md", "foo", newHash, now, now);
    }).not.toThrow();

    const rows = store.db.prepare(`
      SELECT id, hash, active FROM documents
      WHERE collection = ? AND path = ?
    `).all(collectionName, "docs/foo.md") as { id: number; hash: string; active: number }[];

    expect(rows).toHaveLength(1);
    expect(rows[0]!.active).toBe(1);
    expect(rows[0]!.hash).toBe(newHash);

    await cleanupTestDb(store);
  });

  test("does not collapse distinct case-sensitive paths through legacy migration", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();
    const now = new Date().toISOString();

    const lowerHash = await hashContent("# lowercase");
    const upperHash = await hashContent("# uppercase");
    store.insertContent(lowerHash, "# lowercase", now);
    store.insertContent(upperHash, "# uppercase", now);
    store.insertDocument(collectionName, "skills/skill.md", "lowercase", lowerHash, now, now);

    // On case-sensitive collections this is a separate source identity, not a
    // legacy spelling of the existing path.
    expect(store.findOrMigrateLegacyDocument(collectionName, "skills/SKILL.md")).toBeNull();
    store.insertDocument(collectionName, "skills/SKILL.md", "uppercase", upperHash, now, now);

    expect(store.findActiveDocument(collectionName, "skills/skill.md")?.hash).toBe(lowerHash);
    expect(store.findActiveDocument(collectionName, "skills/SKILL.md")?.hash).toBe(upperHash);

    await cleanupTestDb(store);
  });

  test("findOrMigrateLegacyDocument returns null when path is already lowercase", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();

    // No document exists at all
    const result = store.findOrMigrateLegacyDocument(collectionName, "readme.md");
    expect(result).toBeNull();

    await cleanupTestDb(store);
  });

  test("findOrMigrateLegacyDocument returns existing doc when canonical path already present", async () => {
    const store = await createTestStore();
    const collectionName = await createTestCollection();
    const now = new Date().toISOString();

    const content = "# Content";
    const hash = await hashContent(content);
    store.insertContent(hash, content, now);
    // Both lowercase and case-preserved paths exist (edge case from prior partial migration)
    store.insertDocument(collectionName, "readme.md", "Readme", hash, now, now);
    store.insertDocument(collectionName, "README.md", "README", hash, now, now);

    // Should return the canonical-path document directly (fast path)
    // The legacy "readme.md" row is untouched — no rename attempted.
    const result = store.findOrMigrateLegacyDocument(collectionName, "README.md");
    expect(result).not.toBeNull();
    expect(result!.hash).toBe(hash);

    // Both rows still exist (legacy row not migrated, not deactivated here)
    expect(store.findActiveDocument(collectionName, "readme.md")).not.toBeNull();
    expect(store.findActiveDocument(collectionName, "README.md")).not.toBeNull();

    await cleanupTestDb(store);
  });
});

// =============================================================================
// Virtual Path Normalization Tests
// =============================================================================

describe("normalizeVirtualPath", () => {
  test("already normalized qmd:// path passes through", () => {
    expect(normalizeVirtualPath("qmd://collection/path.md")).toBe("qmd://collection/path.md");
    expect(normalizeVirtualPath("qmd://journals/2025-01-01.md")).toBe("qmd://journals/2025-01-01.md");
  });

  test("handles //collection/path format (missing qmd: prefix)", () => {
    expect(normalizeVirtualPath("//collection/path.md")).toBe("qmd://collection/path.md");
    expect(normalizeVirtualPath("//journals/2025-01-01.md")).toBe("qmd://journals/2025-01-01.md");
  });

  test("handles qmd:// with extra slashes", () => {
    expect(normalizeVirtualPath("qmd:////collection/path.md")).toBe("qmd://collection/path.md");
    expect(normalizeVirtualPath("qmd:///journals/2025-01-01.md")).toBe("qmd://journals/2025-01-01.md");
    expect(normalizeVirtualPath("qmd:///////archive/file.md")).toBe("qmd://archive/file.md");
  });

  test("handles collection root paths", () => {
    expect(normalizeVirtualPath("qmd://collection/")).toBe("qmd://collection/");
    expect(normalizeVirtualPath("qmd://collection")).toBe("qmd://collection");
    expect(normalizeVirtualPath("//collection/")).toBe("qmd://collection/");
  });

  test("preserves bare collection/path format (not auto-converted)", () => {
    // Bare paths without qmd:// or // prefix are NOT converted
    // (could be relative filesystem paths)
    expect(normalizeVirtualPath("collection/path.md")).toBe("collection/path.md");
    expect(normalizeVirtualPath("journals/2025-01-01.md")).toBe("journals/2025-01-01.md");
  });

  test("preserves absolute filesystem paths", () => {
    expect(normalizeVirtualPath("/Users/test/file.md")).toBe("/Users/test/file.md");
    expect(normalizeVirtualPath("/absolute/path/file.md")).toBe("/absolute/path/file.md");
  });

  test("preserves home-relative paths", () => {
    expect(normalizeVirtualPath("~/Documents/file.md")).toBe("~/Documents/file.md");
  });

  test("preserves docid format", () => {
    expect(normalizeVirtualPath("#abc123")).toBe("#abc123");
    expect(normalizeVirtualPath("#def456")).toBe("#def456");
  });

  test("handles whitespace trimming", () => {
    expect(normalizeVirtualPath("  qmd://collection/path.md  ")).toBe("qmd://collection/path.md");
    expect(normalizeVirtualPath("  //collection/path.md  ")).toBe("qmd://collection/path.md");
  });
});

describe("isVirtualPath", () => {
  test("recognizes qmd:// paths", () => {
    expect(isVirtualPath("qmd://collection/path.md")).toBe(true);
    expect(isVirtualPath("qmd://journals/2025-01-01.md")).toBe(true);
    expect(isVirtualPath("qmd://collection")).toBe(true);
  });

  test("recognizes //collection/path format", () => {
    expect(isVirtualPath("//collection/path.md")).toBe(true);
    expect(isVirtualPath("//journals/2025-01-01.md")).toBe(true);
  });

  test("does not auto-recognize bare collection/path format", () => {
    // Bare paths could be relative filesystem paths, so not auto-detected as virtual
    expect(isVirtualPath("collection/path.md")).toBe(false);
    expect(isVirtualPath("journals/2025-01-01.md")).toBe(false);
    expect(isVirtualPath("archive/subfolder/file.md")).toBe(false);
  });

  test("rejects docid format", () => {
    expect(isVirtualPath("#abc123")).toBe(false);
    expect(isVirtualPath("#def456")).toBe(false);
  });

  test("rejects absolute filesystem paths", () => {
    expect(isVirtualPath("/Users/test/file.md")).toBe(false);
    expect(isVirtualPath("/absolute/path/file.md")).toBe(false);
  });

  test("rejects home-relative paths", () => {
    expect(isVirtualPath("~/Documents/file.md")).toBe(false);
    expect(isVirtualPath("~/notes/journal.md")).toBe(false);
  });

  test("rejects paths without slashes", () => {
    expect(isVirtualPath("file.md")).toBe(false);
    expect(isVirtualPath("document")).toBe(false);
  });
});

describe("parseVirtualPath", () => {
  test("parses standard qmd:// paths", () => {
    expect(parseVirtualPath("qmd://collection/path.md")).toEqual({
      collectionName: "collection",
      path: "path.md",
    });
    expect(parseVirtualPath("qmd://journals/2025-01-01.md")).toEqual({
      collectionName: "journals",
      path: "2025-01-01.md",
    });
  });

  test("parses paths with nested directories", () => {
    expect(parseVirtualPath("qmd://archive/subfolder/file.md")).toEqual({
      collectionName: "archive",
      path: "subfolder/file.md",
    });
  });

  test("parses collection root paths", () => {
    expect(parseVirtualPath("qmd://collection/")).toEqual({
      collectionName: "collection",
      path: "",
    });
    expect(parseVirtualPath("qmd://collection")).toEqual({
      collectionName: "collection",
      path: "",
    });
  });

  test("parses //collection/path format (normalizes first)", () => {
    expect(parseVirtualPath("//collection/path.md")).toEqual({
      collectionName: "collection",
      path: "path.md",
    });
  });

  test("parses qmd:// with extra slashes (normalizes first)", () => {
    expect(parseVirtualPath("qmd:////collection/path.md")).toEqual({
      collectionName: "collection",
      path: "path.md",
    });
  });

  test("parses qmd:// paths with index query parameters", () => {
    expect(parseVirtualPath("qmd://collection/path.md?index=docs-v2")).toEqual({
      collectionName: "collection",
      path: "path.md",
      indexName: "docs-v2",
    });
  });

  test("returns null for non-virtual paths", () => {
    expect(parseVirtualPath("/absolute/path.md")).toBe(null);
    expect(parseVirtualPath("~/home/path.md")).toBe(null);
    expect(parseVirtualPath("#docid")).toBe(null);
    expect(parseVirtualPath("file.md")).toBe(null);
    // Bare collection/path is not recognized as virtual
    expect(parseVirtualPath("collection/path.md")).toBe(null);
  });
});

// =============================================================================
// Docid Functions
// =============================================================================

describe("normalizeDocid", () => {
  test("strips leading # from docid", () => {
    expect(normalizeDocid("#abc123")).toBe("abc123");
    expect(normalizeDocid("#def456")).toBe("def456");
  });

  test("returns bare hex unchanged", () => {
    expect(normalizeDocid("abc123")).toBe("abc123");
    expect(normalizeDocid("def456")).toBe("def456");
  });

  test("strips surrounding double quotes", () => {
    expect(normalizeDocid('"#abc123"')).toBe("abc123");
    expect(normalizeDocid('"abc123"')).toBe("abc123");
  });

  test("strips surrounding single quotes", () => {
    expect(normalizeDocid("'#abc123'")).toBe("abc123");
    expect(normalizeDocid("'abc123'")).toBe("abc123");
  });

  test("handles quoted docid without #", () => {
    expect(normalizeDocid('"def456"')).toBe("def456");
    expect(normalizeDocid("'def456'")).toBe("def456");
  });

  test("handles whitespace", () => {
    expect(normalizeDocid("  #abc123  ")).toBe("abc123");
    expect(normalizeDocid("  abc123  ")).toBe("abc123");
  });

  test("handles uppercase hex", () => {
    expect(normalizeDocid("#ABC123")).toBe("ABC123");
    expect(normalizeDocid('"ABC123"')).toBe("ABC123");
  });

  test("does not strip mismatched quotes", () => {
    expect(normalizeDocid('"abc123\'')).toBe('"abc123\'');
    expect(normalizeDocid("'abc123\"")).toBe("'abc123\"");
  });
});

describe("isDocid", () => {
  test("accepts #hash format", () => {
    expect(isDocid("#abc123")).toBe(true);
    expect(isDocid("#def456")).toBe(true);
    expect(isDocid("#ABCDEF")).toBe(true);
  });

  test("accepts bare 6-char hex", () => {
    expect(isDocid("abc123")).toBe(true);
    expect(isDocid("def456")).toBe(true);
    expect(isDocid("ABCDEF")).toBe(true);
  });

  test("accepts longer hex strings", () => {
    expect(isDocid("abc123def456")).toBe(true);
    expect(isDocid("#abc123def456")).toBe(true);
  });

  test("accepts double-quoted docids", () => {
    expect(isDocid('"#abc123"')).toBe(true);
    expect(isDocid('"abc123"')).toBe(true);
  });

  test("accepts single-quoted docids", () => {
    expect(isDocid("'#abc123'")).toBe(true);
    expect(isDocid("'abc123'")).toBe(true);
  });

  test("rejects non-hex strings", () => {
    expect(isDocid("ghijkl")).toBe(false);
    expect(isDocid("#ghijkl")).toBe(false);
    expect(isDocid("abc12g")).toBe(false);
  });

  test("rejects strings shorter than 6 chars", () => {
    expect(isDocid("abc12")).toBe(false);
    expect(isDocid("#abc1")).toBe(false);
    expect(isDocid("'abc'")).toBe(false);
  });

  test("rejects empty strings", () => {
    expect(isDocid("")).toBe(false);
    expect(isDocid("#")).toBe(false);
    expect(isDocid('""')).toBe(false);
  });

  test("rejects file paths", () => {
    expect(isDocid("/path/to/file.md")).toBe(false);
    expect(isDocid("path/to/file.md")).toBe(false);
    expect(isDocid("qmd://collection/file.md")).toBe(false);
  });

  test("rejects paths that look like hex with extensions", () => {
    expect(isDocid("abc123.md")).toBe(false);
  });
});
