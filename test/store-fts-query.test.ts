/**
 * store-fts-query.test.ts - Unit and SQLite integration tests for buildFTS5Query
 * and searchFTS stopword / prefix-wildcard behavior.
 *
 * Run with: npx vitest run test/store-fts-query.test.ts
 *        or: bun test test/store-fts-query.test.ts
 */

import { describe, test, expect, beforeAll, afterAll, afterEach } from "vitest";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import YAML from "yaml";
import {
  buildFTS5Query,
  createStore,
  hashContent,
  insertContent,
  insertDocument,
  syncConfigToDb,
  type Store,
} from "../src/store.js";
import type { CollectionConfig } from "../src/collections.js";

describe("buildFTS5Query (stopword & prefix rules)", () => {
  test("drops English function stopwords when content terms remain", () => {
    expect(buildFTS5Query("how to configure auth")).toBe('"configure"* AND "auth"*');
    expect(buildFTS5Query("am i considered in debt if i pay a mortgage"))
      .toBe('"considered"* AND "debt"* AND "pay"* AND "mortgage"*');
  });

  test("preserves content words that are only noise in intent strings", () => {
    expect(buildFTS5Query("release notes")).toBe('"release"* AND "notes"*');
    expect(buildFTS5Query("search find show get")).toBe('"search"* AND "find"* AND "show"* AND "get"*');
  });

  test("falls back to exact tokens when all positive terms are stopwords", () => {
    expect(buildFTS5Query("the and or")).toBe('"the" AND "and" AND "or"');
    expect(buildFTS5Query("in")).toBe('"in"');
    expect(buildFTS5Query("a")).toBe('"a"');
    expect(buildFTS5Query("the -sports")).toBe('"the" NOT "sports"*');
  });

  test("omits prefix wildcard on < 3 char non-stopwords", () => {
    expect(buildFTS5Query("go ai db ui")).toBe('"go" AND "ai" AND "db" AND "ui"');
    expect(buildFTS5Query("go memory model")).toBe('"go" AND "memory"* AND "model"*');
    expect(buildFTS5Query("C++ performance")).toBe('"c" AND "performance"*');
  });

  test("omits prefix wildcard on apostrophe contractions", () => {
    expect(buildFTS5Query("I can't update nexus")).toBe('"can\'t" AND "update"* AND "nexus"*');
    expect(buildFTS5Query("it's doesn't won't")).toBe('"it\'s" AND "doesn\'t" AND "won\'t"');
  });

  test("checks trailing segment length for underscore-joined terms", () => {
    expect(buildFTS5Query("apply_secrets")).toBe('"apply_secrets"*');
    expect(buildFTS5Query("__init__")).toBe('"__init__"*');
    expect(buildFTS5Query("foo_a")).toBe('"foo_a"');
    expect(buildFTS5Query("_")).toBe('"_"');
  });

  test("preserves quoted phrases and CJK terms intact while filtering outer stopwords", () => {
    expect(buildFTS5Query('"step by step" in the browser')).toBe('"step by step" AND "browser"*');
    expect(buildFTS5Query('"the and or"')).toBe('"the and or"');
    expect(buildFTS5Query("vector 关键词 in the")).toBe('"vector"* AND "关 键 词"');
  });

  test("never drops negated terms and applies exact matching to short/stop/contraction negations", () => {
    expect(buildFTS5Query("performance -in")).toBe('"performance"* NOT "in"');
    expect(buildFTS5Query("performance -go")).toBe('"performance"* NOT "go"');
    expect(buildFTS5Query("performance -can't")).toBe('"performance"* NOT "can\'t"');
    expect(buildFTS5Query("-sports -athlete")).toBeNull();
    expect(buildFTS5Query("")).toBeNull();
    expect(buildFTS5Query("   ")).toBeNull();
  });
});

describe("searchFTS integration with stopword and prefix rules", () => {
  let testDir: string;
  let currentStore: Store | null = null;
  const origConfigDir = process.env.QMD_CONFIG_DIR;

  async function setupStoreWithDocs(
    docs: ReadonlyArray<{ path: string; title: string; body: string }>,
  ): Promise<Store> {
    const configDir = await mkdtemp(join(testDir, "config-"));
    process.env.QMD_CONFIG_DIR = configDir;
    const collection = "kb";
    const config: CollectionConfig = {
      collections: { [collection]: { path: "/test/notes", pattern: "**/*.md" } },
    };
    await writeFile(join(configDir, "index.yml"), YAML.stringify(config));

    const store = createStore(
      join(testDir, `fts-${Date.now()}-${Math.random().toString(36).slice(2)}.sqlite`),
    );
    currentStore = store;
    syncConfigToDb(store.db, config);

    const now = new Date().toISOString();
    for (const d of docs) {
      const hash = await hashContent(d.body);
      insertContent(store.db, hash, d.body, now);
      insertDocument(store.db, collection, d.path, d.title, hash, now, now);
    }
    return store;
  }

  beforeAll(async () => {
    testDir = await mkdtemp(join(tmpdir(), "qmd-fts-query-"));
  });

  afterEach(async () => {
    currentStore?.close();
    currentStore = null;
    if (origConfigDir === undefined) delete process.env.QMD_CONFIG_DIR;
    else process.env.QMD_CONFIG_DIR = origConfigDir;
  });

  afterAll(async () => {
    await rm(testDir, { recursive: true, force: true });
  });

  test("natural-language query matches even when function stopwords are absent from doc", async () => {
    const store = await setupStoreWithDocs([
      {
        path: "auth.md",
        title: "Authentication Setup",
        body: "Configure authentication tokens and session timeouts.",
      },
    ]);

    const hits = store.searchFTS("how to configure auth", 10);
    expect(hits.map(h => h.displayPath)).toEqual(["kb/auth.md"]);
  });

  test("short terms (< 3 chars) match exact tokens without expanding to longer words", async () => {
    const store = await setupStoreWithDocs([
      { path: "go.md", title: "Go", body: "Go memory model and goroutines." },
      { path: "google.md", title: "Google", body: "Google search ranking and goals." },
      { path: "uk.md", title: "UK", body: "UK tax residency rules." },
      { path: "ukulele.md", title: "Ukulele", body: "How to tune a ukulele." },
    ]);

    expect(store.searchFTS("go", 10).map(h => h.displayPath)).toEqual(["kb/go.md"]);
    expect(store.searchFTS("uk", 10).map(h => h.displayPath)).toEqual(["kb/uk.md"]);
  });

  test("contractions match exact contractions and not unrelated prefix phrases", async () => {
    const store = await setupStoreWithDocs([
      { path: "cant.md", title: "Wifi Error", body: "I can't connect to the router." },
      { path: "cantry.md", title: "Retry", body: "I can try to connect again later." },
    ]);

    expect(store.searchFTS("can't connect", 10).map(h => h.displayPath)).toEqual(["kb/cant.md"]);
  });

  test("all-stopword queries fall back safely and return exact matches", async () => {
    const store = await setupStoreWithDocs([
      { path: "logic.md", title: "Boolean", body: "Using the and or operators." },
      { path: "other.md", title: "Other", body: "Using theme and order." },
    ]);

    const hits = store.searchFTS("the and or", 10);
    expect(hits.map(h => h.displayPath)).toEqual(["kb/logic.md"]);
  });

  test("content words like release notes and >= 3 char prefixes still match", async () => {
    const store = await setupStoreWithDocs([
      { path: "rel.md", title: "Release Notes", body: "Release notes for v2." },
      { path: "rel-only.md", title: "Release", body: "Release process overview." },
    ]);

    expect(store.searchFTS("release notes", 10).map(h => h.displayPath)).toEqual(["kb/rel.md"]);
  });
});
