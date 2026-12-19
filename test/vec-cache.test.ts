import { describe, test, expect, afterEach, vi } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Worker } from "node:worker_threads";
import {
  createStore,
  deactivateDocument,
  insertContent,
  insertDocument,
  insertEmbedding,
  removeCollection,
  renameCollection,
  searchVec,
  structuredSearch,
} from "../src/store.js";
import { openDatabase, loadSqliteVec } from "../src/db.js";
import {
  invalidateVecCache,
  prepareCachedVecIndex,
  readVecSnapshot,
  releaseVecCache,
  resolveVecCacheMaxBytes,
  snapshotsEqual,
  VEC_CACHE_MIN_VECTORS,
} from "../src/vec-cache.js";

const tempDirs: string[] = [];

function makeTempDb(): string {
  const dir = mkdtempSync(join(tmpdir(), "qmd-vec-cache-"));
  tempDirs.push(dir);
  return join(dir, "test.sqlite");
}

afterEach(() => {
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

function unitVec(a: number, b: number, c: number, d: number): Float32Array {
  const norm = Math.hypot(a, b, c, d) || 1;
  return new Float32Array([a / norm, b / norm, c / norm, d / norm]);
}

function seedBackgroundDocs(store: ReturnType<typeof createStore>, model: string, now: string, count: number): void {
  const bgVec = unitVec(0, 0, 0, 1);
  store.db.transaction(() => {
    for (let i = 0; i < count; i++) {
      const hash = `bg_${i}`;
      insertContent(store.db, hash, `Background doc ${i}`, now);
      insertDocument(store.db, "bg", `bg_${i}.md`, `bg ${i}`, hash, now, now);
      insertEmbedding(store.db, hash, 0, 0, bgVec, model, now);
    }
  })();
}

describe("vec-cache exact parity and invalidation", () => {
  test("matches sqlite-vec ordering and scores across unscoped and scoped queries", async () => {
    const dbPath = makeTempDb();
    const store = createStore(dbPath);
    const now = new Date().toISOString();
    const model = "local-test-embed";
    store.ensureVecTable(4);
    seedBackgroundDocs(store, model, now, VEC_CACHE_MIN_VECTORS);

    const docs = [
      { col: "alpha", path: "a1.md", hash: "h_a1", vec: unitVec(1, 0, 0, 0) },
      { col: "alpha", path: "a2.md", hash: "h_a2", vec: unitVec(0.8, 0.6, 0, 0) },
      { col: "beta", path: "b1.md", hash: "h_b1", vec: unitVec(0.9, 0.43, 0, 0) },
      { col: "beta", path: "b2.md", hash: "h_b2", vec: unitVec(0, 1, 0, 0) },
      { col: "gamma", path: "g1.md", hash: "h_g1", vec: unitVec(0, 0, 1, 0) },
    ];

    for (const d of docs) {
      insertContent(store.db, d.hash, `Body of ${d.path}`, now);
      insertDocument(store.db, d.col, d.path, d.path, d.hash, now, now);
      insertEmbedding(store.db, d.hash, 0, 0, d.vec, model, now);
    }

    const query = Array.from(unitVec(0.95, 0.31, 0, 0));

    const unscoped1 = await searchVec(store.db, "q", model, 5, undefined, undefined, query);
    const unscoped2 = await searchVec(store.db, "q", model, 5, undefined, undefined, query);
    expect(unscoped2.map(r => r.filepath)).toEqual(unscoped1.map(r => r.filepath));
    expect(unscoped2[0]?.filepath).toBe("qmd://beta/b1.md");
    expect(unscoped2[1]?.filepath).toBe("qmd://alpha/a1.md");
    expect(unscoped2[2]?.filepath).toBe("qmd://alpha/a2.md");

    const alphaOnly = await searchVec(store.db, "q", model, 5, "alpha", undefined, query);
    expect(alphaOnly.map(r => r.filepath)).toEqual(["qmd://alpha/a1.md", "qmd://alpha/a2.md"]);

    const alphaGamma = await searchVec(store.db, "q", model, 5, ["alpha", "gamma"], undefined, query);
    expect(alphaGamma.map(r => r.filepath)).toEqual([
      "qmd://alpha/a1.md",
      "qmd://alpha/a2.md",
      "qmd://gamma/g1.md",
    ]);

    store.close();
  });

  test("cached single and batched searches preserve sqlite-vec membership at a tied cutoff", async () => {
    const store = createStore(makeTempDb());
    try {
      const model = "local-test-embed";
      const now = new Date().toISOString();
      const query = [1, 0, 0, 0];
      store.ensureVecTable(4);
      store.db.transaction(() => {
        // Reverse insertion order so rowid and filepath tie breakers disagree.
        for (let i = VEC_CACHE_MIN_VECTORS; i > 0; i--) {
          const hash = `tied-${i}`;
          const path = `${String(i).padStart(4, "0")}.md`;
          insertContent(store.db, hash, path, now);
          insertDocument(store.db, "docs", path, path, hash, now, now);
          insertEmbedding(store.db, hash, 0, 0, new Float32Array(query), model, now);
        }
      })();
      Object.assign(store, {
        llm: {
          embedModelName: model,
          embedBatch: async () => [1, 2].map(() => ({ embedding: query, model })),
        },
      });
      const run = async () => {
        const single = await searchVec(store.db, "x", model, 5, undefined, undefined, query);
        const batch = await structuredSearch(store, [
          { type: "vec", query: "x" }, { type: "vec", query: "y" },
        ], { limit: 5, skipRerank: true, collections: ["docs"] });
        return { single: single.map(r => r.filepath), batch: batch.map(r => r.file) };
      };
      expect(prepareCachedVecIndex(store.db, 4, { forceWarm: true })).not.toBeNull();
      const cached = await run();
      expect(cached.single).toHaveLength(5);
      expect(cached.batch).toHaveLength(5);
      // Caller-owned transactions always bypass the cache.
      store.db.exec("BEGIN");
      try {
        expect(cached).toEqual(await run());
      } finally {
        store.db.exec("ROLLBACK");
      }
    } finally {
      store.close();
    }
  });

  test("invalidates on same-connection insertEmbedding and cross-connection writes", async () => {
    const dbPath = makeTempDb();
    const store = createStore(dbPath);
    const now = new Date().toISOString();
    const model = "local-test-embed";
    store.ensureVecTable(4);
    seedBackgroundDocs(store, model, now, VEC_CACHE_MIN_VECTORS);

    insertContent(store.db, "h1", "doc 1", now);
    insertDocument(store.db, "col", "d1.md", "d1", "h1", now, now);
    insertEmbedding(store.db, "h1", 0, 0, unitVec(0, 1, 0, 0), model, now);

    const query = Array.from(unitVec(1, 0, 0, 0));
    await searchVec(store.db, "q", model, 5, "col", undefined, query);
    const before = await searchVec(store.db, "q", model, 5, "col", undefined, query);
    expect(before.map(r => r.filepath)).toEqual(["qmd://col/d1.md"]);

    // Same-connection mutation: add h2 matching query
    insertContent(store.db, "h2", "doc 2", now);
    insertDocument(store.db, "col", "d2.md", "d2", "h2", now, now);
    insertEmbedding(store.db, "h2", 0, 0, unitVec(1, 0, 0, 0), model, now);

    const afterSameConn = await searchVec(store.db, "q", model, 5, "col", undefined, query);
    expect(afterSameConn[0]?.filepath).toBe("qmd://col/d2.md");
    expect(afterSameConn[0]?.score).toBeCloseTo(1.0, 5);

    // Cross-connection write (another SQLite handle mutating the DB)
    const writerDb = openDatabase(dbPath);
    loadSqliteVec(writerDb);
    try {
      insertContent(writerDb, "h3", "doc 3", now);
      insertDocument(writerDb, "col", "d3.md", "d3", "h3", now, now);
      insertEmbedding(writerDb, "h3", 0, 0, unitVec(0.99, 0.14, 0, 0), model, now);
    } finally {
      releaseVecCache(writerDb);
      writerDb.close();
    }

    const afterCrossConn = await searchVec(store.db, "q", model, 5, "col", undefined, query);
    expect(afterCrossConn.map(r => r.filepath)).toContain("qmd://col/d3.md");
    expect(afterCrossConn[1]?.filepath).toBe("qmd://col/d3.md");

    store.close();
  });

  test("external cache-write bursts use fresh sqlite-vec results and rewarm after quiescence", async () => {
    const dbPath = makeTempDb();
    const store = createStore(dbPath);
    const now = new Date().toISOString();
    const model = "local-test-embed";
    store.ensureVecTable(4);
    seedBackgroundDocs(store, model, now, VEC_CACHE_MIN_VECTORS);
    const writer = openDatabase(dbPath);
    loadSqliteVec(writer);
    let clock = 0;
    const time = vi.spyOn(performance, "now").mockImplementation(() => clock);
    const originalPrepare = store.db.prepare.bind(store.db);
    let packs = 0;
    store.db.prepare = ((sql: string) => {
      if (sql.includes("vector_chunks00")) packs++;
      return originalPrepare(sql);
    }) as typeof store.db.prepare;
    const query = [1, 0, 0, 0];
    try {
      expect(prepareCachedVecIndex(store.db, 4, { forceWarm: true })).not.toBeNull();
      expect(packs).toBe(1);
      store.db.prepare("INSERT INTO llm_cache VALUES (?, ?, ?)").run("local", "result", 0);
      expect(prepareCachedVecIndex(store.db, 4)).not.toBeNull();
      expect(packs).toBe(1);

      for (let burst = 0; burst < 4; burst++) {
        clock += 900;
        writer.prepare("INSERT INTO llm_cache VALUES (?, ?, ?)").run(`external-${burst}`, "result", 0);
        if (burst === 1) insertEmbedding(writer, "bg_0", 0, 0, unitVec(1, 0, 0, 0), model, now);
        // Repeated searches/subqueries and forceWarm must not repack within a burst.
        for (let subquery = 0; subquery < 3; subquery++) {
          const results = await searchVec(store.db, "q", model, 1, "bg", undefined, query);
          if (burst >= 1) {
            expect(results[0]?.filepath).toBe("qmd://bg/bg_0.md");
            expect(results[0]?.score).toBeCloseTo(1, 5);
          }
          expect(prepareCachedVecIndex(store.db, 4, { forceWarm: true })).toBeNull();
        }
        expect(packs).toBe(1);
      }
      clock += 999;
      expect(prepareCachedVecIndex(store.db, 4, { forceWarm: true })).toBeNull();
      clock++;
      const recovered = prepareCachedVecIndex(store.db, 4);
      expect(recovered).not.toBeNull();
      expect(packs).toBe(2);
      expect((await recovered!.scan(query, 1))[0]?.distance).toBeCloseTo(0, 5);
      expect((await searchVec(store.db, "q", model, 1, "bg", undefined, query))[0]?.filepath).toBe("qmd://bg/bg_0.md");
      expect(packs).toBe(2);

      writer.prepare("INSERT INTO llm_cache VALUES (?, ?, ?)").run("renewed", "result", 0);
      expect(prepareCachedVecIndex(store.db, 4)).toBeNull();
      clock += 1000;
      expect(prepareCachedVecIndex(store.db, 4)).not.toBeNull();
      expect(packs).toBe(3);
    } finally {
      store.db.prepare = originalPrepare;
      time.mockRestore();
      releaseVecCache(writer);
      writer.close();
      store.close();
    }
  });

  test("external cooldown preserves structural skips and bypasses caller transactions", () => {
    const dbPath = makeTempDb();
    const store = createStore(dbPath);
    store.ensureVecTable(4);
    const writer = openDatabase(dbPath);
    loadSqliteVec(writer);
    let clock = 0;
    const time = vi.spyOn(performance, "now").mockImplementation(() => clock);
    const originalPrepare = store.db.prepare.bind(store.db);
    const sqlReads: string[] = [];
    store.db.prepare = ((sql: string) => {
      sqlReads.push(sql);
      return originalPrepare(sql);
    }) as typeof store.db.prepare;
    try {
      expect(prepareCachedVecIndex(store.db, 4)).toBeNull();
      writer.prepare("INSERT INTO llm_cache VALUES (?, ?, ?)").run("skip", "result", 0);
      expect(prepareCachedVecIndex(store.db, 4)).toBeNull();
      sqlReads.length = 0;
      expect(prepareCachedVecIndex(store.db, 4)).toBeNull();
      expect(sqlReads.some(sql => sql.includes("vector_rows"))).toBe(false);

      const now = new Date().toISOString();
      const model = "local-test-embed";
      // A structural skip must not delay warming after external vector growth.
      writer.transaction(() => {
        for (let i = 0; i < VEC_CACHE_MIN_VECTORS; i++) {
          insertContent(writer, `bg_${i}`, "background", now);
          insertDocument(writer, "bg", `bg_${i}.md`, "background", `bg_${i}`, now, now);
          insertEmbedding(writer, `bg_${i}`, 0, 0, unitVec(0, 0, 0, 1), model, now);
        }
      })();
      expect(prepareCachedVecIndex(store.db, 4, { forceWarm: true })).not.toBeNull();
      writer.prepare("INSERT INTO llm_cache VALUES (?, ?, ?)").run("pending", "result", 0);
      expect(prepareCachedVecIndex(store.db, 4)).toBeNull();
      clock += 1000;
      store.db.transaction(() => {
        sqlReads.length = 0;
        expect(prepareCachedVecIndex(store.db, 4, { forceWarm: true })).toBeNull();
        expect(sqlReads).toEqual([]);
      })();
      expect(prepareCachedVecIndex(store.db, 4)).not.toBeNull();
    } finally {
      store.db.prepare = originalPrepare;
      time.mockRestore();
      releaseVecCache(writer);
      writer.close();
      store.close();
    }
  });

  test("scanBatch produces identical matches and distances to sequential scan", async () => {
    const dbPath = makeTempDb();
    const store = createStore(dbPath);
    const now = new Date().toISOString();
    const model = "local-test-embed";
    store.ensureVecTable(4);
    seedBackgroundDocs(store, model, now, VEC_CACHE_MIN_VECTORS);

    insertContent(store.db, "ba", "a", now);
    insertDocument(store.db, "alpha", "a.md", "a", "ba", now, now);
    insertEmbedding(store.db, "ba", 0, 0, unitVec(1, 0, 0, 0), model, now);

    insertContent(store.db, "bb", "b", now);
    insertDocument(store.db, "alpha", "b.md", "b", "bb", now, now);
    insertEmbedding(store.db, "bb", 0, 0, unitVec(0, 1, 0, 0), model, now);

    insertContent(store.db, "bg", "g", now);
    insertDocument(store.db, "beta", "g.md", "g", "bg", now, now);
    insertEmbedding(store.db, "bg", 0, 0, unitVec(0, 0, 1, 0), model, now);

    const cached = prepareCachedVecIndex(store.db, 4, { forceWarm: true });
    expect(cached).not.toBeNull();

    const queries = [
      Array.from(unitVec(1, 0.1, 0, 0)),
      Array.from(unitVec(0.1, 1, 0, 0)),
      Array.from(unitVec(0, 0.1, 1, 0)),
    ];
    const batch = await cached!.scanBatch(queries, 10);
    for (let i = 0; i < queries.length; i++) {
      const single = await cached!.scan(queries[i]!, 10);
      expect(batch[i]).toEqual(single);
    }

    store.close();
  });

  test("worker-thread regime (>=4096 vectors): exact parity, concurrent invalidation without hang, rebuild isolation, NaN safety, and snapshot isolation", async () => {
    const dbPath = makeTempDb();
    const store = createStore(dbPath);
    const now = new Date().toISOString();
    const model = "local-test-embed";
    store.ensureVecTable(4);

    // Seed 4,200 background vectors across two collections to exercise real worker threads.
    store.db.transaction(() => {
      for (let i = 0; i < 4200; i++) {
        const hash = `wbg-${i}`;
        const col = i < 2100 ? "bg1" : "bg2";
        insertContent(store.db, hash, `worker background ${i}`, now);
        insertDocument(store.db, col, `d${i}.md`, `d${i}`, hash, now, now);
        insertEmbedding(store.db, hash, 0, 0, unitVec(0, 0, 0.2, 0.98), model, now);
      }
      // Early NaN-corrupted vector must not poison top-k min-heap or drop valid exact matches.
      insertContent(store.db, "nan-doc", "corrupt", now);
      insertDocument(store.db, "bg1", "nan.md", "nan", "nan-doc", now, now);
      insertEmbedding(store.db, "nan-doc", 0, 0, new Float32Array([Number.NaN, 0, 0, 0]), model, now);

      insertContent(store.db, "hit-1", "exact hit 1", now);
      insertDocument(store.db, "bg1", "hit1.md", "hit1", "hit-1", now, now);
      insertEmbedding(store.db, "hit-1", 0, 0, unitVec(1, 0, 0, 0), model, now);

      insertContent(store.db, "hit-2", "exact hit 2", now);
      insertDocument(store.db, "bg2", "hit2.md", "hit2", "hit-2", now, now);
      insertEmbedding(store.db, "hit-2", 0, 0, unitVec(0.95, 0.31, 0, 0), model, now);
    })();

    const query = Array.from(unitVec(1, 0, 0, 0));

    // Verify prepareCachedVecIndex builds inside an atomic SQLite read transaction.
    let sawTxDuringChunkRead = false;
    const origPrepare = store.db.prepare.bind(store.db);
    store.db.prepare = ((sql: string) => {
      if (sql.includes("vector_chunks00")) {
        sawTxDuringChunkRead = store.db.inTransaction;
      }
      return origPrepare(sql);
    }) as typeof store.db.prepare;

    const cached1 = prepareCachedVecIndex(store.db, 4, { forceWarm: true });
    store.db.prepare = origPrepare;
    expect(cached1).not.toBeNull();
    expect(sawTxDuringChunkRead).toBe(true);

    // Parallel worker scan & scanBatch must return exact top matches and ignore NaN row.
    const workerMatches = await cached1!.scan(query, 5);
    expect(workerMatches.length).toBe(5);
    expect(workerMatches.every(m => Number.isFinite(m.distance))).toBe(true);
    expect(workerMatches[0]!.distance).toBeCloseTo(0, 5);

    const batchMatches = await cached1!.scanBatch([query, Array.from(unitVec(0.95, 0.31, 0, 0))], 5);
    expect(batchMatches[0]).toEqual(workerMatches);

    // Guard invalid k <= 0 cleanly without crashing workers; subsequent scans succeed.
    expect(await cached1!.scan(query, 0)).toEqual([]);
    expect(await cached1!.scan(query, -5)).toEqual([]);
    expect((await cached1!.scan(query, 3))[0]!.distance).toBeCloseTo(0, 5);

    // Concurrent invalidation during an in-flight worker scan must settle promptly (no hang).
    const inflight = cached1!.scan(query, 5);
    invalidateVecCache(store.db);
    const settled = await Promise.race([
      inflight,
      new Promise<"HUNG">(resolve => setTimeout(() => resolve("HUNG"), 3000)),
    ]);
    expect(settled).not.toBe("HUNG");
    expect(Array.isArray(settled) && settled[0]!.distance).toBeCloseTo(0, 5);

    // Rebuild isolation: cached1 bound to old snapshot never reads vectors from cached2.
    const cachedOld = prepareCachedVecIndex(store.db, 4, { forceWarm: true })!;
    insertContent(store.db, "hit-new", "new closer hit", now);
    insertDocument(store.db, "bg1", "hit-new.md", "hit-new", "hit-new", now, now);
    insertEmbedding(store.db, "hit-new", 0, 0, unitVec(0, 1, 0, 0), model, now);
    const cachedNew = prepareCachedVecIndex(store.db, 4, { forceWarm: true })!;
    const qY = Array.from(unitVec(0, 1, 0, 0));
    const newHit = await cachedNew.scan(qY, 1);
    const oldHit = await cachedOld.scan(qY, 1);
    expect(newHit[0]!.distance).toBeCloseTo(0, 5);
    expect(oldHit[0]!.distance).toBeGreaterThan(0.5);

    // Snapshot isolation: same-connection deactivateDocument interleaved while multi-collection
    // worker scan awaits must not leak deactivated documents in searchVec results.
    const searchPromise = searchVec(store.db, "q", model, 5, ["bg1", "bg2"], undefined, query);
    deactivateDocument(store.db, "bg1", "hit1.md");
    const isolatedResults = await searchPromise;
    expect(isolatedResults.some(r => r.filepath === "qmd://bg1/hit1.md")).toBe(false);

    // Direct snapshot API: pure-read prepareCachedVecIndex on a fresh handle
    // must keep snapshot generation at 0, and releaseVecCache must never reset
    // generation back to 0 (preventing ABA snapshot collisions after an in-place overwrite).
    const freshSnapPath = makeTempDb();
    const freshSnapStore = createStore(freshSnapPath);
    freshSnapStore.ensureVecTable(4);
    seedBackgroundDocs(freshSnapStore, model, now, VEC_CACHE_MIN_VECTORS);
    const freshSnapReader = openDatabase(freshSnapPath);
    loadSqliteVec(freshSnapReader);
    try {
      const snapBeforeRead = readVecSnapshot(freshSnapReader);
      expect(snapBeforeRead.generation).toBe(0);
      expect(prepareCachedVecIndex(freshSnapReader, 4, { forceWarm: true })).not.toBeNull();
      const snapAfterRead = readVecSnapshot(freshSnapReader);
      expect(snapshotsEqual(snapBeforeRead, snapAfterRead)).toBe(true);
      insertEmbedding(freshSnapReader, "bg_0", 0, 777, unitVec(1, 0, 0, 0), model, now);
      releaseVecCache(freshSnapReader);
      const snapAfterRelease = readVecSnapshot(freshSnapReader);
      expect(snapAfterRelease.dataVersion).toBe(snapBeforeRead.dataVersion);
      expect(snapAfterRelease.schemaVersion).toBe(snapBeforeRead.schemaVersion);
      expect(snapshotsEqual(snapBeforeRead, snapAfterRelease)).toBe(false);
    } finally {
      freshSnapReader.close();
      freshSnapStore.close();
    }

    // Direct invalidateVecCache before any prepareCachedVecIndex call must also advance generation.
    const untouchedSnapStore = createStore(makeTempDb());
    untouchedSnapStore.ensureVecTable(4);
    const snapBeforeInv = readVecSnapshot(untouchedSnapStore.db);
    invalidateVecCache(untouchedSnapStore.db);
    const snapAfterInv = readVecSnapshot(untouchedSnapStore.db);
    expect(snapshotsEqual(snapBeforeInv, snapAfterInv)).toBe(false);
    untouchedSnapStore.close();

    // Raw pre-v2 legacy DB lacking vector_rows must return null cleanly without throwing.
    const rawLegacyDb = openDatabase(makeTempDb());
    loadSqliteVec(rawLegacyDb);
    rawLegacyDb.exec("CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[4] distance_metric=cosine)");
    expect(prepareCachedVecIndex(rawLegacyDb, 4, { forceWarm: true })).toBeNull();
    rawLegacyDb.close();

    // In-place overwrite isolation: same-connection insertEmbedding updating an existing
    // rowid's vector & pos while an unscoped worker-thread scan (>=4096 vectors) awaits
    // must never produce a torn read combining pre-overwrite score with post-overwrite chunkPos.
    const inplaceQuery = Array.from(unitVec(0.95, 0.31, 0, 0));
    const inplaceSearch = searchVec(store.db, "q", model, 5, undefined, undefined, inplaceQuery);
    insertEmbedding(store.db, "hit-2", 0, 777, unitVec(0, 0, 1, 0), model, now);
    const inplaceResults = await inplaceSearch;
    const hit2 = inplaceResults.find(r => r.filepath === "qmd://bg2/hit2.md");
    expect(hit2 && hit2.score > 0.9 && hit2.chunkPos === 777).toBeFalsy();
    expect(hit2?.score ?? 0).toBeLessThan(0.5);

    // Collection-scope isolation: same-connection renameCollection interleaved while
    // multi-collection worker scan awaits must not return documents outside requested scope.
    const renameSearch = searchVec(store.db, "q", model, 5, ["bg1", "bg2"], undefined, query);
    renameCollection(store.db, "bg2", "bg2_renamed");
    const scopedAfterRename = await renameSearch;
    expect(scopedAfterRename.every(r => r.collectionName === "bg1" || r.collectionName === "bg2")).toBe(true);

    // Dropping vectors below VEC_CACHE_MIN_VECTORS via removeCollection releases cache cleanly.
    removeCollection(store.db, "bg1");
    removeCollection(store.db, "bg2_renamed");
    expect(prepareCachedVecIndex(store.db, 4, { forceWarm: true })).toBeNull();

    store.close();
  });

  test("structuredSearch exercises searchVecBatchCached end-to-end with multi-chunk widening and honors overridden store.searchVec", async () => {
    const dbPath = makeTempDb();
    const store = createStore(dbPath);
    const now = new Date().toISOString();
    const model = "local-test-embed";
    store.ensureVecTable(4);

    // Seed >= VEC_CACHE_MIN_VECTORS rows plus one long doc with 65 chunks identical
    // to queryA so structuredSearch's initial initK (20 * 3 = 60) fills with a single
    // doc and must widen to find second-a (which is orthogonal to queryB).
    seedBackgroundDocs(store, model, now, VEC_CACHE_MIN_VECTORS);
    store.db.transaction(() => {
      insertContent(store.db, "chunky-doc", "many chunks matching query A", now);
      insertDocument(store.db, "alpha", "chunky.md", "Chunky", "chunky-doc", now, now);
      for (let seq = 0; seq < 65; seq++) {
        insertEmbedding(store.db, "chunky-doc", seq, seq * 100, unitVec(1, 0, 0, 0), model, now, 65);
      }
      insertContent(store.db, "second-a", "second match for query A", now);
      insertDocument(store.db, "alpha", "second-a.md", "Second A", "second-a", now, now);
      insertEmbedding(store.db, "second-a", 0, 0, unitVec(0.92, 0, 0.39, 0), model, now);

      insertContent(store.db, "hit-b", "match for query B", now);
      insertDocument(store.db, "beta", "hit-b.md", "Hit B", "hit-b", now, now);
      insertEmbedding(store.db, "hit-b", 0, 0, unitVec(0, 1, 0, 0), model, now);
    })();

    const qA = Array.from(unitVec(1, 0, 0, 0));
    const qB = Array.from(unitVec(0, 1, 0, 0));
    Object.assign(store, {
      llm: {
        embedModelName: model,
        embedBatch: async () => [
          { embedding: qA, model },
          { embedding: qB, model },
        ],
      },
    });

    const batchRes = await structuredSearch(
      store,
      [
        { type: "vec", query: "query A" },
        { type: "vec", query: "query B" },
      ],
      { limit: 5, skipRerank: true },
    );
    const files = batchRes.map(r => r.file);
    expect(files).toContain("qmd://alpha/chunky.md");
    expect(files).toContain("qmd://alpha/second-a.md");
    expect(files).toContain("qmd://beta/hit-b.md");

    // Overriding store.searchVec must bypass searchVecBatchCached and invoke the override.
    let overrideCalls = 0;
    store.searchVec = async () => {
      overrideCalls++;
      return [];
    };
    const overriddenRes = await structuredSearch(
      store,
      [
        { type: "vec", query: "query A" },
        { type: "vec", query: "query B" },
      ],
      { limit: 5, skipRerank: true },
    );
    expect(overrideCalls).toBe(2);
    expect(overriddenRes).toEqual([]);

    store.close();
  });

  test("bypasses cache inside caller-owned transactions so rolled-back writes never leak into RAM", async () => {
    const dbPath = makeTempDb();
    const store = createStore(dbPath);
    const now = new Date().toISOString();
    const model = "local-test-embed";
    store.ensureVecTable(4);
    seedBackgroundDocs(store, model, now, VEC_CACHE_MIN_VECTORS);
    insertContent(store.db, "tx-target", "committed doc", now);
    insertDocument(store.db, "docs", "tx-target.md", "Tx Target", "tx-target", now, now);
    insertEmbedding(store.db, "tx-target", 0, 42, unitVec(0, 0, 1, 0), model, now);

    // Warm the cache on committed state.
    expect(prepareCachedVecIndex(store.db, 4, { forceWarm: true })).not.toBeNull();
    const query = Array.from(unitVec(1, 0, 0, 0));

    // Caller opens a transaction, overwrites tx-target to match query, runs a
    // precomputed search while inTransaction, then rolls back.
    store.db.exec("BEGIN");
    try {
      insertEmbedding(store.db, "tx-target", 0, 999, unitVec(1, 0, 0, 0), model, now);
      expect(store.db.inTransaction).toBe(true);
      expect(prepareCachedVecIndex(store.db, 4, { forceWarm: true })).toBeNull();
      const inTxResults = await searchVec(store.db, "q", model, 5, "docs", undefined, query);
      expect(inTxResults[0]?.filepath).toBe("qmd://docs/tx-target.md");
      expect(inTxResults[0]?.chunkPos).toBe(999);
    } finally {
      store.db.exec("ROLLBACK");
    }

    // After rollback, committed state (vector [0,0,1,0], pos=42) must be served,
    // never the rolled-back [1,0,0,0] / pos=999 snapshot.
    expect(store.db.inTransaction).toBe(false);
    const afterRollback = await searchVec(store.db, "q", model, 5, "docs", undefined, query);
    const targetAfter = afterRollback.find(r => r.filepath === "qmd://docs/tx-target.md");
    expect(targetAfter?.chunkPos).toBe(42);
    expect(targetAfter?.score ?? 0).toBeLessThan(0.5);

    store.close();
  });

  test("O(1) snapshot validation and skipSnapshot fast-reject avoid scanning vector_rows on warm hits", () => {
    const dbPath = makeTempDb();
    const store = createStore(dbPath);
    const now = new Date().toISOString();
    const model = "local-test-embed";
    store.ensureVecTable(4);

    // Small DB (< VEC_CACHE_MIN_VECTORS): first call caches skipSnapshot, second call skips in O(1).
    insertContent(store.db, "small-1", "small doc", now);
    insertDocument(store.db, "docs", "small.md", "Small", "small-1", now, now);
    insertEmbedding(store.db, "small-1", 0, 0, unitVec(1, 0, 0, 0), model, now);

    expect(prepareCachedVecIndex(store.db, 4, { forceWarm: true })).toBeNull();

    const originalPrepare = store.db.prepare.bind(store.db);
    const preparedSql: string[] = [];
    store.db.prepare = ((sql: string) => {
      preparedSql.push(sql);
      return originalPrepare(sql);
    }) as typeof store.db.prepare;

    try {
      // Second call on unchanged small DB must skip via O(1) PRAGMAs only (no vector_rows query).
      expect(prepareCachedVecIndex(store.db, 4, { forceWarm: true })).toBeNull();
      expect(preparedSql.some(s => s.includes("vector_rows"))).toBe(false);

      // readVecSnapshot itself must also perform zero vector_rows queries.
      preparedSql.length = 0;
      const snap = readVecSnapshot(store.db);
      expect(snap.dataVersion).toBeGreaterThanOrEqual(0);
      expect(snap.schemaVersion).toBeGreaterThan(0);
      expect(preparedSql.some(s => s.includes("vector_rows"))).toBe(false);
    } finally {
      store.db.prepare = originalPrepare;
    }

    // Growing the table to >= VEC_CACHE_MIN_VECTORS invalidates skipSnapshot and warms cache;
    // subsequent warm hits also perform zero vector_rows queries.
    seedBackgroundDocs(store, model, now, VEC_CACHE_MIN_VECTORS);
    expect(prepareCachedVecIndex(store.db, 4, { forceWarm: true })).not.toBeNull();

    preparedSql.length = 0;
    store.db.prepare = ((sql: string) => {
      preparedSql.push(sql);
      return originalPrepare(sql);
    }) as typeof store.db.prepare;
    try {
      expect(prepareCachedVecIndex(store.db, 4, { forceWarm: true })).not.toBeNull();
      expect(preparedSql.some(s => s.includes("vector_rows"))).toBe(false);
    } finally {
      store.db.prepare = originalPrepare;
    }

    store.close();
  });

  test("disposes stale index and workers on cross-connection dimension change without poisoning skipSnapshot", async () => {
    const dbPath = makeTempDb();
    const writer = createStore(dbPath);
    const reader = openDatabase(dbPath);
    loadSqliteVec(reader);
    const now = new Date().toISOString();
    const model = "local-test-embed";
    const terminateSpy = vi.spyOn(Worker.prototype, "terminate");
    let clock = 0;
    const time = vi.spyOn(performance, "now").mockImplementation(() => clock);

    try {
      writer.ensureVecTable(4);
      seedBackgroundDocs(writer, model, now, 4200);

      const warm4 = prepareCachedVecIndex(reader, 4, { forceWarm: true });
      expect(warm4).not.toBeNull();
      await warm4!.scan([1, 0, 0, 0], 5);
      expect(terminateSpy).not.toHaveBeenCalled();

      // Cross-connection rebuild with a different embedding dimension (8d).
      writer.db.exec("DROP TABLE IF EXISTS vectors_by_collection; DELETE FROM vector_rows; DELETE FROM content_vectors;");
      writer.ensureVecTable(8);
      writer.db.transaction(() => {
        for (let i = 0; i < VEC_CACHE_MIN_VECTORS; i++) {
          const v = new Float32Array([1, 0, 0, 0, 0, 0, 0, 0]);
          insertEmbedding(writer.db, `bg_${i}`, 0, 0, v, model, now);
        }
      })();

      // Calling with old dim=4 must return null AND immediately dispose stale workers.
      expect(prepareCachedVecIndex(reader, 4, { forceWarm: true })).toBeNull();
      expect(terminateSpy.mock.calls.length).toBeGreaterThanOrEqual(2);

      // After external writes settle, a matching dimension can warm (no poisoned skip).
      clock += 1000;
      expect(prepareCachedVecIndex(reader, 8, { forceWarm: true })).not.toBeNull();
    } finally {
      releaseVecCache(reader);
      terminateSpy.mockRestore();
      time.mockRestore();
      reader.close();
      writer.close();
    }
  });
});

describe("vector cache ceiling", () => {
  const original = process.env.QMD_VEC_CACHE_MAX_BYTES;

  afterEach(() => {
    if (original === undefined) delete process.env.QMD_VEC_CACHE_MAX_BYTES;
    else process.env.QMD_VEC_CACHE_MAX_BYTES = original;
  });

  test("rechecks exact byte limits for skipped and warm indexes on the same connection", async () => {
    const store = createStore(makeTempDb());
    try {
      const count = VEC_CACHE_MIN_VECTORS + 1;
      const bytes = count * 4 * Float32Array.BYTES_PER_ELEMENT;
      const model = "local-test-embed";
      store.ensureVecTable(4);
      seedBackgroundDocs(store, model, new Date().toISOString(), count);
      const prepare = () => prepareCachedVecIndex(store.db, 4, { forceWarm: true });

      process.env.QMD_VEC_CACHE_MAX_BYTES = String(bytes - 1);
      expect(prepare()).toBeNull();
      process.env.QMD_VEC_CACHE_MAX_BYTES = String(bytes);
      const cached = prepare();
      expect(cached).not.toBeNull();
      expect(prepare()?.snapshot).toBe(cached?.snapshot);

      process.env.QMD_VEC_CACHE_MAX_BYTES = "0";
      expect(prepare()).toBeNull();
      expect(snapshotsEqual(readVecSnapshot(store.db), cached!.snapshot)).toBe(false);
      const hits = await searchVec(store.db, "q", model, 5, undefined, undefined, [0, 0, 0, 1]);
      expect(hits).toHaveLength(5);
      expect(hits[0]?.score).toBeCloseTo(1);
      process.env.QMD_VEC_CACHE_MAX_BYTES = " 1073741824 ";
      expect(prepare()).not.toBeNull();
      process.env.QMD_VEC_CACHE_MAX_BYTES = String(bytes - 1);
      expect(prepare()).toBeNull();
      delete process.env.QMD_VEC_CACHE_MAX_BYTES;
      expect(prepare()).not.toBeNull();
    } finally {
      store.close();
    }
  });

  test("accepts whole decimal bytes and warns once for invalid limits", () => {
    const write = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    try {
      expect(resolveVecCacheMaxBytes(undefined)).toBe(536870912);
      expect(resolveVecCacheMaxBytes("  ")).toBe(536870912);
      expect(resolveVecCacheMaxBytes("0")).toBe(0);
      expect(resolveVecCacheMaxBytes(" 1073741824 ")).toBe(1073741824);
      expect(write).not.toHaveBeenCalled();
      for (const value of ["1GiB", "-1", "0.1", "1e3", "0x10", "NaN", "Infinity", "9007199254740993", "1GiB"]) {
        expect(resolveVecCacheMaxBytes(value)).toBe(536870912);
      }
      expect(write).toHaveBeenCalledTimes(1);
      expect(write.mock.calls[0]?.[0]).toContain("QMD_VEC_CACHE_MAX_BYTES");
    } finally {
      write.mockRestore();
    }
  });
});
