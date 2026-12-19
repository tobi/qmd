/**
 * vec-cache.ts - Exact in-memory partitioned Float32 cosine KNN cache.
 *
 * Accelerates repeated unscoped and collection-scoped vector searches on
 * warm connections (hybridQuery, structuredSearch, MCP/HTTP daemons, SDK
 * sessions) by packing normalized vectors from vec0's shadow tables into a
 * collection-grouped SharedArrayBuffer scanned in parallel by unref'd worker
 * threads. Snapshots and matrix builds execute atomically inside one SQLite
 * read transaction. Each snapshot owns its worker pool. The limit (default 512 MiB)
 * covers one packed matrix. Workers, mappings and other allocations use
 * additional memory. Invalidation, mismatch or worker exit falls back without
 * hanging in-flight scans.
 */

import { availableParallelism } from "node:os";
import { Worker } from "node:worker_threads";
import type { Database } from "./db.js";
import { VEC_ROWS_TABLE, vecLayout } from "./vec-layout.js";

/** Default packed matrix limit (512 MiB); larger indexes stay on sqlite-vec. */
export const VEC_CACHE_MAX_BYTES = 512 * 1024 * 1024;
/** Below this size sqlite-vec already scans in <1 ms, so caching adds no benefit. */
export const VEC_CACHE_MIN_VECTORS = 512;
/** Vector count threshold above which scans fan out across worker threads. */
const WORKER_MIN_VECTORS = 4096;
/** Terminate idle workers after 30s so idle connections retain zero threads. */
const WORKER_IDLE_TIMEOUT_MS = 30_000;
/** Let external write bursts settle before allocating another packed matrix. */
const EXTERNAL_WRITE_COOLDOWN_MS = 1_000;

let warnedMaxBytes = false;

/** QMD_VEC_CACHE_MAX_BYTES limits one packed matrix. Zero disables packing.
 * Unset or empty values use the default. Reject malformed or unsafe byte counts.
 */
export function resolveVecCacheMaxBytes(raw: string | undefined): number {
  const value = raw?.trim();
  if (!value) return VEC_CACHE_MAX_BYTES;
  const bytes = Number(value);
  if (/^[0-9]+$/.test(value) && Number.isSafeInteger(bytes)) return bytes;
  if (!warnedMaxBytes) {
    warnedMaxBytes = true;
    process.stderr.write(`QMD Warning: invalid QMD_VEC_CACHE_MAX_BYTES, using ${VEC_CACHE_MAX_BYTES} bytes.\n`);
  }
  return VEC_CACHE_MAX_BYTES;
}

export interface VecCacheMatch {
  rowid: number;
  distance: number;
}

export interface VecCacheSnapshot {
  dataVersion: number;
  schemaVersion: number;
  generation: number;
}

interface PartitionRange {
  start: number;
  end: number;
}

interface WorkerSlot {
  worker: Worker;
  busy: boolean;
  exited: boolean;
}

interface PackedVecIndex {
  snapshot: VecCacheSnapshot;
  dim: number;
  count: number;
  /** SharedArrayBuffer holding `count * dim` unit-normalized float32 values. */
  sab: SharedArrayBuffer;
  vectors: Float32Array;
  /** SharedArrayBuffer holding `count` vec0 rowids. */
  rowidsSab: SharedArrayBuffer;
  rowids: Int32Array;
  /** Contiguous `[start, end)` index range per `collection_id`. */
  partitions: Map<number, PartitionRange>;
  /** Worker pool bound exclusively to this snapshot's buffers and dim. */
  workers: WorkerSlot[];
  idleTimer: ReturnType<typeof setTimeout> | null;
  disposed: boolean;
}

interface DbVecCacheState {
  maxBytes: number;
  queryCount: number;
  generation: number;
  index: PackedVecIndex | null;
  skipSnapshot: VecCacheSnapshot | null;
  externalWrite: { dataVersion: number; stableSince: number } | null;
}

const cacheByDb = new WeakMap<Database, DbVecCacheState>();
let nextLocalGeneration = 1;

function getState(db: Database): DbVecCacheState {
  let state = cacheByDb.get(db);
  if (!state) {
    state = { maxBytes: VEC_CACHE_MAX_BYTES, queryCount: 0, generation: 0, index: null, skipSnapshot: null, externalWrite: null };
    cacheByDb.set(db, state);
  }
  return state;
}

/**
 * Strictly O(1) snapshot fingerprint of the vector table state: detects
 * cross-connection commits (PRAGMA data_version), DDL changes (PRAGMA
 * schema_version), and same-connection mutations/releases (monotonic local
 * generation) without scanning `vector_rows`.
 */
export function readVecSnapshot(db: Database): VecCacheSnapshot {
  const dvRow = db.prepare("PRAGMA data_version").get() as { data_version?: number } | undefined;
  const svRow = db.prepare("PRAGMA schema_version").get() as { schema_version?: number } | undefined;
  return {
    dataVersion: dvRow?.data_version ?? 0,
    schemaVersion: svRow?.schema_version ?? 0,
    generation: cacheByDb.get(db)?.generation ?? 0,
  };
}

export function snapshotsEqual(a: VecCacheSnapshot, b: VecCacheSnapshot): boolean {
  return (
    a.dataVersion === b.dataVersion &&
    a.schemaVersion === b.schemaVersion &&
    a.generation === b.generation
  );
}

/** Inline worker script computing exact top-k cosine distances over a row slice. */
const SCAN_WORKER_SCRIPT = `
const { parentPort, workerData } = require("node:worker_threads");
const { sab, rowidsSab, dim } = workerData;
const vectors = new Float32Array(sab);
const rowids = new Int32Array(rowidsSab);

function pushHeap(topScores, topIds, cap, size, dot, id) {
  if (!Number.isFinite(dot)) return size;
  if (size < cap) {
    let pos = size++;
    topScores[pos] = dot;
    topIds[pos] = id;
    while (pos > 0) {
      const parent = (pos - 1) >> 1;
      const ps = topScores[parent];
      const pid = topIds[parent];
      if (dot < ps || (dot === ps && id > pid)) {
        topScores[pos] = ps;
        topIds[pos] = pid;
        topScores[parent] = dot;
        topIds[parent] = id;
        pos = parent;
      } else {
        break;
      }
    }
    return size;
  }
  if (dot > topScores[0] || (dot === topScores[0] && id < topIds[0])) {
    topScores[0] = dot;
    topIds[0] = id;
    let pos = 0;
    while (true) {
      const left = (pos << 1) + 1;
      if (left >= cap) break;
      const right = left + 1;
      let smallest = left;
      if (
        right < cap &&
        (topScores[right] < topScores[left] ||
          (topScores[right] === topScores[left] && topIds[right] > topIds[left]))
      ) {
        smallest = right;
      }
      if (
        topScores[smallest] < topScores[pos] ||
        (topScores[smallest] === topScores[pos] && topIds[smallest] > topIds[pos])
      ) {
        const ts = topScores[pos];
        const tid = topIds[pos];
        topScores[pos] = topScores[smallest];
        topIds[pos] = topIds[smallest];
        topScores[smallest] = ts;
        topIds[smallest] = tid;
        pos = smallest;
      } else {
        break;
      }
    }
  }
  return size;
}

function scanRange(q, start, end, k) {
  const count = end - start;
  const cap = Math.min(Math.floor(k), count);
  if (cap <= 0) return [];
  const topScores = new Float64Array(cap);
  const topIds = new Int32Array(cap);
  let heapSize = 0;
  const qLen = dim;
  const limit4 = qLen - 3;

  for (let i = start; i < end; i++) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const base = i * qLen;
    let d = 0;
    for (; d < limit4; d += 4) {
      s0 += vectors[base + d] * q[d];
      s1 += vectors[base + d + 1] * q[d + 1];
      s2 += vectors[base + d + 2] * q[d + 2];
      s3 += vectors[base + d + 3] * q[d + 3];
    }
    let dot = s0 + s1 + s2 + s3;
    for (; d < qLen; d++) dot += vectors[base + d] * q[d];

    heapSize = pushHeap(topScores, topIds, cap, heapSize, dot, rowids[i]);
  }

  const matches = new Array(heapSize);
  for (let i = 0; i < heapSize; i++) {
    matches[i] = { rowid: topIds[i], distance: 1 - topScores[i] };
  }
  return matches;
}

function scanRangeBatch(queries, start, end, k) {
  const qCount = queries.length;
  const count = end - start;
  const cap = Math.min(Math.floor(k), count);
  if (qCount === 0) return [];
  if (cap <= 0) return queries.map(() => []);

  const heaps = new Array(qCount);
  for (let qi = 0; qi < qCount; qi++) {
    heaps[qi] = {
      scores: new Float64Array(cap),
      ids: new Int32Array(cap),
      size: 0,
    };
  }
  const qLen = dim;
  const limit4 = qLen - 3;

  // Outer loop over vectors keeps each document vector hot in L1 cache across
  // all Q query dot products, cutting main-memory reads by ~Qx.
  for (let i = start; i < end; i++) {
    const base = i * qLen;
    const id = rowids[i];
    for (let qi = 0; qi < qCount; qi++) {
      const q = queries[qi];
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      let d = 0;
      for (; d < limit4; d += 4) {
        s0 += vectors[base + d] * q[d];
        s1 += vectors[base + d + 1] * q[d + 1];
        s2 += vectors[base + d + 2] * q[d + 2];
        s3 += vectors[base + d + 3] * q[d + 3];
      }
      let dot = s0 + s1 + s2 + s3;
      for (; d < qLen; d++) dot += vectors[base + d] * q[d];

      const h = heaps[qi];
      h.size = pushHeap(h.scores, h.ids, cap, h.size, dot, id);
    }
  }

  const results = new Array(qCount);
  for (let qi = 0; qi < qCount; qi++) {
    const h = heaps[qi];
    const matches = new Array(h.size);
    for (let i = 0; i < h.size; i++) {
      matches[i] = { rowid: h.ids[i], distance: 1 - h.scores[i] };
    }
    results[qi] = matches;
  }
  return results;
}

parentPort.on("message", ({ id, query, queries, start, end, k }) => {
  if (queries) {
    const batchMatches = scanRangeBatch(queries, start, end, k);
    parentPort.postMessage({ id, batchMatches });
  } else {
    const matches = scanRange(query, start, end, k);
    parentPort.postMessage({ id, matches });
  }
});
`;

function normalizeQuery(embedding: readonly number[]): Float32Array {
  const dim = embedding.length;
  const q = new Float32Array(dim);
  let normSq = 0;
  for (let d = 0; d < dim; d++) {
    const v = embedding[d]!;
    normSq += v * v;
  }
  const inv = normSq > 0 && Number.isFinite(normSq) ? 1 / Math.sqrt(normSq) : 0;
  for (let d = 0; d < dim; d++) {
    q[d] = embedding[d]! * inv;
  }
  return q;
}

function pushHeapSync(
  topScores: Float64Array,
  topIds: Int32Array,
  cap: number,
  size: number,
  dot: number,
  id: number,
): number {
  if (!Number.isFinite(dot)) return size;
  if (size < cap) {
    let pos = size++;
    topScores[pos] = dot;
    topIds[pos] = id;
    while (pos > 0) {
      const parent = (pos - 1) >> 1;
      const ps = topScores[parent]!;
      const pid = topIds[parent]!;
      if (dot < ps || (dot === ps && id > pid)) {
        topScores[pos] = ps;
        topIds[pos] = pid;
        topScores[parent] = dot;
        topIds[parent] = id;
        pos = parent;
      } else {
        break;
      }
    }
    return size;
  }
  if (dot > topScores[0]! || (dot === topScores[0]! && id < topIds[0]!)) {
    topScores[0] = dot;
    topIds[0] = id;
    let pos = 0;
    while (true) {
      const left = (pos << 1) + 1;
      if (left >= cap) break;
      const right = left + 1;
      let smallest = left;
      if (
        right < cap &&
        (topScores[right]! < topScores[left]! ||
          (topScores[right]! === topScores[left]! && topIds[right]! > topIds[left]!))
      ) {
        smallest = right;
      }
      if (
        topScores[smallest]! < topScores[pos]! ||
        (topScores[smallest]! === topScores[pos]! && topIds[smallest]! > topIds[pos]!)
      ) {
        const ts = topScores[pos]!;
        const tid = topIds[pos]!;
        topScores[pos] = topScores[smallest]!;
        topIds[pos] = topIds[smallest]!;
        topScores[smallest] = ts;
        topIds[smallest] = tid;
        pos = smallest;
      } else {
        break;
      }
    }
  }
  return size;
}

/** Synchronous exact top-k cosine scan over `[start, end)` on the main thread. */
function scanRangeSync(
  index: PackedVecIndex,
  q: Float32Array,
  start: number,
  end: number,
  k: number,
): VecCacheMatch[] {
  const count = end - start;
  const cap = Math.min(Math.floor(k), count);
  if (cap <= 0) return [];
  const topScores = new Float64Array(cap);
  const topIds = new Int32Array(cap);
  let heapSize = 0;

  const { vectors, rowids, dim } = index;
  const limit4 = dim - 3;

  for (let i = start; i < end; i++) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const base = i * dim;
    let d = 0;
    for (; d < limit4; d += 4) {
      s0 += vectors[base + d]! * q[d]!;
      s1 += vectors[base + d + 1]! * q[d + 1]!;
      s2 += vectors[base + d + 2]! * q[d + 2]!;
      s3 += vectors[base + d + 3]! * q[d + 3]!;
    }
    let dot = s0 + s1 + s2 + s3;
    for (; d < dim; d++) dot += vectors[base + d]! * q[d]!;

    heapSize = pushHeapSync(topScores, topIds, cap, heapSize, dot, rowids[i]!);
  }

  const out: VecCacheMatch[] = new Array(heapSize);
  for (let i = 0; i < heapSize; i++) {
    out[i] = { rowid: topIds[i]!, distance: 1 - topScores[i]! };
  }
  out.sort((a, b) => a.distance - b.distance || a.rowid - b.rowid);
  return out;
}

/** Synchronous exact multi-query top-k cosine scan over `[start, end)`. */
function scanRangeBatchSync(
  index: PackedVecIndex,
  queries: readonly Float32Array[],
  start: number,
  end: number,
  k: number,
): VecCacheMatch[][] {
  if (queries.length === 0) return [];
  const count = end - start;
  const cap = Math.min(Math.floor(k), count);
  if (cap <= 0) return queries.map(() => []);
  const qCount = queries.length;
  const heaps = Array.from({ length: qCount }, () => ({
    scores: new Float64Array(cap),
    ids: new Int32Array(cap),
    size: 0,
  }));

  const { vectors, rowids, dim } = index;
  const limit4 = dim - 3;

  for (let i = start; i < end; i++) {
    const base = i * dim;
    const id = rowids[i]!;
    for (let qi = 0; qi < qCount; qi++) {
      const q = queries[qi]!;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      let d = 0;
      for (; d < limit4; d += 4) {
        s0 += vectors[base + d]! * q[d]!;
        s1 += vectors[base + d + 1]! * q[d + 1]!;
        s2 += vectors[base + d + 2]! * q[d + 2]!;
        s3 += vectors[base + d + 3]! * q[d + 3]!;
      }
      let dot = s0 + s1 + s2 + s3;
      for (; d < dim; d++) dot += vectors[base + d]! * q[d]!;

      const h = heaps[qi]!;
      h.size = pushHeapSync(h.scores, h.ids, cap, h.size, dot, id);
    }
  }

  return heaps.map(h => {
    const out: VecCacheMatch[] = new Array(h.size);
    for (let i = 0; i < h.size; i++) {
      out[i] = { rowid: h.ids[i]!, distance: 1 - h.scores[i]! };
    }
    out.sort((a, b) => a.distance - b.distance || a.rowid - b.rowid);
    return out;
  });
}

function terminateIndexWorkers(index: PackedVecIndex): void {
  if (index.idleTimer) {
    clearTimeout(index.idleTimer);
    index.idleTimer = null;
  }
  const workers = index.workers;
  index.workers = [];
  for (const slot of workers) {
    void slot.worker.terminate();
  }
}

function disposeIndex(index: PackedVecIndex | null): void {
  if (!index) return;
  index.disposed = true;
  terminateIndexWorkers(index);
}

/** Discard externally stale matrices immediately; fall back until the observed
 * data version has stayed unchanged for a short interval across requests.
 * Every renewed commit restarts the interval, including during fallback.
 */
function deferExternalRebuild(state: DbVecCacheState, snapshot: VecCacheSnapshot): boolean {
  if (!state.externalWrite && (!state.index || state.index.snapshot.dataVersion === snapshot.dataVersion)) {
    return false;
  }
  const now = performance.now();
  if (!state.externalWrite || state.externalWrite.dataVersion !== snapshot.dataVersion) {
    state.externalWrite = { dataVersion: snapshot.dataVersion, stableSince: now };
    disposeIndex(state.index);
    state.index = null;
    return true;
  }
  return now - state.externalWrite.stableSince < EXTERNAL_WRITE_COOLDOWN_MS;
}

function scheduleWorkerIdleCleanup(index: PackedVecIndex): void {
  if (index.idleTimer) clearTimeout(index.idleTimer);
  if (index.disposed || index.workers.length === 0) return;
  index.idleTimer = setTimeout(() => {
    index.idleTimer = null;
    if (index.disposed || index.workers.every(w => !w.busy)) {
      terminateIndexWorkers(index);
    } else {
      scheduleWorkerIdleCleanup(index);
    }
  }, WORKER_IDLE_TIMEOUT_MS);
  index.idleTimer.unref();
}

/**
 * Build a PackedVecIndex inside the caller's active SQLite read transaction so
 * snapshot metadata, rowid mappings, and chunk blobs are read from one atomic
 * WAL commit. Streams vector_chunks00 via .iterate() directly into the final
 * SharedArrayBuffer to avoid doubling peak memory during pack.
 */
function buildPackedIndexInTx(
  db: Database,
  snapshot: VecCacheSnapshot,
  layout: Extract<ReturnType<typeof vecLayout>, { kind: "partitioned" }>,
  maxAllowedRows: number,
): PackedVecIndex | null {
  if (!layout.dimensions || layout.dimensions <= 0) return null;
  const dim = layout.dimensions;

  try {
    const mappings = db.prepare(`
      SELECT vr.id AS rowid, vr.collection_id AS collectionId, r.chunk_id AS chunkId, r.chunk_offset AS chunkOffset
      FROM ${VEC_ROWS_TABLE} vr
      JOIN ${layout.shadow.rowids} r ON r.rowid = vr.id
      ORDER BY vr.collection_id ASC, vr.id ASC
    `).all() as { rowid: number; collectionId: number; chunkId: number; chunkOffset: number }[];

    if (mappings.length === 0 || mappings.length > maxAllowedRows) return null;
    const vecRowidCount = (db.prepare(`SELECT COUNT(*) AS c FROM ${layout.shadow.rowids}`).get() as { c: number }).c;
    if (vecRowidCount !== mappings.length) return null;

    const count = mappings.length;
    const sab = new SharedArrayBuffer(count * dim * 4);
    const vectors = new Float32Array(sab);
    const rowidsSab = new SharedArrayBuffer(count * 4);
    const rowids = new Int32Array(rowidsSab);
    const partitions = new Map<number, PartitionRange>();
    const byChunkId = new Map<number, { packedIdx: number; chunkOffset: number }[]>();

    let currentCol = -1;
    let colStart = 0;
    for (let i = 0; i < count; i++) {
      const m = mappings[i]!;
      if (m.collectionId !== currentCol) {
        if (currentCol !== -1) partitions.set(currentCol, { start: colStart, end: i });
        currentCol = m.collectionId;
        colStart = i;
      }
      rowids[i] = m.rowid;
      let list = byChunkId.get(m.chunkId);
      if (!list) {
        list = [];
        byChunkId.set(m.chunkId, list);
      }
      list.push({ packedIdx: i, chunkOffset: m.chunkOffset });
    }
    if (currentCol !== -1) partitions.set(currentCol, { start: colStart, end: count });

    let packedCount = 0;
    const chunkStmt = db.prepare(`SELECT rowid AS chunkId, vectors FROM ${layout.shadow.vectorChunks}`);
    for (const chunk of chunkStmt.iterate() as IterableIterator<{ chunkId: number; vectors: Uint8Array }>) {
      const entries = byChunkId.get(chunk.chunkId);
      if (!entries) continue;

      const buf = chunk.vectors;
      if (buf.byteLength % 4 !== 0) return null;
      let src: Float32Array;
      if (buf.byteOffset % 4 === 0) {
        src = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
      } else {
        const copy = new Uint8Array(buf.byteLength);
        copy.set(buf);
        src = new Float32Array(copy.buffer);
      }

      for (const entry of entries) {
        const srcOff = entry.chunkOffset * dim;
        if (srcOff < 0 || srcOff + dim > src.length) return null;
        const dstOff = entry.packedIdx * dim;
        let normSq = 0;
        for (let d = 0; d < dim; d++) {
          const v = src[srcOff + d]!;
          normSq += v * v;
        }
        if (Number.isFinite(normSq) && normSq > 0) {
          const inv = 1 / Math.sqrt(normSq);
          for (let d = 0; d < dim; d++) {
            vectors[dstOff + d] = src[srcOff + d]! * inv;
          }
        } else if (!Number.isFinite(normSq)) {
          // Preserve non-finite marker so scan loops reject this corrupt row
          // rather than treating it as a valid zero vector.
          vectors[dstOff] = Number.NaN;
        }
        packedCount++;
      }
      byChunkId.delete(chunk.chunkId);
    }

    if (packedCount !== count) return null;

    return {
      snapshot,
      dim,
      count,
      sab,
      vectors,
      rowidsSab,
      rowids,
      partitions,
      workers: [],
      idleTimer: null,
      disposed: false,
    };
  } catch {
    return null;
  }
}

function ensureIndexWorkers(index: PackedVecIndex): WorkerSlot[] {
  if (index.disposed) return [];
  index.workers = index.workers.filter(slot => !slot.exited);
  if (index.workers.length > 0) return index.workers;
  const workerCount = Math.min(8, Math.max(2, Math.floor(availableParallelism() / 2)));
  try {
    for (let i = 0; i < workerCount; i++) {
      const worker = new Worker(SCAN_WORKER_SCRIPT, {
        eval: true,
        workerData: { sab: index.sab, rowidsSab: index.rowidsSab, dim: index.dim },
      });
      worker.unref();
      const slot: WorkerSlot = { worker, busy: false, exited: false };
      // Persistent listeners prevent unhandled 'error' crashes and evict any
      // idle worker that exits unexpectedly before a scan dispatches to it.
      worker.on("error", () => {});
      worker.once("exit", () => {
        slot.exited = true;
        const pos = index.workers.indexOf(slot);
        if (pos !== -1) index.workers.splice(pos, 1);
      });
      index.workers.push(slot);
    }
  } catch {
    terminateIndexWorkers(index);
  }
  return index.workers;
}

let nextRequestId = 1;

function sendWorkerRequest<T>(
  slot: WorkerSlot,
  payload: Record<string, unknown>,
  extract: (msg: Record<string, unknown>) => T,
): Promise<T> {
  if (slot.exited) {
    return Promise.reject(new Error("vec-cache worker exited before scan"));
  }
  const reqId = nextRequestId++;
  return new Promise<T>((resolve, reject) => {
    const cleanup = () => {
      slot.worker.off("message", onMessage);
      slot.worker.off("error", onError);
      slot.worker.off("exit", onExit);
    };
    const onMessage = (msg: Record<string, unknown>) => {
      if (msg.id !== reqId) return;
      cleanup();
      resolve(extract(msg));
    };
    const onError = (err: Error) => {
      cleanup();
      reject(err);
    };
    const onExit = (code: number) => {
      slot.exited = true;
      cleanup();
      reject(new Error(`vec-cache worker exited during scan (code=${code})`));
    };
    slot.worker.on("message", onMessage);
    slot.worker.on("error", onError);
    slot.worker.on("exit", onExit);
    try {
      slot.worker.postMessage({ ...payload, id: reqId });
    } catch (err) {
      cleanup();
      reject(err instanceof Error ? err : new Error(String(err)));
    }
  });
}

async function scanRangeParallel(
  index: PackedVecIndex,
  q: Float32Array,
  start: number,
  end: number,
  k: number,
): Promise<VecCacheMatch[]> {
  const total = end - start;
  if (total <= 0 || !Number.isFinite(k) || k <= 0) return [];
  if (index.disposed || total < WORKER_MIN_VECTORS) {
    return scanRangeSync(index, q, start, end, k);
  }

  const workers = ensureIndexWorkers(index);
  const idle = workers.filter(w => !w.busy && !w.exited);
  if (idle.length < 2) {
    return scanRangeSync(index, q, start, end, k);
  }

  const activeCount = Math.min(idle.length, Math.max(2, Math.floor(total / 2048)));
  const active = idle.slice(0, activeCount);
  for (const slot of active) slot.busy = true;

  let failed = false;
  try {
    const partials = await Promise.all(
      active.map((slot, idx) => {
        const sliceStart = start + Math.floor((idx * total) / activeCount);
        const sliceEnd = start + Math.floor(((idx + 1) * total) / activeCount);
        return sendWorkerRequest<VecCacheMatch[]>(
          slot,
          { query: q, start: sliceStart, end: sliceEnd, k },
          msg => (msg.matches as VecCacheMatch[] | undefined) ?? [],
        );
      })
    );
    const merged = partials.flat();
    merged.sort((a, b) => a.distance - b.distance || a.rowid - b.rowid);
    return merged.slice(0, k);
  } catch {
    failed = true;
    // Evict any dead/crashed workers immediately instead of leaving them idle in the pool.
    terminateIndexWorkers(index);
    return scanRangeSync(index, q, start, end, k);
  } finally {
    if (!failed) {
      for (const slot of active) slot.busy = false;
      scheduleWorkerIdleCleanup(index);
    }
  }
}

async function scanRangeBatchParallel(
  index: PackedVecIndex,
  queries: readonly Float32Array[],
  start: number,
  end: number,
  k: number,
): Promise<VecCacheMatch[][]> {
  if (queries.length === 0) return [];
  const total = end - start;
  if (total <= 0 || !Number.isFinite(k) || k <= 0) return queries.map(() => []);
  if (index.disposed || total < WORKER_MIN_VECTORS) {
    return scanRangeBatchSync(index, queries, start, end, k);
  }

  const workers = ensureIndexWorkers(index);
  const idle = workers.filter(w => !w.busy && !w.exited);
  if (idle.length < 2) {
    return scanRangeBatchSync(index, queries, start, end, k);
  }

  const activeCount = Math.min(idle.length, Math.max(2, Math.floor(total / 2048)));
  const active = idle.slice(0, activeCount);
  for (const slot of active) slot.busy = true;

  let failed = false;
  try {
    const partials = await Promise.all(
      active.map((slot, idx) => {
        const sliceStart = start + Math.floor((idx * total) / activeCount);
        const sliceEnd = start + Math.floor(((idx + 1) * total) / activeCount);
        return sendWorkerRequest<VecCacheMatch[][]>(
          slot,
          { queries, start: sliceStart, end: sliceEnd, k },
          msg => (msg.batchMatches as VecCacheMatch[][] | undefined) ?? [],
        );
      })
    );
    return queries.map((_, qi) => {
      const merged: VecCacheMatch[] = [];
      for (const workerPartials of partials) {
        const list = workerPartials[qi];
        if (list) merged.push(...list);
      }
      merged.sort((a, b) => a.distance - b.distance || a.rowid - b.rowid);
      return merged.slice(0, k);
    });
  } catch {
    failed = true;
    terminateIndexWorkers(index);
    return scanRangeBatchSync(index, queries, start, end, k);
  } finally {
    if (!failed) {
      for (const slot of active) slot.busy = false;
      scheduleWorkerIdleCleanup(index);
    }
  }
}

/**
 * Prepare a reusable exact vector scanner for `db`, or return `null` when
 * sqlite-vec should handle the scan directly (first query on a cold large DB,
 * below minimum threshold, dimension mismatch, memory cap exceeded, or
 * unsupported table layout).
 */
export function prepareCachedVecIndex(
  db: Database,
  embeddingDim: number,
  options?: { forceWarm?: boolean },
): {
  snapshot: VecCacheSnapshot;
  scan: (embedding: readonly number[], k: number, collectionId?: number) => Promise<VecCacheMatch[]>;
  scanBatch: (embeddings: readonly (readonly number[])[], k: number, collectionId?: number) => Promise<VecCacheMatch[][]>;
} | null {
  // Never publish or serve the process-global cache from inside a caller-owned
  // transaction: a nested savepoint sees uncommitted writes that would survive
  // in RAM if the outer transaction later rolls back.
  if (typeof SharedArrayBuffer === "undefined" || db.inTransaction) return null;
  const state = getState(db);
  state.queryCount++;

  // Fast O(1) validation path: reuse a matching packed index or a matching
  // structural skip decision (small/oversized/non-partitioned DB) without
  // scanning `vector_rows` or opening a transaction.
  const fastSnap = readVecSnapshot(db);
  const deferred = deferExternalRebuild(state, fastSnap);
  const maxBytes = resolveVecCacheMaxBytes(process.env.QMD_VEC_CACHE_MAX_BYTES);
  if (state.maxBytes !== maxBytes) {
    // Both a packed index and a remembered size rejection depend on this limit.
    invalidateVecCache(db);
    state.maxBytes = maxBytes;
  }
  if (deferred || maxBytes === 0) return null;
  let index: PackedVecIndex | null;
  if (state.index && snapshotsEqual(state.index.snapshot, fastSnap)) {
    index = state.index;
  } else if (state.skipSnapshot && snapshotsEqual(state.skipSnapshot, fastSnap)) {
    return null;
  } else {
    // Execute layout check, snapshot capture, bounded threshold checks, and
    // index pack inside one atomic SQLite read transaction so concurrent WAL
    // writes never tear reads.
    index = db.transaction((): PackedVecIndex | null => {
      const snapshot = readVecSnapshot(db);
      if (deferExternalRebuild(state, snapshot)) return null;
      state.externalWrite = null;
      if (state.index && snapshotsEqual(state.index.snapshot, snapshot)) {
        return state.index;
      }

      const layout = vecLayout(db);
      if (layout.kind !== "partitioned" || !layout.dimensions || layout.dimensions <= 0) {
        if (state.index) {
          disposeIndex(state.index);
          state.index = null;
        }
        state.skipSnapshot = snapshot;
        return null;
      }

      const dim = layout.dimensions;
      const maxAllowedRows = Math.floor(maxBytes / (dim * 4));
      if (maxAllowedRows < VEC_CACHE_MIN_VECTORS) {
        if (state.index) {
          disposeIndex(state.index);
          state.index = null;
        }
        state.skipSnapshot = snapshot;
        return null;
      }

      const hasRowAtOffset = (offset: number): boolean =>
        Boolean(db.prepare(`SELECT 1 FROM ${VEC_ROWS_TABLE} LIMIT 1 OFFSET ?`).get(offset));

      if (!hasRowAtOffset(VEC_CACHE_MIN_VECTORS - 1)) {
        // Drop any previously cached matrix and workers once deletions shrink
        // the table below threshold.
        if (state.index) {
          disposeIndex(state.index);
          state.index = null;
        }
        state.skipSnapshot = snapshot;
        return null;
      }

      if (hasRowAtOffset(maxAllowedRows)) {
        if (state.index) {
          disposeIndex(state.index);
          state.index = null;
        }
        state.skipSnapshot = snapshot;
        return null;
      }

      const maxRow = db.prepare(
        `SELECT COALESCE(MAX(id), 0) AS maxRowid FROM ${VEC_ROWS_TABLE}`
      ).get() as { maxRowid: number } | undefined;
      if ((maxRow?.maxRowid ?? 0) > 0x7fffffff) {
        if (state.index) {
          disposeIndex(state.index);
          state.index = null;
        }
        state.skipSnapshot = snapshot;
        return null;
      }

      if (dim !== embeddingDim) {
        // Dispose any stale index/workers from an earlier snapshot, but do not
        // cache skipSnapshot because dimension mismatch is caller-specific.
        if (state.index) {
          disposeIndex(state.index);
          state.index = null;
        }
        return null;
      }

      // Defer packing on the very first vector query of a cold connection for
      // large DBs so single-shot CLI `qmd vsearch` avoids one-time pack overhead.
      if (!state.index && !options?.forceWarm && state.queryCount < 2 && hasRowAtOffset(WORKER_MIN_VECTORS)) {
        return null;
      }

      // Release the stale index and its SharedArrayBuffer before allocating the
      // replacement matrix so rebuilds do not temporarily double peak RAM.
      if (state.index) {
        disposeIndex(state.index);
        state.index = null;
      }
      state.index = buildPackedIndexInTx(db, snapshot, layout, maxAllowedRows);
      if (!state.index) {
        state.skipSnapshot = snapshot;
        return null;
      }
      state.skipSnapshot = null;
      return state.index;
    })();
  }

  if (!index || index.dim !== embeddingDim) return null;

  return {
    snapshot: index.snapshot,
    scan: async (embedding, k, collectionId) => {
      const q = normalizeQuery(embedding);
      if (collectionId !== undefined) {
        const range = index.partitions.get(collectionId);
        if (!range) return [];
        return scanRangeParallel(index, q, range.start, range.end, k);
      }
      return scanRangeParallel(index, q, 0, index.count, k);
    },
    scanBatch: async (embeddings, k, collectionId) => {
      if (embeddings.length === 0) return [];
      const normalized = embeddings.map(normalizeQuery);
      if (collectionId !== undefined) {
        const range = index.partitions.get(collectionId);
        if (!range) return embeddings.map(() => []);
        return scanRangeBatchParallel(index, normalized, range.start, range.end, k);
      }
      return scanRangeBatchParallel(index, normalized, 0, index.count, k);
    },
  };
}

/** Drop the cached matrix and workers for `db` after same-connection vector mutations. */
export function invalidateVecCache(db: Database): void {
  const state = getState(db);
  state.generation = nextLocalGeneration++;
  state.skipSnapshot = null;
  disposeIndex(state.index);
  state.index = null;
}

/** Release any cached vector buffers and worker threads bound to `db`. */
export function releaseVecCache(db: Database): void {
  const state = cacheByDb.get(db);
  if (!state) return;
  // Advance local generation instead of deleting the WeakMap entry so live
  // handles never reset generation back to 0 (preventing ABA snapshot matches).
  state.generation = nextLocalGeneration++;
  state.queryCount = 0;
  state.externalWrite = null;
  state.skipSnapshot = null;
  disposeIndex(state.index);
  state.index = null;
}
