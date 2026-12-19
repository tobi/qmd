import { afterEach, beforeEach, describe, expect, test } from "vitest";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  createStore,
  fuseRerankRanks,
  hybridQuery,
  RERANK_FUSION_K,
  structuredSearch,
  type Store,
} from "../src/store.js";

describe("fuseRerankRanks", () => {
  test("is strictly monotonic in rrfRank across old weight band boundaries", () => {
    const files = Array.from({ length: 15 }, (_, i) => `qmd://docs/d${i + 1}.md`);
    const rrfRankMap = new Map(files.map((f, i) => [f, i + 1]));

    // Every candidate gets the same rerank score (mirrors high-bias distributions
    // where the old 0.75/0.60/0.40 blend let RRF #11+ overtake RRF #4-10).
    const uniformRerank = files.map(file => ({ file, score: 0.96 }));
    const fusion = fuseRerankRanks(uniformRerank, rrfRankMap, 40);

    for (let i = 0; i < files.length - 1; i++) {
      const curr = fusion.get(files[i]!)!;
      const next = fusion.get(files[i + 1]!)!;
      expect(curr.score).toBeGreaterThan(next.score);
      expect(curr.rrfRank).toBe(i + 1);
      expect(curr.rerankRank).toBe(i + 1);
    }

    // Even when RRF #11 scores slightly lower on rerank than RRF #4, #4 stays ahead
    const boundaryRerank = files.map((file, i) => ({
      file,
      score: i === 3 ? 0.96 : i === 10 ? 0.95 : 0.1,
    }));
    const boundaryFusion = fuseRerankRanks(boundaryRerank, rrfRankMap, 40);
    expect(boundaryFusion.get(files[3]!)!.score).toBeGreaterThan(
      boundaryFusion.get(files[10]!)!.score,
    );
  });

  test("is strictly monotonic in rerankRank when rrfRank is held fixed", () => {
    const files = ["qmd://docs/a.md", "qmd://docs/b.md", "qmd://docs/c.md"];
    const rrfRankMap = new Map(files.map((f, i) => [f, i + 1]));

    // Best reranker rank (a=1 vs b=2 vs c=3) matches higher fusion score
    const fusion = fuseRerankRanks(
      [
        { file: "qmd://docs/c.md", score: 0.2 },
        { file: "qmd://docs/a.md", score: 0.9 },
        { file: "qmd://docs/b.md", score: 0.5 },
      ],
      rrfRankMap,
      40,
    );
    expect(fusion.get("qmd://docs/a.md")!.score).toBeGreaterThan(
      fusion.get("qmd://docs/b.md")!.score,
    );
    expect(fusion.get("qmd://docs/b.md")!.score).toBeGreaterThan(
      fusion.get("qmd://docs/c.md")!.score,
    );
  });

  test("is invariant to reranker score calibration when relative order is unchanged", () => {
    const files = [
      "qmd://docs/d1.md",
      "qmd://docs/d2.md",
      "qmd://docs/d3.md",
      "qmd://docs/d4.md",
    ];
    const rrfRankMap = new Map(files.map((f, i) => [f, i + 1]));

    const highBias = fuseRerankRanks(
      [
        { file: files[0]!, score: 0.962 },
        { file: files[1]!, score: 0.991 },
        { file: files[2]!, score: 0.955 },
        { file: files[3]!, score: 0.978 },
      ],
      rrfRankMap,
      40,
    );
    const lowSpread = fuseRerankRanks(
      [
        { file: files[0]!, score: 0.02 },
        { file: files[1]!, score: 0.05 },
        { file: files[2]!, score: 0.01 },
        { file: files[3]!, score: 0.04 },
      ],
      rrfRankMap,
      40,
    );
    const wideSpread = fuseRerankRanks(
      [
        { file: files[0]!, score: 0.35 },
        { file: files[1]!, score: 0.99 },
        { file: files[2]!, score: 0.01 },
        { file: files[3]!, score: 0.72 },
      ],
      rrfRankMap,
      40,
    );

    for (const file of files) {
      expect(highBias.get(file)).toEqual(lowSpread.get(file));
      expect(highBias.get(file)).toEqual(wideSpread.get(file));
    }
  });

  test("normalizes #1+#1 to 1.0, breaks equal-score ties by rrfRank, and handles edge cases", () => {
    const rrfRankMap = new Map([
      ["qmd://docs/first.md", 1],
      ["qmd://docs/second.md", 2],
      ["qmd://docs/third.md", 3],
    ]);

    const fusion = fuseRerankRanks(
      [
        { file: "qmd://docs/third.md", score: 0.5 },
        { file: "qmd://docs/first.md", score: 0.9 },
        { file: "qmd://docs/second.md", score: 0.5 },
        { file: "qmd://docs/missing.md", score: 0.1 },
      ],
      rrfRankMap,
      40,
    );

    const first = fusion.get("qmd://docs/first.md")!;
    expect(first.rrfRank).toBe(1);
    expect(first.rerankRank).toBe(1);
    expect(first.positionScore).toBeCloseTo(1 / (RERANK_FUSION_K + 1), 12);
    expect(first.score).toBe(1);

    // second.md and third.md have equal rerankScore=0.5, so second.md (rrf#2) gets rerank#2
    expect(fusion.get("qmd://docs/second.md")!.rerankRank).toBe(2);
    expect(fusion.get("qmd://docs/third.md")!.rerankRank).toBe(3);

    // Unknown file falls back to candidateLimit
    expect(fusion.get("qmd://docs/missing.md")!.rrfRank).toBe(40);
    expect(fusion.get("qmd://docs/missing.md")!.rerankRank).toBe(4);

    expect(fuseRerankRanks([], rrfRankMap, 40).size).toBe(0);
  });
});

describe("hybridQuery and structuredSearch rank fusion integration", () => {
  let testDir: string;
  let store: Store;
  const origConfigDir = process.env.QMD_CONFIG_DIR;

  beforeEach(async () => {
    testDir = await mkdtemp(join(tmpdir(), "qmd-rank-fusion-"));
    process.env.QMD_CONFIG_DIR = await mkdtemp(join(testDir, "config-"));
    store = createStore(join(testDir, "index.sqlite"));

    const now = new Date().toISOString();
    // Create 12 docs with strictly decreasing BM25 relevance to "rankfusiontoken"
    for (let i = 1; i <= 12; i++) {
      const name = `doc${String(i).padStart(2, "0")}.md`;
      const repeatCount = 13 - i;
      const tokens = Array.from({ length: repeatCount }, () => "rankfusiontoken").join(" ");
      const filler = Array.from({ length: i * 4 }, () => "unrelated").join(" ");
      const body = `# Doc ${i}\n\n${tokens} ${filler}\n`;
      const hash = `hash-${name}`;
      store.insertContent(hash, body, now);
      store.insertDocument("docs", name, `Doc ${i}`, hash, now, now);
    }

    store.expandQuery = async () => [];
  });

  afterEach(async () => {
    store.close();
    if (origConfigDir === undefined) delete process.env.QMD_CONFIG_DIR;
    else process.env.QMD_CONFIG_DIR = origConfigDir;
    await rm(testDir, { recursive: true, force: true });
  });

  test("prevents RRF #11+ from overtaking RRF #4-10 under compressed high rerank scores", async () => {
    // RRF #4 gets 0.96, RRF #11 gets 0.97; under old 0.60/0.40 blend #11 beat #4
    // (0.4*1/11 + 0.6*0.97 = 0.618 vs 0.6*1/4 + 0.4*0.96 = 0.534).
    // With rank fusion, #4 is (rrf#4, rerank#2) and #11 is (rrf#11, rerank#1),
    // so #4 strictly wins: 1/64 + 1/62 > 1/71 + 1/61.
    store.rerank = async (_query, documents) =>
      documents.map(doc => {
        if (doc.file.endsWith("/doc04.md")) return { file: doc.file, score: 0.96 };
        if (doc.file.endsWith("/doc11.md")) return { file: doc.file, score: 0.97 };
        return { file: doc.file, score: 0.1 };
      });

    const hybridResults = await hybridQuery(store, "rankfusiontoken", {
      limit: 12,
      explain: true,
    });
    const structuredResults = await structuredSearch(
      store,
      [{ type: "lex", query: "rankfusiontoken" }],
      { limit: 12, explain: true },
    );

    for (const results of [hybridResults, structuredResults]) {
      expect(results.map(r => r.displayPath)).toEqual(hybridResults.map(r => r.displayPath));
      const idx4 = results.findIndex(r => r.displayPath === "docs/doc04.md");
      const idx11 = results.findIndex(r => r.displayPath === "docs/doc11.md");
      expect(idx4).toBeGreaterThanOrEqual(0);
      expect(idx11).toBeGreaterThan(idx4);

      const doc4 = results[idx4]!;
      const doc11 = results[idx11]!;
      expect(doc4.explain?.rrf.rank).toBe(4);
      expect(doc4.explain?.rerankRank).toBe(2);
      expect(doc11.explain?.rrf.rank).toBe(11);
      expect(doc11.explain?.rerankRank).toBe(1);
      expect(doc4.explain?.rrf.positionScore).toBeCloseTo(1 / (RERANK_FUSION_K + 4), 12);
      expect(doc4.explain?.blendedScore).toBe(doc4.score);
      expect("weight" in doc4.explain!.rrf).toBe(false);
    }
  });

  test("breaks symmetric rank-fusion ties in favor of RRF rank", async () => {
    // doc01 is (rrf#1, rerank#2) and doc02 is (rrf#2, rerank#1): identical sum,
    // so doc01 (rrf#1) must stay ranked #1 ahead of doc02 (rrf#2).
    store.rerank = async (_query, documents) =>
      documents.map(doc => {
        if (doc.file.endsWith("/doc01.md")) return { file: doc.file, score: 0.8 };
        if (doc.file.endsWith("/doc02.md")) return { file: doc.file, score: 0.9 };
        return { file: doc.file, score: 0.1 };
      });

    const results = await hybridQuery(store, "rankfusiontoken", {
      limit: 5,
      explain: true,
    });
    expect(results[0]!.displayPath).toBe("docs/doc01.md");
    expect(results[1]!.displayPath).toBe("docs/doc02.md");
    expect(results[0]!.score).toBeCloseTo(results[1]!.score, 12);
  });

  test("preserves 1/rrfRank scoring and rerankRank=0 when skipRerank is true", async () => {
    const hybridResults = await hybridQuery(store, "rankfusiontoken", {
      limit: 5,
      skipRerank: true,
      explain: true,
    });
    const structuredResults = await structuredSearch(
      store,
      [{ type: "lex", query: "rankfusiontoken" }],
      { limit: 5, skipRerank: true, explain: true },
    );

    for (const results of [hybridResults, structuredResults]) {
      expect(results).toHaveLength(5);
      results.forEach((row, idx) => {
        const rank = idx + 1;
        expect(row.score).toBeCloseTo(1 / rank, 12);
        expect(row.explain?.rrf.rank).toBe(rank);
        expect(row.explain?.rrf.positionScore).toBeCloseTo(1 / rank, 12);
        expect(row.explain?.rerankRank).toBe(0);
        expect(row.explain?.rerankScore).toBe(0);
        expect(row.explain?.blendedScore).toBeCloseTo(1 / rank, 12);
        expect("weight" in row.explain!.rrf).toBe(false);
      });
    }
  });
});
