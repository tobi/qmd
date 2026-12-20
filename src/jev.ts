/** Remote reranking (TypeSafe System One, custom /v1/decisions endpoints, OpenAI Decisions, Cohere/Jina-style /v1/rerank). */
import { createHash } from "node:crypto";
import type { RerankDocument, RerankResult } from "./llm.js";
import { postModelJson } from "./remote-http.js";

export const JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone";
const INSTRUCTIONS = "Does the document contain information that answers or directly addresses the search query?";
const CHOICE_INSTRUCTIONS = "Which document best answers or directly addresses the search query?";
const CRITERIA_TRUE = "Contains information that answers or directly addresses the search query.";
const CRITERIA_FALSE = "Unrelated or only superficial keyword overlap without answering the query.";
const MAX_INPUT_BYTES = 2 * 1024 * 1024;
const BATCH_MAX_DOCS = 30;

export type DecisionRerankStyle = "pair" | "batch" | "choice";
export type DecisionRerankApi = "system-one" | "openai-decisions" | "rerank";
export type RerankScoreScale = "probability" | "logit";

export type JevRerankOptions = {
  revision?: string;
  /** Environment variable NAME, never a credential value. Default: TYPESAFE_API_KEY for typesafe:, keyless for http[s]. */
  apiKeyEnv?: string;
  /** Request shape: pair (per-doc yes/no), batch (up to 30 docs in one forward pass), or choice (single multi-choice). */
  style?: DecisionRerankStyle;
  /** Wire protocol: system-one (noul/choice map; default) or openai-decisions (predicate/choice array). */
  api?: DecisionRerankApi;
  /**
   * api "rerank" only: what `relevance_score` means. "probability" (default, Cohere/Jina) is already in 0..1;
   * "logit" (llama.cpp rerankers such as bge-reranker) is raw and is mapped through the logistic function.
   */
  scoreScale?: RerankScoreScale;
};

export function isJevModel(uri: string): boolean {
  return uri.startsWith("typesafe:") || /^https?:/i.test(uri);
}

/** Alias for readability when handling external http[s] decision-model rerank URIs. */
export const isRemoteRerankModel = isJevModel;

function validIdentity(value: unknown): value is string {
  return typeof value === "string" && !!value.trim() && value.length <= 256
    && value.isWellFormed() && !/[\x00-\x1f\x7f-\x9f]/.test(value);
}

export type ParsedDecisionModel = Readonly<{
  endpoint: string;
  modelId: string;
  isTypeSafe: boolean;
}>;

export function parseDecisionModelUri(uri: string, api?: DecisionRerankApi): ParsedDecisionModel {
  if (typeof uri !== "string") {
    throw new Error("Invalid TypeSafe rerank model (expected typesafe:model or http[s]://endpoint#model)");
  }
  if (uri.startsWith("typesafe:")) {
    const modelId = uri.slice(9);
    if (!validIdentity(modelId)) {
      throw new Error("Invalid TypeSafe rerank model (expected typesafe:model)");
    }
    return Object.freeze({ endpoint: JEV_ENDPOINT, modelId, isTypeSafe: true });
  }
  try {
    if (!/^https?:\/\//i.test(uri) || uri.length > 4096 || /[\s\x00-\x1f\x7f-\x9f\\]/.test(uri) || /%(?:0[0-9a-f]|1[0-9a-f]|7f)/i.test(uri)) {
      throw new Error();
    }
    if (uri.slice(uri.indexOf("://") + 3).split(/[/?#]/, 1)[0]!.includes("@")) throw new Error();
    const url = new URL(uri);
    if (!url.hostname || url.username || url.password || url.search || uri.includes("?")) throw new Error();
    const modelId = decodeURIComponent(url.hash.slice(1));
    if (!validIdentity(modelId)) throw new Error();
    url.hash = "";
    const rawHref = url.href.replace(/\/+$/, "");
    // Accept either a full route (/v1/decisions, /v1/systemone, /decision, /v1/rerank) or an API base (/v1 -> /v1/decisions,
    // or /v1/rerank for api "rerank").
    const path = url.pathname.replace(/\/+$/, "");
    const endpoint = api === "rerank"
      ? (/\/rerank$/i.test(path) ? rawHref : `${rawHref}/rerank`)
      : /\/(?:decisions|systemone|decision|run)$/i.test(path) ? rawHref : `${rawHref}/decisions`;
    return Object.freeze({ endpoint, modelId, isTypeSafe: false });
  } catch {
    throw new Error("Invalid remote rerank URI (expected typesafe:model or http[s]://endpoint#model without credentials or query)");
  }
}

export function parseJevModel(uri: string): string {
  return parseDecisionModelUri(uri).modelId;
}

const VALID_STYLES = new Set<string>(["pair", "batch", "choice"]);
const VALID_APIS = new Set<string>(["system-one", "openai-decisions", "rerank"]);
const VALID_SCALES = new Set<string>(["probability", "logit"]);

export function copyJevRerankOptions(options: JevRerankOptions): Readonly<JevRerankOptions> {
  if (!options || typeof options !== "object" || Array.isArray(options)
    || Object.keys(options).some(key => !["revision", "apiKeyEnv", "style", "api", "scoreScale"].includes(key))
    || (options.revision !== undefined && !validIdentity(options.revision))
    || (options.apiKeyEnv !== undefined && (typeof options.apiKeyEnv !== "string" || !/^[A-Za-z_][A-Za-z0-9_]{0,127}$/.test(options.apiKeyEnv)))
    || (options.style !== undefined && (typeof options.style !== "string" || !VALID_STYLES.has(options.style)))
    || (options.api !== undefined && (typeof options.api !== "string" || !VALID_APIS.has(options.api)))
    || (options.scoreScale !== undefined && (typeof options.scoreScale !== "string" || !VALID_SCALES.has(options.scoreScale)
      || options.api !== "rerank"))) {
    throw new Error("Invalid TypeSafe rerank options");
  }
  return Object.freeze({
    revision: options.revision,
    apiKeyEnv: options.apiKeyEnv,
    ...(options.style !== undefined ? { style: options.style } : {}),
    ...(options.api !== undefined ? { api: options.api } : {}),
    ...(options.scoreScale !== undefined ? { scoreScale: options.scoreScale } : {}),
  });
}

function inputString(value: unknown, maxBytes: number, allowEmpty = false): value is string {
  return typeof value === "string" && (allowEmpty || value.length > 0)
    && value.isWellFormed() && Buffer.byteLength(value, "utf8") <= maxBytes;
}

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function validProb(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1;
}

function docKey(index: number): string {
  return `D${String(index).padStart(2, "0")}`;
}

function extractAnswer(body: Record<string, unknown>, id: string): Record<string, unknown> | undefined {
  const answers = body.answers;
  if (record(answers)) {
    const entry = answers[id];
    return record(entry) ? entry : undefined;
  }
  if (Array.isArray(answers)) {
    const entry = answers.find(item => record(item) && item.name === id);
    return record(entry) ? entry : undefined;
  }
  return undefined;
}

/** Cohere/Jina-style response: { results: [{ index, relevance_score }] }, one entry per document. */
function extractRerankScores(body: unknown, count: number, scale: RerankScoreScale): number[] {
  if (!record(body) || !Array.isArray(body.results) || body.results.length !== count) {
    throw new Error("Invalid TypeSafe rerank response");
  }
  const scores = new Array<number>(count);
  const seen = new Set<number>();
  for (const item of body.results) {
    const raw = record(item) ? item.relevance_score : undefined;
    if (!record(item) || !Number.isInteger(item.index) || (item.index as number) < 0 || (item.index as number) >= count
      || seen.has(item.index as number) || typeof raw !== "number" || !Number.isFinite(raw)) {
      throw new Error("Invalid TypeSafe rerank response");
    }
    const score = scale === "logit" ? 1 / (1 + Math.exp(-raw)) : raw;
    if (!validProb(score)) throw new Error("Invalid TypeSafe rerank response");
    seen.add(item.index as number);
    scores[item.index as number] = score;
  }
  return scores;
}

function extractBoolProb(body: unknown, model: string, id: string, api: DecisionRerankApi): number {
  if (!record(body) || (body.model !== undefined && body.model !== model)) {
    throw new Error("Invalid TypeSafe rerank response");
  }
  const ans = extractAnswer(body, id);
  if (!ans || ans.type === "refusal") throw new Error("Invalid TypeSafe rerank response");
  const score = api === "openai-decisions" ? (ans.probability ?? ans.noul) : (ans.noul ?? ans.probability);
  if (!validProb(score)) throw new Error("Invalid TypeSafe rerank response");
  return score;
}

function extractChoiceProbs(body: unknown, model: string, keys: readonly string[]): number[] {
  if (!record(body) || (body.model !== undefined && body.model !== model)) {
    throw new Error("Invalid TypeSafe rerank response");
  }
  const ans = extractAnswer(body, "best");
  if (!ans || ans.type === "refusal") throw new Error("Invalid TypeSafe rerank response");
  const rawProbs = ans.probabilities;
  const probMap = new Map<string, number>();
  if (record(rawProbs)) {
    for (const [k, v] of Object.entries(rawProbs)) {
      if (validProb(v)) probMap.set(k, v);
    }
  } else if (Array.isArray(rawProbs)) {
    for (const item of rawProbs) {
      if (record(item) && typeof item.value === "string" && validProb(item.probability)) {
        probMap.set(item.value, item.probability);
      }
    }
  } else {
    throw new Error("Invalid TypeSafe rerank response");
  }
  return keys.map(k => {
    const score = probMap.get(k);
    if (score === undefined) throw new Error("Invalid TypeSafe rerank response");
    return score;
  });
}

export class JevReranker {
  private readonly target: ParsedDecisionModel;
  private readonly model: string;
  private readonly style: DecisionRerankStyle;
  private readonly api: DecisionRerankApi;
  private readonly apiKeyEnv: string | undefined;
  private readonly options: Readonly<JevRerankOptions>;
  readonly modelName: string;

  constructor(uri: string, options: JevRerankOptions = {}) {
    this.options = copyJevRerankOptions(options);
    this.target = parseDecisionModelUri(uri, this.options.api);
    this.model = this.target.modelId;
    this.style = this.options.style ?? (this.target.isTypeSafe ? "pair" : "batch");
    this.api = this.options.api ?? "system-one";
    this.apiKeyEnv = this.options.apiKeyEnv ?? (this.target.isTypeSafe ? "TYPESAFE_API_KEY" : undefined);

    // Keep exact legacy cache identity hash for default typesafe: pair/system-one.
    const isLegacyTypeSafe = this.target.isTypeSafe && this.style === "pair" && this.api === "system-one";
    const identity = this.api === "rerank"
      ? JSON.stringify([this.target.endpoint, this.model, this.options.revision ?? "", "rerank", this.options.scoreScale ?? "probability"])
      : isLegacyTypeSafe
      ? JSON.stringify([JEV_ENDPOINT, this.model, this.options.revision ?? "", "independent-document-noul/v1", INSTRUCTIONS])
      : JSON.stringify([this.target.endpoint, this.model, this.options.revision ?? "", this.api, this.style, INSTRUCTIONS]);
    const prefix = this.target.isTypeSafe ? "remote-typesafe" : "remote-decision";
    this.modelName = `${prefix}:${createHash("sha256").update(identity).digest("hex")}`;
  }

  private buildPairPayload(query: string, doc: { text: string; title?: string }): unknown {
    const state = doc.title
      ? { query, document_title: doc.title, document: doc.text }
      : { query, document: doc.text };
    if (this.api === "openai-decisions") {
      return {
        model: this.model,
        input: JSON.stringify(state),
        questions: [{
          type: "predicate",
          name: "relevant",
          instructions: `${INSTRUCTIONS}\n\nTrue means: ${CRITERIA_TRUE}\nFalse means: ${CRITERIA_FALSE}`,
        }],
      };
    }
    return {
      model: this.model,
      state,
      questions: { relevant: { type: "noul", instructions: INSTRUCTIONS } },
    };
  }

  private buildBatchPayload(query: string, chunk: readonly { text: string; title?: string }[]): { payload: unknown; keys: string[] } {
    const keys = chunk.map((_, idx) => docKey(idx));
    const documents = Object.fromEntries(
      chunk.map((doc, idx) => [keys[idx]!, doc.title ? { title: doc.title, text: doc.text } : { text: doc.text }]),
    );
    const state = { query, documents };
    if (this.api === "openai-decisions") {
      return {
        keys,
        payload: {
          model: this.model,
          input: JSON.stringify(state),
          questions: keys.map(key => ({
            type: "predicate",
            name: key,
            instructions: `Is document ${key} relevant to the query?\n\nTrue means: ${CRITERIA_TRUE}\nFalse means: ${CRITERIA_FALSE}`,
          })),
        },
      };
    }
    return {
      keys,
      payload: {
        model: this.model,
        state,
        questions: Object.fromEntries(
          keys.map(key => [
            key,
            {
              type: "noul",
              instructions: `Is document ${key} relevant to the query?`,
              criteria: { true: CRITERIA_TRUE, false: CRITERIA_FALSE },
            },
          ]),
        ),
      },
    };
  }

  private buildChoicePayload(query: string, docs: readonly { text: string; title?: string }[]): { payload: unknown; keys: string[] } {
    // Preserve first-stage candidate order (never shuffle; see Gruber 2611.35121).
    const keys = docs.map((_, idx) => docKey(idx));
    const documents = Object.fromEntries(
      docs.map((doc, idx) => [keys[idx]!, doc.title ? { title: doc.title, text: doc.text } : { text: doc.text }]),
    );
    const state = { query, documents };
    if (this.api === "openai-decisions") {
      return {
        keys,
        payload: {
          model: this.model,
          input: JSON.stringify(state),
          questions: [{
            type: "choice",
            name: "best",
            instructions: CHOICE_INSTRUCTIONS,
            choices: keys.map(key => ({ value: key })),
          }],
        },
      };
    }
    return {
      keys,
      payload: {
        model: this.model,
        state,
        questions: {
          best: {
            type: "choice",
            instructions: CHOICE_INSTRUCTIONS,
            criteria: Object.fromEntries(keys.map(key => [key, `Document ${key}`])),
          },
        },
      },
    };
  }

  async rerank(query: string, documents: RerankDocument[], callerSignal?: AbortSignal): Promise<RerankResult> {
    callerSignal?.throwIfAborted();
    if (!inputString(query, 64 * 1024) || !Array.isArray(documents)) {
      throw new Error("Invalid TypeSafe rerank inputs");
    }
    if (documents.length > 64) {
      throw new Error("TypeSafe rerank limit is 64 documents per call; reduce candidateLimit (CLI -C)");
    }
    // Snapshot every field and validate the entire call before any await/auth.
    const docs = documents.map(doc => {
      if (!doc) throw new Error("Invalid TypeSafe rerank inputs");
      const { file, text, title } = doc;
      if (!inputString(file, 4096) || !inputString(text, MAX_INPUT_BYTES)
        || (title !== undefined && !inputString(title, 8192, true))) throw new Error("Invalid TypeSafe rerank inputs");
      return { file, text, title };
    });
    if (docs.length === 0) return { model: this.modelName, results: [] };

    const controller = new AbortController();
    const signal = callerSignal ? AbortSignal.any([callerSignal, controller.signal]) : controller.signal;
    const timer = setTimeout(() => controller.abort(), 30_000);
    timer.unref();

    try {
      let scores: number[];
      if (this.api === "rerank") {
        // One request for all documents: the endpoint scores each document independently of the others.
        const payload = {
          model: this.model,
          query,
          documents: docs.map(doc => doc.title ? `${doc.title}\n${doc.text}` : doc.text),
          top_n: docs.length,
        };
        if (Buffer.byteLength(JSON.stringify(payload), "utf8") > MAX_INPUT_BYTES) {
          throw new Error("TypeSafe rerank inputs exceed byte limit");
        }
        const body = await postModelJson(this.target.endpoint, payload, this.apiKeyEnv, signal);
        signal.throwIfAborted();
        scores = extractRerankScores(body, docs.length, this.options.scoreScale ?? "probability");
      } else if (this.style === "choice") {
        if (docs.length === 1) {
          scores = [1];
        } else {
          const { payload, keys } = this.buildChoicePayload(query, docs);
          if (Buffer.byteLength(JSON.stringify(payload), "utf8") > MAX_INPUT_BYTES) {
            throw new Error("TypeSafe rerank inputs exceed byte limit");
          }
          const body = await postModelJson(this.target.endpoint, payload, this.apiKeyEnv, signal);
          signal.throwIfAborted();
          scores = extractChoiceProbs(body, this.model, keys);
        }
      } else if (this.style === "batch") {
        // Chunk up to BATCH_MAX_DOCS (30) and within MAX_INPUT_BYTES; absolute noul probabilities stay comparable across chunks.
        const chunks: Array<{ start: number; payload: unknown; keys: string[] }> = [];
        let cursor = 0;
        let totalBytes = 0;
        while (cursor < docs.length) {
          let end = Math.min(cursor + BATCH_MAX_DOCS, docs.length);
          let built = this.buildBatchPayload(query, docs.slice(cursor, end));
          let size = Buffer.byteLength(JSON.stringify(built.payload), "utf8");
          while (size > MAX_INPUT_BYTES && end - cursor > 1) {
            end = cursor + Math.max(1, Math.floor((end - cursor) / 2));
            built = this.buildBatchPayload(query, docs.slice(cursor, end));
            size = Buffer.byteLength(JSON.stringify(built.payload), "utf8");
          }
          if (size > MAX_INPUT_BYTES) throw new Error("TypeSafe rerank inputs exceed byte limit");
          totalBytes += size;
          if (totalBytes > MAX_INPUT_BYTES) throw new Error("TypeSafe rerank inputs exceed byte limit");
          chunks.push({ start: cursor, ...built });
          cursor = end;
        }
        scores = new Array(docs.length);
        let nextChunk = 0;
        let failure: Error | undefined;
        const worker = async () => {
          try {
            while (nextChunk < chunks.length) {
              signal.throwIfAborted();
              const chunk = chunks[nextChunk++]!;
              const body = await postModelJson(this.target.endpoint, chunk.payload, this.apiKeyEnv, signal);
              signal.throwIfAborted();
              for (let i = 0; i < chunk.keys.length; i++) {
                scores[chunk.start + i] = extractBoolProb(body, this.model, chunk.keys[i]!, this.api);
              }
            }
          } catch (error) {
            if (!failure) {
              failure = signal.aborted ? new Error("TypeSafe rerank aborted")
                : error instanceof Error ? error : new Error("TypeSafe rerank failed");
            }
            controller.abort();
          }
        };
        await Promise.all(Array.from({ length: Math.min(2, chunks.length) }, worker));
        if (failure) throw failure;
        if (signal.aborted) throw new Error("TypeSafe rerank aborted");
      } else {
        // pair: independent per-document evaluation, bounded 2-worker queue.
        const requests = docs.map(doc => this.buildPairPayload(query, doc));
        let bytes = 0;
        for (const request of requests) {
          bytes += Buffer.byteLength(JSON.stringify(request), "utf8");
          if (bytes > MAX_INPUT_BYTES) throw new Error("TypeSafe rerank inputs exceed byte limit");
        }
        scores = new Array(docs.length);
        let next = 0;
        let failure: Error | undefined;
        const worker = async () => {
          try {
            while (next < docs.length) {
              signal.throwIfAborted();
              const index = next++;
              const body = await postModelJson(this.target.endpoint, requests[index], this.apiKeyEnv, signal);
              signal.throwIfAborted();
              scores[index] = extractBoolProb(body, this.model, "relevant", this.api);
            }
          } catch (error) {
            if (!failure) {
              failure = signal.aborted ? new Error("TypeSafe rerank aborted")
                : error instanceof Error ? error : new Error("TypeSafe rerank failed");
            }
            controller.abort();
          }
        };
        await Promise.all(Array.from({ length: Math.min(2, docs.length) }, worker));
        if (failure) throw failure;
        if (signal.aborted) throw new Error("TypeSafe rerank aborted");
      }

      return {
        model: this.modelName,
        results: docs.map((doc, index) => ({ file: doc.file, index, score: scores[index]! }))
          .sort((a, b) => b.score - a.score || a.index - b.index),
      };
    } catch (error) {
      if (callerSignal?.aborted) throw new Error("TypeSafe rerank aborted");
      throw error;
    } finally {
      clearTimeout(timer);
      controller.abort();
    }
  }
}
