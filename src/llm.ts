/**
 * llm.ts - LLM abstraction layer for QMD using node-llama-cpp
 *
 * Provides embeddings, text generation, and reranking using local GGUF models.
 */

import type {
  Llama,
  LlamaModel,
  LlamaEmbeddingContext,
  Token as LlamaToken,
} from "node-llama-cpp";
import { RemoteQMD } from "./remote-qmd.js";

type StdoutChunk = string | Uint8Array;
type WriteCallback = (err?: Error | null) => void;

type NodeLlamaCppModule = {
  getLlama: (options: Record<string, unknown>) => Promise<Llama>;
  getLlamaGpuTypes?: (include?: "supported" | "allValid") => Promise<LlamaGpuMode[]>;
  resolveModelFile: (
    model: string,
    optionsOrDirectory?: string | { directory?: string; cli?: boolean },
  ) => Promise<string>;
  LlamaChatSession: new (options: { contextSequence: unknown }) => {
    prompt: (prompt: string, options?: Record<string, unknown>) => Promise<string>;
  };
  LlamaLogLevel: { error: unknown };
};

let nodeLlamaCppImport: Promise<NodeLlamaCppModule> | null = null;
async function loadNodeLlamaCpp(): Promise<NodeLlamaCppModule> {
  nodeLlamaCppImport ??= withNativeStdoutRedirectedToStderr(
    () => import("node-llama-cpp") as Promise<NodeLlamaCppModule>
  );
  return nodeLlamaCppImport;
}

export function setNodeLlamaCppModuleForTest(module: NodeLlamaCppModule | null): void {
  nodeLlamaCppImport = module ? Promise.resolve(module) : null;
  failedGpuInitModes.clear();
  noGpuAccelerationWarningShown = false;
  cpuForcedPrebuiltFallbackWarningShown = false;
  llamaDirWritableOverride = undefined;
}

type StdoutWrite = typeof process.stdout.write;
let nativeStdoutRedirectDepth = 0;
let originalStdoutWrite: StdoutWrite | null = null;

/**
 * Some node-llama-cpp native build/probe paths write library noise to stdout.
 * JSON APIs must reserve stdout for machine-readable payloads, so route that
 * noise to stderr while native llama initialization is in progress.
 */
export async function withNativeStdoutRedirectedToStderr<T>(fn: () => Promise<T>): Promise<T> {
  if (nativeStdoutRedirectDepth === 0) {
    originalStdoutWrite = process.stdout.write.bind(process.stdout) as StdoutWrite;
    process.stdout.write = ((chunk: StdoutChunk, encodingOrCallback?: BufferEncoding | WriteCallback, callback?: WriteCallback) => {
      if (typeof encodingOrCallback === "function") {
        return process.stderr.write(chunk, encodingOrCallback);
      }
      return process.stderr.write(chunk, encodingOrCallback, callback);
    }) as StdoutWrite;
  }
  nativeStdoutRedirectDepth++;
  try {
    return await fn();
  } finally {
    nativeStdoutRedirectDepth--;
    if (nativeStdoutRedirectDepth === 0 && originalStdoutWrite) {
      process.stdout.write = originalStdoutWrite;
      originalStdoutWrite = null;
    }
  }
}

import { homedir } from "os";
import { dirname, join } from "path";
import { accessSync, constants, existsSync, mkdirSync, statSync, unlinkSync, readdirSync, readFileSync, writeFileSync, openSync, readSync, closeSync } from "fs";
import { createRequire } from "node:module";
import { RemoteEmbedder, isRemoteEmbedModel, type RemoteEmbedOptions } from "./remote-embed.js";
import { JevReranker, isJevModel, type JevRerankOptions } from "./jev.js";

// =============================================================================
// Embedding Formatting Functions
// =============================================================================

/**
 * Detect if a model URI uses the Qwen3-Embedding format.
 * Qwen3-Embedding uses a different prompting style than nomic/embeddinggemma.
 */
export function isQwen3EmbeddingModel(modelUri: string): boolean {
  return /qwen.*embed/i.test(modelUri) || /embed.*qwen/i.test(modelUri);
}

/**
 * Format a query for embedding.
 * Uses nomic-style task prefix format for embeddinggemma (default).
 * Uses Qwen3-Embedding instruct format when a Qwen embedding model is active.
 */
export function formatQueryForEmbedding(query: string, modelUri?: string): string {
  const uri = modelUri ?? resolveEmbedModel();
  if (uri.startsWith("remote-openai:") || isRemoteEmbedModel(uri)) return query;
  if (isQwen3EmbeddingModel(uri)) {
    return `Instruct: Retrieve relevant documents for the given query\nQuery: ${query}`;
  }
  return `task: search result | query: ${query}`;
}

/**
 * Format a document for embedding.
 * Uses nomic-style format with title and text fields (default).
 * Qwen3-Embedding encodes documents as raw text without special prefixes.
 */
export function formatDocForEmbedding(text: string, title?: string, modelUri?: string): string {
  const uri = modelUri ?? resolveEmbedModel();
  if (uri.startsWith("remote-openai:") || isRemoteEmbedModel(uri)) return title ? `${title}\n${text}` : text;
  if (isQwen3EmbeddingModel(uri)) {
    // Qwen3-Embedding: documents are raw text, no task prefix
    return title ? `${title}\n${text}` : text;
  }
  return `title: ${title || "none"} | text: ${text}`;
}

/**
 * Detect node-llama-cpp's pre-allocation VRAM ceiling errors and its native
 * out-of-memory variants. Used by lowVram embed reclaim to decide whether
 * disposing the heavy generate/rerank models could free enough VRAM to
 * recover. Conservative on purpose — too broad and we'd evict on unrelated
 * failures; too narrow and we'd miss the case the feature targets.
 */
export function isInsufficientVramError(error: unknown): boolean {
  if (!error) return false;
  const message = error instanceof Error ? error.message : String(error);
  return (
    /too large for the available VRAM/i.test(message)
    || /Failed to create any (embedding|rerank) context/i.test(message)
    || /insufficient VRAM/i.test(message)
    || /out of memory/i.test(message)
  );
}

// =============================================================================
// Build Writability Check
// =============================================================================

const llamaCppRequire = createRequire(import.meta.url);

/** Test override for canWriteLlamaDir(); `undefined` uses the real probe. */
let llamaDirWritableOverride: boolean | undefined;

export function setLlamaDirWritableForTest(writable: boolean | undefined): void {
  llamaDirWritableOverride = writable;
}

/** Whether node-llama-cpp can write to its llama/ directory (false on NixOS). */
export function canWriteLlamaDir(pkgDir?: string): boolean {
  if (llamaDirWritableOverride !== undefined) return llamaDirWritableOverride;
  try {
    // Resolve the exported entry point: package.json is not an exported subpath.
    const dir = pkgDir ?? dirname(dirname(llamaCppRequire.resolve("node-llama-cpp")));
    accessSync(join(dir, "llama"), constants.W_OK);
    return true;
  } catch {
    return false;
  }
}

// =============================================================================
// Types
// =============================================================================

/**
 * Token with log probability
 */
export type TokenLogProb = {
  token: string;
  logprob: number;
};

/**
 * Embedding result
 */
export type EmbeddingResult = {
  embedding: number[];
  model: string;
};

/**
 * Generation result with optional logprobs
 */
export type GenerateResult = {
  text: string;
  model: string;
  logprobs?: TokenLogProb[];
  done: boolean;
};

/**
 * Rerank result for a single document
 */
export type RerankDocumentResult = {
  file: string;
  score: number;
  index: number;
};

/**
 * Batch rerank result
 */
export type RerankResult = {
  results: RerankDocumentResult[];
  model: string;
};

/**
 * Model info
 */
export type ModelInfo = {
  name: string;
  exists: boolean;
  path?: string;
};

/**
 * Options for embedding
 */
export type EmbedOptions = {
  signal?: AbortSignal;
  model?: string;
  isQuery?: boolean;
  title?: string;
};

/**
 * Options for text generation
 */
export type GenerateOptions = {
  model?: string;
  maxTokens?: number;
  temperature?: number;
};

/**
 * Options for reranking
 */
export type RerankOptions = {
  signal?: AbortSignal;
  model?: string;
};

/**
 * Options for LLM sessions
 */
export type LLMSessionOptions = {
  /** Max session duration in ms (default: 10 minutes) */
  maxDuration?: number;
  /** External abort signal */
  signal?: AbortSignal;
  /** Debug name for logging */
  name?: string;
};

/**
 * Session interface for scoped LLM access with lifecycle guarantees
 */
export interface ILLMSession {
  embed(text: string, options?: EmbedOptions): Promise<EmbeddingResult | null>;
  embedBatch(texts: string[], options?: EmbedOptions): Promise<(EmbeddingResult | null)[]>;
  expandQuery(query: string, options?: { context?: string; includeLexical?: boolean; intent?: string }): Promise<Queryable[]>;
  rerank(query: string, documents: RerankDocument[], options?: RerankOptions): Promise<RerankResult>;
  /** Whether this session is still valid (not released or aborted) */
  readonly isValid: boolean;
  /** Abort signal for this session (aborts on release or maxDuration) */
  readonly signal: AbortSignal;
}

/**
 * Supported query types for different search backends
 */
export type QueryType = 'lex' | 'vec' | 'hyde';

/**
 * A single query and its target backend type
 */
export type Queryable = {
  type: QueryType;
  text: string;
};

/**
 * Document to rerank
 */
export type RerankDocument = {
  file: string;
  text: string;
  title?: string;
};

// =============================================================================
// Model Configuration
// =============================================================================

// HuggingFace model URIs for node-llama-cpp
// Format: hf:<user>/<repo>/<file>
// Override via QMD_EMBED_MODEL env var (e.g. hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf)
const DEFAULT_EMBED_MODEL = "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf";
const DEFAULT_RERANK_MODEL = "hf:ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf";
// const DEFAULT_GENERATE_MODEL = "hf:ggml-org/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf";
const DEFAULT_GENERATE_MODEL = "hf:tobil/qmd-query-expansion-1.7B-gguf/qmd-query-expansion-1.7B-q4_k_m.gguf";

// Alternative generation models for query expansion:
// LiquidAI LFM2 - hybrid architecture optimized for edge/on-device inference
// Use these as base for fine-tuning with configs/sft_lfm2.yaml
export const LFM2_GENERATE_MODEL = "hf:LiquidAI/LFM2-1.2B-GGUF/LFM2-1.2B-Q4_K_M.gguf";
export const LFM2_INSTRUCT_MODEL = "hf:LiquidAI/LFM2.5-1.2B-Instruct-GGUF/LFM2.5-1.2B-Instruct-Q4_K_M.gguf";

export const DEFAULT_EMBED_MODEL_URI = DEFAULT_EMBED_MODEL;
export const DEFAULT_RERANK_MODEL_URI = DEFAULT_RERANK_MODEL;
export const DEFAULT_GENERATE_MODEL_URI = DEFAULT_GENERATE_MODEL;

export type ModelResolutionConfig = {
  embed?: string;
  generate?: string;
  rerank?: string;
};

export function resolveEmbedModel(config?: ModelResolutionConfig): string {
  const model = config?.embed || process.env.QMD_EMBED_MODEL || DEFAULT_EMBED_MODEL;
  if (typeof model !== "string") throw new Error("Embedding model must be a single URI string");
  return model;
}

export function resolveGenerateModel(config?: ModelResolutionConfig): string {
  return config?.generate || process.env.QMD_GENERATE_MODEL || DEFAULT_GENERATE_MODEL;
}

export function resolveRerankModel(config?: ModelResolutionConfig): string {
  const model = config?.rerank || process.env.QMD_RERANK_MODEL || DEFAULT_RERANK_MODEL;
  if (typeof model !== "string") throw new Error("Rerank model must be a single URI string");
  return model;
}

export function resolveModels(config?: ModelResolutionConfig): Required<ModelResolutionConfig> {
  return {
    embed: resolveEmbedModel(config),
    generate: resolveGenerateModel(config),
    rerank: resolveRerankModel(config),
  };
}

// Local model cache directory
const MODEL_CACHE_DIR = process.env.XDG_CACHE_HOME
  ? join(process.env.XDG_CACHE_HOME, "qmd", "models")
  : join(homedir(), ".cache", "qmd", "models");
export const DEFAULT_MODEL_CACHE_DIR = MODEL_CACHE_DIR;

export type PullResult = {
  model: string;
  path: string;
  sizeBytes: number;
  refreshed: boolean;
};

type HfRef = {
  repo: string;
  file: string;
};

function parseHfUri(model: string): HfRef | null {
  if (!model.startsWith("hf:")) return null;
  const without = model.slice(3);
  const parts = without.split("/");
  if (parts.length < 3) return null;
  const repo = parts.slice(0, 2).join("/");
  const file = parts.slice(2).join("/");
  return { repo, file };
}

async function getRemoteEtag(ref: HfRef): Promise<string | null> {
  const url = `https://huggingface.co/${ref.repo}/resolve/main/${ref.file}`;
  try {
    const resp = await fetch(url, { method: "HEAD" });
    if (!resp.ok) return null;
    const etag = resp.headers.get("etag");
    return etag || null;
  } catch {
    return null;
  }
}

const GGUF_MAGIC = Buffer.from("GGUF");

export type GgufFileInspection = {
  exists: boolean;
  valid: boolean;
  /**
   * "html" and "invalid" mean the header was read and is confirmed bad.
   * "unreadable" means the read itself failed, so nothing is known about the
   * content. The two stay distinct because only the first justifies deleting
   * the file.
   */
  kind: "missing" | "gguf" | "html" | "invalid" | "unreadable";
  sizeBytes?: number;
  magic?: string;
  details: string;
};

function formatModelFileSize(sizeBytes: number): string {
  return `${(sizeBytes / 1024).toFixed(0)} KB`;
}

function printableMagic(header: Buffer): string {
  const text = header.toString("utf-8");
  return /^[\x20-\x7e]{1,4}$/.test(text) ? text : `0x${header.toString("hex")}`;
}

/**
 * Inspect a potential GGUF model file without mutating it.
 * Used by doctor for early diagnostics and by runtime validation before load.
 */
export function inspectGgufFile(filePath: string): GgufFileInspection {
  if (!existsSync(filePath)) {
    return { exists: false, valid: false, kind: "missing", details: "file does not exist" };
  }

  let sizeBytes = 0;
  try {
    sizeBytes = statSync(filePath).size;
    const fd = openSync(filePath, "r");
    const sniff = Buffer.alloc(512);
    try {
      readSync(fd, sniff, 0, 512, 0);
    } finally {
      closeSync(fd);
    }

    const header = sniff.subarray(0, 4);
    if (header.equals(GGUF_MAGIC)) {
      return {
        exists: true,
        valid: true,
        kind: "gguf",
        sizeBytes,
        magic: "GGUF",
        details: `valid GGUF (${formatModelFileSize(sizeBytes)})`,
      };
    }

    const magic = printableMagic(header);
    const text = sniff.toString("utf-8").toLowerCase();
    const isHtml = text.includes("<!doctype") || text.includes("<html");
    if (isHtml) {
      return {
        exists: true,
        valid: false,
        kind: "html",
        sizeBytes,
        magic,
        details: `HTML page, not a GGUF model (${formatModelFileSize(sizeBytes)}); likely proxy/firewall/captive portal response`,
      };
    }

    return {
      exists: true,
      valid: false,
      kind: "invalid",
      sizeBytes,
      magic,
      details: `not valid GGUF (expected magic "GGUF", got "${magic}", ${formatModelFileSize(sizeBytes)})`,
    };
  } catch (error) {
    // stat/open/read threw, so the header was never seen. Reporting this as
    // "invalid" would claim a verdict no read supports, and `magic` stays
    // undefined for the same reason.
    return {
      exists: true,
      valid: false,
      kind: "unreadable",
      sizeBytes,
      details: `cannot read model file: ${error instanceof Error ? error.message : String(error)}`,
    };
  }
}

/**
 * Validate that a file is actually a GGUF model, not an HTML error page
 * from a proxy, firewall, or failed download.
 * Throws a descriptive error if the file is not valid GGUF.
 */
function validateGgufFile(filePath: string, modelUri: string): void {
  const inspection = inspectGgufFile(filePath);
  if (!inspection.exists || inspection.valid) return; // let downstream handle missing files

  // A read that failed says nothing about the bytes on disk. Deleting here
  // throws away a file that is usually fine (fd exhaustion, a concurrent
  // loader, a volume that briefly went away) and re-downloading it can cost
  // gigabytes, so surface the real error and leave the file alone.
  if (inspection.kind === "unreadable") {
    throw new Error(
      `Model file could not be read, so it could not be validated (${inspection.details}).\n` +
      `Model: ${modelUri}\n` +
      `Path:  ${filePath}\n\n` +
      `The file has been left in place. If this repeats, check open file limits, ` +
      `permissions, and whether the volume holding the model cache is still mounted.`
    );
  }

  // Confirmed bad content: remove it so the next attempt re-downloads.
  let removed = true;
  try {
    unlinkSync(filePath);
  } catch {
    removed = false;
  }

  if (inspection.kind === "html") {
    throw new Error(
      `Downloaded model file is an HTML page, not a GGUF model (${formatModelFileSize(inspection.sizeBytes ?? 0)}).\n` +
      `Something is intercepting the download from huggingface.co (a proxy, firewall, or captive portal).\n\n` +
      `Model: ${modelUri}\n` +
      `Path:  ${filePath}\n\n` +
      `To fix this, either:\n` +
      `  1. Try a HuggingFace mirror:  HF_ENDPOINT=https://hf-mirror.com qmd embed\n` +
      `  2. Download the model manually and set the env var, e.g.:\n` +
      `       QMD_EMBED_MODEL=/path/to/model.gguf qmd embed\n\n` +
      `Note: 'qmd search' works without any model downloads.`
    );
  }

  throw new Error(
    `Model file is not valid GGUF (expected magic "GGUF", got "${inspection.magic ?? "unknown"}", file is ${formatModelFileSize(inspection.sizeBytes ?? 0)}).\n` +
    `Model: ${modelUri}\n` +
    `Path:  ${filePath}\n\n` +
    (removed
      ? `The file has been removed. Run the command again to re-download.`
      : `The file could NOT be removed. Delete it manually, then run the command again.`)
  );
}


/**
 * node-llama-cpp prints a multi-line download progress bar when the second
 * argument is a directory string (`cli` defaults to true). Agent transcripts
 * capture that as thousands of tokens. Always pass an options object so the
 * bar is off unless the caller opts in (#776).
 */
function resolveModelFileArgs(cacheDir: string, cli = false): { directory: string; cli: boolean } {
  return { directory: cacheDir, cli };
}

export async function pullModels(
  models: string[],
  options: { refresh?: boolean; cacheDir?: string; cli?: boolean } = {}
): Promise<PullResult[]> {
  const cacheDir = options.cacheDir || MODEL_CACHE_DIR;
  if (!existsSync(cacheDir)) {
    mkdirSync(cacheDir, { recursive: true });
  }

  const results: PullResult[] = [];
  for (const model of models) {
    if (isJevModel(model)) {
      new JevReranker(model); // Configuration only: no HTTP or local download.
      continue;
    }
    if (isRemoteEmbedModel(model)) {
      // Validate, but never probe or download a configured HTTP embedding model.
      new RemoteEmbedder(model);
      continue;
    }
    let refreshed = false;
    const hfRef = parseHfUri(model);
    const filename = model.split("/").pop();
    const entries = readdirSync(cacheDir, { withFileTypes: true });
    const cached = filename
      ? entries
          .filter((entry) => entry.isFile() && entry.name.includes(filename))
          .map((entry) => join(cacheDir, entry.name))
      : [];

    if (hfRef && filename) {
      const etagPath = join(cacheDir, `${filename}.etag`);
      const remoteEtag = await getRemoteEtag(hfRef);
      const localEtag = existsSync(etagPath)
        ? readFileSync(etagPath, "utf-8").trim()
        : null;
      const shouldRefresh =
        options.refresh || !remoteEtag || remoteEtag !== localEtag || cached.length === 0;

      if (shouldRefresh) {
        for (const candidate of cached) {
          if (existsSync(candidate)) unlinkSync(candidate);
        }
        if (existsSync(etagPath)) unlinkSync(etagPath);
        refreshed = cached.length > 0;
      }
    } else if (options.refresh && filename) {
      for (const candidate of cached) {
        if (existsSync(candidate)) unlinkSync(candidate);
        refreshed = true;
      }
    }

    const { resolveModelFile } = await loadNodeLlamaCpp();
    const path = await resolveModelFile(model, resolveModelFileArgs(cacheDir, options.cli === true));
    validateGgufFile(path, model);
    const sizeBytes = existsSync(path) ? statSync(path).size : 0;
    if (hfRef && filename) {
      const remoteEtag = await getRemoteEtag(hfRef);
      if (remoteEtag) {
        const etagPath = join(cacheDir, `${filename}.etag`);
        writeFileSync(etagPath, remoteEtag + "\n", "utf-8");
      }
    }
    results.push({ model, path, sizeBytes, refreshed });
  }
  return results;
}

// =============================================================================
// LLM Interface
// =============================================================================

/**
 * Abstract LLM interface - implement this for different backends
 */
export interface LLM {
  /**
   * Get embeddings for text
   */
  embed(text: string, options?: EmbedOptions): Promise<EmbeddingResult | null>;

  /**
   * Batch embed multiple texts efficiently
   */
  embedBatch(texts: string[], options?: EmbedOptions): Promise<(EmbeddingResult | null)[]>;

  /**
   * Generate text completion
   */
  generate(prompt: string, options?: GenerateOptions): Promise<GenerateResult | null>;

  /**
   * Check if a model exists/is available
   */
  modelExists(model: string): Promise<ModelInfo>;

  /**
   * Expand a search query into multiple variations for different backends.
   * Returns a list of Queryable objects.
   */
  expandQuery(query: string, options?: { context?: string, includeLexical?: boolean, intent?: string }): Promise<Queryable[]>;

  /**
   * Rerank documents by relevance to a query
   * Returns list of documents with relevance scores (higher = more relevant)
   */
  rerank(query: string, documents: RerankDocument[], options?: RerankOptions): Promise<RerankResult>;

  /**
   * Tokenize text using the embedding model's tokenizer.
   * Returns an array of token IDs (or dummy array of correct length for remote).
   */
  tokenize(text: string): Promise<readonly unknown[]>;

  /**
   * Name of the embed model in use. Optional — local backends know it
   * synchronously; remote backends may not have it resolved until first
   * `/health` call. Consumers fall back to `DEFAULT_EMBED_MODEL` when undefined.
   */
  readonly embedModelName?: string;

  /** Name of the generation model in use. Same caveats as `embedModelName`. */
  readonly generateModelName?: string;

  /** Name of the rerank model in use. Same caveats as `embedModelName`. */
  readonly rerankModelName?: string;

  /**
   * Optional warm-up hook. Backends that resolve metadata asynchronously
   * (e.g. RemoteQMD fetching model names from `/health`) implement this so
   * callers can await first-use readiness before reading `embedModelName`
   * and friends. Local backends omit it.
   */
  ready?(): Promise<void>;

  /**
   * Dispose of resources
   */
  dispose(): Promise<void>;
}

// =============================================================================
// node-llama-cpp Implementation
// =============================================================================

export type LlamaCppConfig = {
  embedModel?: string;
  embedOptions?: RemoteEmbedOptions;
  generateModel?: string;
  rerankModel?: string;
  rerankOptions?: JevRerankOptions;
  modelCacheDir?: string;
  /**
   * Context size used for query expansion generation contexts.
   * Default: 2048. Can also be set via QMD_EXPAND_CONTEXT_SIZE.
   */
  expandContextSize?: number;
  /**
   * Inactivity timeout in ms before unloading contexts (default: 2 minutes, 0 to disable).
   *
   * Per node-llama-cpp lifecycle guidance, we prefer keeping models loaded and only disposing
   * contexts when idle, since contexts (and their sequences) are the heavy per-session objects.
   * @see https://node-llama-cpp.withcat.ai/guide/objects-lifecycle
   */
  inactivityTimeoutMs?: number;
  /**
   * Whether to dispose models on inactivity (default: false).
   *
   * Keeping models loaded avoids repeated VRAM thrash; set to true only if you need aggressive
   * memory reclaim.
   */
  disposeModelsOnInactivity?: boolean;
  /**
   * Low-VRAM mode (default: false).
   *
   * The pipeline stages (expand → embed → search → rerank) are inherently sequential,
   * so when this is enabled the heavy generate and rerank models are disposed
   * immediately after each use, while the embed model (308 MiB of weights) stays
   * resident. Measured on an RTX 3090 Ti with the GPU otherwise free: about 1.2 GB
   * resident between queries instead of 4.8 GB, and a 3.8 GB peak instead of 5.4 GB,
   * at the cost of per-stage load latency (~3.7 s → ~6.1 s per hybrid query).
   *
   * Use when the GPU is shared with another large model (e.g. Ollama) or on
   * memory-constrained GPUs where loading all three at once fails. Addresses #275
   * for both `qmd serve` and one-shot commands like `qmd query`.
   *
   * Concurrency: `expandQuery` and `rerank` calls are serialized internally so a
   * dispose can never race with another caller's in-flight use of the same model.
   * `embed` / `embedBatch` continue to run in parallel.
   *
   * Can also be set via QMD_LOW_VRAM=1.
   */
  lowVram?: boolean;
};

/**
 * LLM implementation using node-llama-cpp
 */
// Default inactivity timeout: 5 minutes (keep models warm during typical search sessions)
const DEFAULT_INACTIVITY_TIMEOUT_MS = 5 * 60 * 1000;
const DEFAULT_EXPAND_CONTEXT_SIZE = 2048;

export type LlamaGpuMode = "auto" | "metal" | "vulkan" | "cuda" | false;

type ParallelismOptions = {
  gpu: string | false;
  platform?: NodeJS.Platform;
  computed: number;
  envValue?: string;
};

export function resolveParallelismOverride(envValue = process.env.QMD_EMBED_PARALLELISM): number | undefined {
  const normalized = envValue?.trim() ?? "";
  if (!normalized) return undefined;

  const parsed = Number(normalized);
  if (!Number.isInteger(parsed) || parsed < 1) {
    process.stderr.write(`QMD Warning: invalid QMD_EMBED_PARALLELISM="${envValue}", using automatic parallelism.\n`);
    return undefined;
  }

  return Math.min(8, parsed);
}

export function resolveSafeParallelism(options: ParallelismOptions): number {
  const override = resolveParallelismOverride(options.envValue);
  if (override !== undefined) return override;

  // node-llama-cpp/llama.cpp CUDA on Windows is unstable with multiple
  // simultaneous contexts (ggml-cuda.cu:98 in #519). Vulkan and CPU do not
  // show the same failure mode, so only serialize Windows CUDA by default.
  if ((options.platform ?? process.platform) === "win32" && options.gpu === "cuda") {
    return 1;
  }

  return Math.max(1, options.computed);
}

/** Measured nomic-embed / embeddinggemma-300M embedding-context cost at 2048 tokens. */
export const BASELINE_EMBED_CONTEXT_MB = 150;

/**
 * VRAM to leave free when sizing the embedding-context pool so `query` can
 * still create a rerank context afterwards. Matches the 1000 MB figure
 * `ensureRerankContexts` already uses as its per-context cost.
 */
export const EMBED_POOL_RERANK_RESERVE_MB = 1000;

/**
 * GPU embedding-context pool size from free VRAM.
 *
 * Uses 25% of (free − reserve), then clamps to `[1, cap]`. The reserve keeps
 * the pool from consuming the memory `query` needs next for the reranker (#799).
 */
export function computeGpuContextPoolSize(options: {
  freeMB: number;
  perContextMB: number;
  reserveMB?: number;
  cap?: number;
}): number {
  const perContextMB = Math.max(1, options.perContextMB);
  const reserveMB = Math.max(0, options.reserveMB ?? 0);
  const cap = options.cap ?? 8;
  const usableMB = Math.max(0, options.freeMB - reserveMB);
  const maxByVram = Math.floor((usableMB * 0.25) / perContextMB);
  return Math.max(1, Math.min(cap, maxByVram));
}

/**
 * Estimate one embedding context's VRAM from the GGUF weight-file size.
 *
 * Small models (nomic / embeddinggemma-class, ≲350 MB) stay at the measured
 * 150 MB baseline so default `qmd embed` throughput is unchanged. Larger
 * files — Qwen3-Embedding-0.6B-Q8 is ~640 MB — were measured at ~1190 MB per
 * 2048-token context, about 1.85× the weight file, because the KV cache
 * dominates (#799).
 */
export function estimateEmbedContextMB(options: {
  modelBytes: number;
  contextSize?: number;
}): number {
  const contextSize = options.contextSize && options.contextSize > 0 ? options.contextSize : 2048;
  const modelMB = options.modelBytes / (1024 * 1024);
  const ctxScale = contextSize / 2048;
  if (!(modelMB > 0) || !Number.isFinite(modelMB)) {
    return Math.max(1, Math.round(BASELINE_EMBED_CONTEXT_MB * ctxScale));
  }
  const SMALL_MODEL_MB = 350;
  if (modelMB <= SMALL_MODEL_MB) {
    return Math.max(1, Math.round(BASELINE_EMBED_CONTEXT_MB * ctxScale));
  }
  return Math.max(1, Math.round(modelMB * 1.85 * ctxScale));
}

export function resolveLlamaGpuMode(
  envValue = process.env.QMD_LLAMA_GPU,
  forceCpuValue = process.env.QMD_FORCE_CPU
): LlamaGpuMode {
  const forceCpu = forceCpuValue?.trim().toLowerCase() ?? "";
  if (forceCpu && !["false", "off", "none", "disable", "disabled", "0"].includes(forceCpu)) {
    return false;
  }

  const normalized = envValue?.trim().toLowerCase() ?? "";
  if (!normalized) return "auto";
  if (["false", "off", "none", "disable", "disabled", "0"].includes(normalized)) return false;
  if (normalized === "metal" || normalized === "vulkan" || normalized === "cuda") return normalized;

  process.stderr.write(`QMD Warning: invalid QMD_LLAMA_GPU="${envValue}", using auto GPU selection.\n`);
  return "auto";
}


/** node-llama-cpp 3.20 made LlamaContextSequence.dispose() async (llama.cpp b10361).
 * Context.onDispose fires sequence.dispose() without awaiting, so dispose the
 * sequence first and wait, then dispose the parent context.
 */
async function disposeSequenceThenContext(
  sequence: { dispose: () => void | Promise<void> } | undefined,
  context: { dispose: () => Promise<void> },
): Promise<void> {
  if (sequence) await sequence.dispose();
  await context.dispose();
}

async function disposeWithTimeout(resourceName: string, dispose: () => Promise<void>, timeoutMs = 1000): Promise<void> {
  const timeoutPromise = new Promise<"timeout">((resolve) => {
    setTimeout(() => resolve("timeout"), timeoutMs).unref();
  });

  try {
    const result = await Promise.race([dispose(), timeoutPromise]);
    if (result === "timeout") {
      process.stderr.write(`QMD Warning: timed out disposing ${resourceName}; continuing shutdown.\n`);
    }
  } catch (error) {
    process.stderr.write(
      `QMD Warning: failed to dispose ${resourceName} (${error instanceof Error ? error.message : String(error)}); continuing shutdown.\n`
    );
  }
}

function resolveExpandContextSize(configValue?: number): number {
  if (configValue !== undefined) {
    if (!Number.isInteger(configValue) || configValue <= 0) {
      throw new Error(`Invalid expandContextSize: ${configValue}. Must be a positive integer.`);
    }
    return configValue;
  }

  const envValue = process.env.QMD_EXPAND_CONTEXT_SIZE?.trim();
  if (!envValue) return DEFAULT_EXPAND_CONTEXT_SIZE;

  const parsed = Number.parseInt(envValue, 10);
  if (!Number.isInteger(parsed) || parsed <= 0) {
    process.stderr.write(
      `QMD Warning: invalid QMD_EXPAND_CONTEXT_SIZE="${envValue}", using default ${DEFAULT_EXPAND_CONTEXT_SIZE}.\n`
    );
    return DEFAULT_EXPAND_CONTEXT_SIZE;
  }
  return parsed;
}

const failedGpuInitModes = new Set<LlamaGpuMode>();
let noGpuAccelerationWarningShown = false;
let cpuForcedPrebuiltFallbackWarningShown = false;

function isCpuModeRequested(): boolean {
  return resolveLlamaGpuMode() === false;
}

// =============================================================================
// Resource lifecycle
// =============================================================================

/**
 * Explicit resource lifecycle for one LlamaCpp instance:
 *
 *   ready      → models/contexts may be loaded, borrowed and idle-unloaded.
 *   unloading  → an idle unload is disposing detached contexts; new work parks
 *                until the real disposal completes.
 *   disposing  → terminal dispose() is running; new work is rejected and
 *                already-running operations plus any idle unload finish before
 *                resources are freed.
 *   disposed   → terminal; every operation is rejected.
 *
 * Entering "unloading"/"disposing" happens synchronously, before the first
 * await of the routine that owns it. That makes the readiness check and lease
 * acquisition atomic with respect to each other: a caller either takes a lease
 * first (and an idle unload then declines), or observes "unloading" and parks
 * on its completion instead of borrowing a context that is being disposed.
 */
export type LlamaCppLifecycleState = "ready" | "unloading" | "disposing" | "disposed";

/**
 * What a terminal dispose() must wait for before touching native resources:
 * already-running operations and any idle unload already in progress.
 */
type LlamaCppDisposePlan = {
  pendingOperations: Promise<void>;
  pendingUnload: Promise<void> | null;
};

/**
 * Leases and transitions shared by an instance and every session opened on it.
 *
 * Session leases live here rather than in a per-call session manager so that a
 * session opened through ANY entry point (withLLMSessionForLlm, withLLMSession,
 * or a direct method call) is visible to the instance's own inactivity timer.
 */
class LlmResourceLifecycle {
  private _state: LlamaCppLifecycleState = "ready";
  private sessionLeases = 0;
  private operationLeases = 0;
  private unloadCompletion: Promise<void> | null = null;
  private settleOperationDrain: (() => void) | null = null;
  private disposeCompletion: Promise<void> | null = null;
  private settleDisposeCompletion: (() => void) | null = null;

  get state(): LlamaCppLifecycleState {
    return this._state;
  }

  get isTerminal(): boolean {
    return this._state === "disposing" || this._state === "disposed";
  }

  /**
   * An idle unload may start only when nothing is leased and no transition
   * already owns the resources.
   */
  get canUnload(): boolean {
    return this._state === "ready" && this.sessionLeases === 0 && this.operationLeases === 0;
  }

  /** Take a session lease; parks while an idle unload is disposing resources. */
  async acquireSessionLease(): Promise<void> {
    await this.acquireLease(() => { this.sessionLeases += 1; });
  }

  releaseSessionLease(): void {
    this.sessionLeases = Math.max(0, this.sessionLeases - 1);
  }

  /** Take an operation lease; parks while an idle unload is disposing resources. */
  async acquireOperationLease(): Promise<void> {
    await this.acquireLease(() => { this.operationLeases += 1; });
  }

  releaseOperationLease(): void {
    this.operationLeases = Math.max(0, this.operationLeases - 1);
    // A terminal dispose may be waiting for already-running operations. New
    // operations are rejected once disposing, so this count only decreases.
    if (this.operationLeases === 0 && this.settleOperationDrain) {
      this.settleOperationDrain();
      this.settleOperationDrain = null;
    }
  }

  private async acquireLease(commit: () => void): Promise<void> {
    for (;;) {
      if (this._state === "ready") {
        // Check and commit without awaiting: the state cannot change in between,
        // so a competing idle unload either sees this lease or we wait for it.
        commit();
        return;
      }
      if (this._state !== "unloading") {
        throw new Error("LLM has been disposed");
      }
      const completion = this.unloadCompletion;
      if (completion) await completion;
    }
  }

  /**
   * Enter "unloading" when safe and dispose resources through `dispose`.
   *
   * Returns null when work is still leased or a transition owns the resources;
   * otherwise a promise that resolves once disposal finished. It never rejects:
   * failures are reported, because every parked caller depends on the
   * completion resolving and a rejected gate would strand them.
   * Disposal is awaited to real completion (no timeout), so the gate can never
   * reopen while a disposed context is still being used by native code.
   */
  beginUnload(dispose: () => Promise<void>): Promise<void> | null {
    if (!this.canUnload) return null;

    this._state = "unloading";
    const { promise: completion, resolve: settle } = Promise.withResolvers<void>();
    this.unloadCompletion = completion;
    void (async () => {
      try {
        await dispose();
      } catch (error) {
        console.error("Error unloading idle resources:", error);
      } finally {
        // A concurrent dispose() owns the terminal state; never reopen it.
        if (this._state === "unloading") this._state = "ready";
        this.unloadCompletion = null;
        settle();
      }
    })();
    return completion;
  }

  /**
   * Enter the terminal "disposing" state.
   *
   * New sessions and operations are rejected from this moment, synchronously.
   * Returns the promise that resolves once already-running operation leases
   * have drained — native contexts/models must not be destroyed under an
   * operation that still holds one — plus any idle unload already in progress.
   *
   * Session leases are deliberately NOT awaited: a session callback is allowed
   * to call dispose() after its awaited operation without deadlocking itself.
   *
   * Returns null when this call did not start the teardown (already disposing
   * or disposed). Concurrent callers must then await whenDisposed(), so none
   * of them continues (e.g. closing SQLite) while the first teardown and the
   * work it is draining are still running.
   */
  beginDispose(): LlamaCppDisposePlan | null {
    if (this.isTerminal) return null;
    this._state = "disposing";

    const { promise: completion, resolve: settle } = Promise.withResolvers<void>();
    this.disposeCompletion = completion;
    this.settleDisposeCompletion = settle;

    if (this.operationLeases === 0) {
      return { pendingOperations: Promise.resolve(), pendingUnload: this.unloadCompletion };
    }

    const { promise: pendingOperations, resolve: resolveOperationDrain } = Promise.withResolvers<void>();
    this.settleOperationDrain = resolveOperationDrain;
    return { pendingOperations, pendingUnload: this.unloadCompletion };
  }

  /**
   * Resolves when the terminal teardown finished; immediately once disposed.
   * This is the single completion every dispose() caller waits on.
   */
  whenDisposed(): Promise<void> {
    return this.disposeCompletion ?? Promise.resolve();
  }

  /** Publish the terminal state and the shared completion for all callers. */
  finishDispose(): void {
    this._state = "disposed";
    this.settleDisposeCompletion?.();
    this.settleDisposeCompletion = null;
  }
}

/**
 * One lifecycle per LlamaCpp instance, keyed by instance so session helpers do
 * not need to expose lifecycle internals on the public class.
 */
const llmLifecycles = new WeakMap<object, LlmResourceLifecycle>();

function lifecycleFor(llm: LLM): LlmResourceLifecycle {
  let lifecycle = llmLifecycles.get(llm);
  if (!lifecycle) {
    lifecycle = new LlmResourceLifecycle();
    llmLifecycles.set(llm, lifecycle);
  }
  return lifecycle;
}

export class LlamaCpp implements LLM {
  private readonly _ciMode = !!process.env.CI;
  private llama: Llama | null = null;
  private embedModel: LlamaModel | null = null;
  private embedModelPath: string | null = null;
  private embedContexts: LlamaEmbeddingContext[] = [];
  private generateModel: LlamaModel | null = null;
  private rerankModel: LlamaModel | null = null;
  private rerankContexts: Awaited<ReturnType<LlamaModel["createRankingContext"]>>[] = [];

  private embedModelUri: string;
  private readonly remoteEmbedder?: RemoteEmbedder;
  private generateModelUri: string;
  private rerankModelUri: string;
  private readonly jevReranker?: JevReranker;
  private modelCacheDir: string;
  private expandContextSize: number;

  // Ensure we don't load the same model/context concurrently (which can allocate duplicate VRAM).
  private embedModelLoadPromise: Promise<LlamaModel> | null = null;
  private generateModelLoadPromise: Promise<LlamaModel> | null = null;
  private rerankModelLoadPromise: Promise<LlamaModel> | null = null;
  private rerankContextsCreatePromise: Promise<Awaited<ReturnType<LlamaModel["createRankingContext"]>>[]> | null = null;
  // Guard against concurrent ensureLlama() calls creating duplicate Llama
  // instances. Without this, two concurrent callers each build their own
  // runtime and the last write to this.llama wins, leaving models/grammars
  // bound to different Llama instances ("different Llama instance" errors).
  private llamaLoadPromise: Promise<Llama> | null = null;

  // Inactivity timer for auto-unloading models
  private inactivityTimer: ReturnType<typeof setTimeout> | null = null;
  private inactivityTimeoutMs: number;
  private disposeModelsOnInactivity: boolean;

  /**
   * Guards every resource borrow and disposal for this instance. Shared with
   * sessions opened through withLLMSession/withLLMSessionForLlm, and with the
   * inactivity timer, so all of them agree on one lifecycle.
   */
  private readonly lifecycle: LlmResourceLifecycle;

  // Low-VRAM mode: dispose generate/rerank models after each use so VRAM peaks
  // near 3.8 GB instead of 5.4 GB on a free GPU. Calls to expandQuery and rerank
  // serialize through per-method chains to prevent dispose from racing with
  // another caller's in-flight use of the same model.
  private lowVram: boolean;
  private generateChain: Promise<unknown> = Promise.resolve();
  private rerankChain: Promise<unknown> = Promise.resolve();

  constructor(config: LlamaCppConfig = {}) {
    // STRUCTURAL INVARIANT: the launcher (bin/qmd) and the Nix flake wrapper
    // set GGML_METAL_NO_RESIDENCY=1 on darwin BEFORE the native binding loads,
    // which prevents the libggml-metal static destructor assertion at process
    // exit (ggml-org/llama.cpp#22593). Nix installs skip bin/qmd (#723).
    // See isDarwinMetalMitigationActive() for the runtime check exposed to
    // diagnostics. No constructor-time guard installation is needed.

    this.lifecycle = new LlmResourceLifecycle();
    llmLifecycles.set(this, this.lifecycle);

    this.embedModelUri = resolveEmbedModel({ embed: config.embedModel });
    if (isRemoteEmbedModel(this.embedModelUri)) {
      this.remoteEmbedder = new RemoteEmbedder(this.embedModelUri, config.embedOptions);
    } else if (config.embedOptions !== undefined) {
      throw new Error("embedOptions requires a remote embedding URI");
    }
    this.generateModelUri = resolveGenerateModel({ generate: config.generateModel });
    this.rerankModelUri = resolveRerankModel({ rerank: config.rerankModel });
    if (isJevModel(this.rerankModelUri)) {
      this.jevReranker = new JevReranker(this.rerankModelUri, config.rerankOptions);
    } else if (config.rerankOptions !== undefined) {
      throw new Error("rerankOptions requires a remote rerank model (typesafe:model or http[s]://endpoint#model)");
    }
    this.modelCacheDir = config.modelCacheDir || MODEL_CACHE_DIR;
    this.expandContextSize = resolveExpandContextSize(config.expandContextSize);
    this.inactivityTimeoutMs = config.inactivityTimeoutMs ?? DEFAULT_INACTIVITY_TIMEOUT_MS;
    this.disposeModelsOnInactivity = config.disposeModelsOnInactivity ?? false;
    this.lowVram = config.lowVram ?? process.env.QMD_LOW_VRAM === "1";
  }

  /** Current resource lifecycle state (diagnostics and lifecycle tests). */
  get lifecycleState(): LlamaCppLifecycleState {
    return this.lifecycle.state;
  }

  get embedModelName(): string {
    return this.remoteEmbedder?.modelName ?? this.embedModelUri;
  }

  private async embedRemote(texts: string[], options: EmbedOptions): Promise<EmbeddingResult[]> {
    if (this.lifecycle.isTerminal) throw new Error("LLM has been disposed");
    if (options.model !== undefined && options.model !== this.embedModelName) {
      throw new Error("Remote embedding model override does not match configured space");
    }
    const vectors = await this.remoteEmbedder!.embedBatch(texts, options.signal);
    return vectors.map(embedding => ({ embedding, model: this.embedModelName }));
  }

  get generateModelName(): string {
    return this.generateModelUri;
  }

  get rerankModelName(): string {
    return this.jevReranker?.modelName ?? this.rerankModelUri;
  }

  /**
   * Reset the inactivity timer. Called after each model operation.
   *
   * The timer only unloads when THIS instance's lifecycle reports no leased
   * work (sessions and in-flight operations), so a session opened through
   * withLLMSessionForLlm is as visible as one opened on the default instance.
   */
  private touchActivity(): void {
    if (this.inactivityTimer) {
      clearTimeout(this.inactivityTimer);
      this.inactivityTimer = null;
    }

    // A transition owns the resources: do not arm a second unload from under it.
    if (this.lifecycle.state !== "ready") return;

    // Only set timer if we have disposable contexts and timeout is enabled
    if (this.inactivityTimeoutMs > 0 && this.hasLoadedContexts()) {
      this.inactivityTimer = setTimeout(() => this.handleInactivityTimeout(), this.inactivityTimeoutMs);
      // Don't keep process alive just for this timer
      this.inactivityTimer.unref();
    }
  }

  /**
   * Inactivity timer callback: unload when nothing is leased, otherwise look
   * again after another idle window.
   *
   * Kept as a named method so lifecycle tests can exercise the exact decision
   * the timer makes without depending on platform timer APIs.
   */
  private handleInactivityTimeout(): void {
    this.inactivityTimer = null;
    if (this.startIdleUnload()) return;
    // Work is still leased (session or in-flight operation): the resources
    // were not idle, so look again after another full idle window.
    this.touchActivity();
  }

  /**
   * Check if any contexts are currently loaded (and therefore worth unloading on inactivity).
   */
  private hasLoadedContexts(): boolean {
    return !!(this.embedContexts.length > 0 || this.rerankContexts.length > 0);
  }

  /**
   * Begin an idle unload when the lifecycle permits it.
   *
   * Returns the completion promise, or null when work is still leased (or a
   * transition owns the resources). The transition into "unloading" happens
   * synchronously, so no caller can borrow a pooled context between the
   * decision and the disposal.
   */
  private startIdleUnload(): Promise<void> | null {
    if (this.inactivityTimer) {
      clearTimeout(this.inactivityTimer);
      this.inactivityTimer = null;
    }
    return this.lifecycle.beginUnload(() => this.disposeIdleResources());
  }

  /**
   * Unload idle resources but keep the instance alive for future use.
   *
   * By default, this disposes contexts (and their dependent sequences), while keeping models loaded.
   * This matches the intended lifecycle: model → context → sequence, where contexts are per-session.
   *
   * Declines (and resolves) when sessions or operations are leased, or while
   * another transition already owns the resources: a borrowed context must
   * never be disposed underneath its user.
   */
  async unloadIdleResources(): Promise<void> {
    const unload = this.startIdleUnload();
    if (unload) await unload;
  }

  /**
   * Detach the current context pools from the instance.
   *
   * Nothing can borrow what ensureEmbedContexts()/ensureRerankContexts() no
   * longer publish, which is what makes the awaits in the disposers safe.
   */
  private drainContextPools(): {
    embed: LlamaEmbeddingContext[];
    rerank: Awaited<ReturnType<LlamaModel["createRankingContext"]>>[];
  } {
    const embed = this.embedContexts;
    const rerank = this.rerankContexts;
    this.embedContexts = [];
    this.rerankContexts = [];
    return { embed, rerank };
  }

  /**
   * Dispose what an idle unload owns.
   *
   * Disposal is awaited to real completion, deliberately without a timeout:
   * admission reopens only once the contexts (and, when opted in, models) are
   * actually gone. Letting a timed-out dispose keep running while admission
   * resumes would allow a fresh borrow to overlap it, or a model teardown to
   * overlap its context's disposal. This matches the pre-existing idle path.
   */
  private async disposeIdleResources(): Promise<void> {
    const { embed, rerank } = this.drainContextPools();

    for (const ctx of embed) {
      await ctx.dispose();
    }
    for (const ctx of rerank) {
      await ctx.dispose();
    }
    this.rerankContextSize = null;

    // Optionally dispose models too (opt-in)
    if (this.disposeModelsOnInactivity) {
      if (this.embedModel) {
        await this.embedModel.dispose();
        this.embedModel = null;
        this.embedModelPath = null;
      }
      if (this.generateModel) {
        await this.generateModel.dispose();
        this.generateModel = null;
      }
      if (this.rerankModel) {
        await this.rerankModel.dispose();
        this.rerankModel = null;
      }
      // Reset load promises so models can be reloaded later
      this.embedModelLoadPromise = null;
      this.generateModelLoadPromise = null;
      this.rerankModelLoadPromise = null;
      this.rerankContextsCreatePromise = null;
    }

    // Note: We keep llama instance alive - it's lightweight
  }

  /**
   * Run a model/context operation under an operation lease.
   *
   * The lease keeps an idle unload from starting mid-operation, and admission
   * parks while an idle unload is already disposing resources instead of
   * borrowing a context that is about to be (or is being) disposed.
   */
  private async withOperationLease<T>(fn: () => Promise<T>): Promise<T> {
    await this.lifecycle.acquireOperationLease();
    try {
      return await fn();
    } finally {
      this.lifecycle.releaseOperationLease();
    }
  }

  /**
   * Ensure model cache directory exists
   */
  private ensureModelCacheDir(): void {
    if (!existsSync(this.modelCacheDir)) {
      mkdirSync(this.modelCacheDir, { recursive: true });
    }
  }

  /**
   * Initialize the llama instance (lazy)
   */
  private async ensureLlama(allowBuild = true): Promise<Llama> {
    if (this.llama) {
      return this.llama;
    }
    if (this.llamaLoadPromise) {
      return await this.llamaLoadPromise;
    }
    this.llamaLoadPromise = this.loadLlamaRuntime(allowBuild);
    try {
      return await this.llamaLoadPromise;
    } finally {
      this.llamaLoadPromise = null;
    }
  }

  private async loadLlamaRuntime(allowBuild = true): Promise<Llama> {
    if (!this.llama) {
      const gpuMode = resolveLlamaGpuMode();
      // Skip source build when install dir is read-only (e.g. NixOS store).
      const canBuild = allowBuild && canWriteLlamaDir();

      const { getLlama, getLlamaGpuTypes, LlamaLogLevel } = await loadNodeLlamaCpp();
      const loadLlama = async (gpu: LlamaGpuMode, sourceBuildAllowed = canBuild, buildOverride?: "auto" | "never") =>
        await withNativeStdoutRedirectedToStderr(() => getLlama({
          // Prefer packaged prebuilt bindings before compiling llama.cpp locally.
          // node-llama-cpp documents gpu:"auto" as the best default: Metal on
          // Apple Silicon, CUDA when fully available, Vulkan where available,
          // then CPU. Use build:"auto" for normal loads and build:"never" for
          // diagnostic/probe paths that must not compile llama.cpp.
          build: buildOverride ?? (sourceBuildAllowed ? "auto" : "never"),
          logLevel: LlamaLogLevel.error,
          gpu,
          progressLogs: false,
          skipDownload: !sourceBuildAllowed,
        }));
      const loadCpuCompatibleLlama = async () => {
        try {
          return await loadLlama(false, false);
        } catch (err) {
          // Some platforms, notably Apple Silicon, ship a Metal prebuilt but no
          // CPU-only prebuilt. Do a fast no-build lookup for an actual CPU
          // binding first; if it does not exist, use the packaged auto/Metal
          // binding and disable model offloading via gpuLayers: 0.
          if (!cpuForcedPrebuiltFallbackWarningShown) {
            cpuForcedPrebuiltFallbackWarningShown = true;
            process.stderr.write(
              `QMD Warning: CPU-only llama.cpp prebuilt not available (${err instanceof Error ? err.message : String(err)}); using packaged backend with GPU offloading disabled.\n`
            );
          }
          return await loadLlama("auto", false);
        }
      };

      let llama: Llama;
      if (gpuMode === false) {
        llama = await loadCpuCompatibleLlama();
      } else if (failedGpuInitModes.has(gpuMode)) {
        process.stderr.write(
          `QMD Warning: skipping previously failed GPU init${gpuMode === "auto" ? "" : ` for QMD_LLAMA_GPU=${gpuMode}`}, using CPU.\n`
        );
        llama = await loadCpuCompatibleLlama();
      } else {
        try {
          llama = await loadLlama(gpuMode);

          // If node-llama-cpp auto-detection chose CPU, do one no-build pass
          // over all OS-valid packaged GPU backends. This preserves the
          // documented auto mode for Metal/CUDA/Vulkan while recovering on
          // systems where a packaged backend can load but detection is too
          // conservative. Never compile during these extra probes.
          if (gpuMode === "auto" && llama.gpu === false && getLlamaGpuTypes) {
            const candidates = (await getLlamaGpuTypes("allValid"))
              .filter((candidate): candidate is Exclude<LlamaGpuMode, "auto" | false> => candidate !== false && candidate !== "auto");
            for (const candidate of candidates) {
              if (failedGpuInitModes.has(candidate)) continue;
              try {
                const gpuLlama = await loadLlama(candidate, false, "never");
                if (gpuLlama.gpu !== false) {
                  await disposeWithTimeout("CPU llama runtime", () => llama.dispose());
                  llama = gpuLlama;
                  break;
                }
                await disposeWithTimeout(`${candidate} probe runtime`, () => gpuLlama.dispose());
              } catch {
                failedGpuInitModes.add(candidate);
              }
            }
          }
        } catch (err) {
          // GPU backend (e.g. Vulkan/CUDA on headless/driverless machines) can throw at init.
          // Fall back to CPU so qmd still works, and cache the failure to avoid repeated
          // expensive native build/probe attempts in this process.
          failedGpuInitModes.add(gpuMode);
          process.stderr.write(
            `QMD Warning: GPU init failed${gpuMode === "auto" ? "" : ` for QMD_LLAMA_GPU=${gpuMode}`} (${err instanceof Error ? err.message : String(err)}), falling back to CPU.\n`
          );
          llama = await loadCpuCompatibleLlama();
        }
      }

      if (llama.gpu === false && !noGpuAccelerationWarningShown) {
        noGpuAccelerationWarningShown = true;
        process.stderr.write(
          "QMD Warning: no GPU acceleration, running on CPU (slow). Run 'qmd doctor' for device diagnostics.\n"
        );
      }
      this.llama = llama;
    }
    return this.llama;
  }

  private isCpuOffloadForced(): boolean {
    return isCpuModeRequested();
  }

  private modelLoadOptions(modelPath: string): { modelPath: string; gpuLayers?: number } {
    return {
      modelPath,
      ...(this.isCpuOffloadForced() ? { gpuLayers: 0 } : {}),
    };
  }

  /**
   * Resolve a model URI to a local path, downloading if needed.
   * Validates the downloaded file is actually a GGUF model (not an HTML error page
   * from a proxy or firewall).
   */
  private async resolveModel(modelUri: string): Promise<string> {
    this.ensureModelCacheDir();
    // resolveModelFile handles HF URIs and downloads to the cache dir
    const { resolveModelFile } = await loadNodeLlamaCpp();
    const modelPath = await resolveModelFile(modelUri, resolveModelFileArgs(this.modelCacheDir));
    validateGgufFile(modelPath, modelUri);
    return modelPath;
  }

  /**
   * Load embedding model (lazy)
   */
  private async ensureEmbedModel(): Promise<LlamaModel> {
    if (this.embedModel) {
      return this.embedModel;
    }
    if (this.embedModelLoadPromise) {
      return await this.embedModelLoadPromise;
    }

    this.embedModelLoadPromise = (async () => {
      const llama = await this.ensureLlama();
      const modelPath = await this.resolveModel(this.embedModelUri);
      const model = await llama.loadModel(this.modelLoadOptions(modelPath));
      this.embedModel = model;
      this.embedModelPath = modelPath;
      // Model loading counts as activity - ping to keep alive
      this.touchActivity();
      return model;
    })();

    try {
      return await this.embedModelLoadPromise;
    } finally {
      // Keep the resolved model cached; clear only the in-flight promise.
      this.embedModelLoadPromise = null;
    }
  }

  /**
   * Compute how many parallel contexts to create.
   *
   * GPU: constrained by VRAM (25% of free, capped at 8).
   * CPU: constrained by cores. Splitting threads across contexts enables
   *      true parallelism (each context runs on its own cores). Use at most
   *      half the math cores, with at least 4 threads per context.
   */
  private async computeParallelism(perContextMB: number, reserveMB = 0): Promise<number> {
    const llama = await this.ensureLlama();

    if (!this.isCpuOffloadForced() && llama.gpu) {
      try {
        const vram = await llama.getVramState();
        const freeMB = vram.free / (1024 * 1024);
        const computed = computeGpuContextPoolSize({ freeMB, perContextMB, reserveMB });
        return resolveSafeParallelism({ gpu: llama.gpu, computed });
      } catch {
        return resolveSafeParallelism({ gpu: llama.gpu, computed: 2 });
      }
    }

    // CPU: split cores across contexts. At least 4 threads per context.
    const cores = llama.cpuMathCores || 4;
    const maxContexts = Math.floor(cores / 4);
    const computed = Math.max(1, Math.min(4, maxContexts));
    return resolveSafeParallelism({ gpu: false, computed });
  }

  /**
   * Get the number of threads each context should use, given N parallel contexts.
   * Splits available math cores evenly across contexts.
   */
  private async threadsPerContext(parallelism: number): Promise<number> {
    const llama = await this.ensureLlama();
    if (!this.isCpuOffloadForced() && llama.gpu) return 0; // GPU: let the library decide
    const cores = llama.cpuMathCores || 4;
    return Math.max(1, Math.floor(cores / parallelism));
  }

  /**
   * Load embedding contexts (lazy). Creates multiple for parallel embedding.
   * Uses promise guard to prevent concurrent context creation race condition.
   */
  private embedContextsCreatePromise: Promise<LlamaEmbeddingContext[]> | null = null;

  private async ensureEmbedContexts(): Promise<LlamaEmbeddingContext[]> {
    if (this.embedContexts.length > 0) {
      this.touchActivity();
      return this.embedContexts;
    }

    if (this.embedContextsCreatePromise) {
      return await this.embedContextsCreatePromise;
    }

    this.embedContextsCreatePromise = (async () => {
      const model = await this.ensureEmbedModel();
      // Per-context cost depends on the loaded GGUF. The old hardcoded 150 MB
      // figure was measured for nomic-embed; Qwen3-Embedding-0.6B is ~1190 MB
      // and opening 8 of those exhausted VRAM so the reranker could not load (#799).
      let perContextMB = BASELINE_EMBED_CONTEXT_MB;
      if (this.embedModelPath) {
        try {
          perContextMB = estimateEmbedContextMB({
            modelBytes: statSync(this.embedModelPath).size,
            contextSize: LlamaCpp.EMBED_CONTEXT_SIZE,
          });
        } catch {
          // Keep the baseline if the file cannot be stat'd.
        }
      }
      const n = await this.computeParallelism(perContextMB, EMBED_POOL_RERANK_RESERVE_MB);
      const threads = await this.threadsPerContext(n);
      for (let i = 0; i < n; i++) {
        try {
          this.embedContexts.push(await model.createEmbeddingContext({
            contextSize: LlamaCpp.EMBED_CONTEXT_SIZE,
            // Pooled embeddings need the full sequence in one evaluation batch.
            batchSize: LlamaCpp.EMBED_CONTEXT_SIZE,
            ...(threads > 0 ? { threads } : {}),
          }));
        } catch {
          if (this.embedContexts.length === 0) throw new Error("Failed to create any embedding context");
          break;
        }
      }
      this.touchActivity();
      return this.embedContexts;
    })();

    try {
      return await this.embedContextsCreatePromise;
    } finally {
      this.embedContextsCreatePromise = null;
    }
  }

  /**
   * Get a single embed context (for single-embed calls). Uses first from pool.
   */
  private async ensureEmbedContext(): Promise<LlamaEmbeddingContext> {
    const contexts = await this.ensureEmbedContexts();
    return contexts[0]!;
  }

  /**
   * Load generation model (lazy) - context is created fresh per call
   */
  private async ensureGenerateModel(): Promise<LlamaModel> {
    if (!this.generateModel) {
      if (this.generateModelLoadPromise) {
        return await this.generateModelLoadPromise;
      }

      this.generateModelLoadPromise = (async () => {
        const llama = await this.ensureLlama();
        const modelPath = await this.resolveModel(this.generateModelUri);
        const model = await llama.loadModel(this.modelLoadOptions(modelPath));
        this.generateModel = model;
        return model;
      })();

      try {
        await this.generateModelLoadPromise;
      } finally {
        this.generateModelLoadPromise = null;
      }
    }
    this.touchActivity();
    if (!this.generateModel) {
      throw new Error("Generate model not loaded");
    }
    return this.generateModel;
  }

  /**
   * Load rerank model (lazy)
   */
  private async ensureRerankModel(): Promise<LlamaModel> {
    if (this.rerankModel) {
      return this.rerankModel;
    }
    if (this.rerankModelLoadPromise) {
      return await this.rerankModelLoadPromise;
    }

    this.rerankModelLoadPromise = (async () => {
      const llama = await this.ensureLlama();
      const modelPath = await this.resolveModel(this.rerankModelUri);
      const model = await llama.loadModel(this.modelLoadOptions(modelPath));
      this.rerankModel = model;
      // Model loading counts as activity - ping to keep alive
      this.touchActivity();
      return model;
    })();

    try {
      return await this.rerankModelLoadPromise;
    } finally {
      this.rerankModelLoadPromise = null;
    }
  }

  /**
   * Load rerank contexts (lazy). Creates multiple contexts for parallel ranking.
   * Each context has its own sequence, so they can evaluate independently.
   *
   * VRAM per context is governed by contextSize alone —
   * LlamaRankingContextOptions has no flashAttention option.
   */
  // Qwen3 reranker template adds ~200 tokens overhead (system prompt, tags, etc.)
  // Default 2048 was too small for longer documents (e.g. session transcripts,
  // CJK text, or large markdown files) — callers hit "input lengths exceed
  // context size" errors even after truncation because the overhead estimate
  // was insufficient.  4096 comfortably fits the largest real-world chunks
  // while staying well below the 40 960-token auto size.
  // Override with QMD_RERANK_CONTEXT_SIZE env var if you need more headroom.
  private static readonly RERANK_CONTEXT_SIZE_DEFAULT = 4096;
  // Shrink-under-pressure fallback when free VRAM cannot fit the default.
  private static readonly RERANK_CONTEXT_SIZE_TIGHT = 2048;
  // Threshold below which we shrink to the tight size.  The default 4096
  // context budgets ~1.15 GB under the cost model below; the remaining ~350 MB
  // of the threshold is margin for the rerank model and concurrent
  // allocations.  Picked empirically — see the cost model below.
  private static readonly RERANK_VRAM_SHRINK_THRESHOLD_MB = 1500;
  // Cost model: budget 0.28 MB per token for a rerank context with flash
  // attention (1,147 MB at 4096, 573 MB at 2048).  Measured with
  // node-llama-cpp 3.22.3 on an RTX 3090 Ti, a context holds 526 MiB (4096)
  // and 300 MiB (2048) after first use, so the budget is conservative.  Used by
  // `computeParallelism` to budget each context's VRAM footprint against
  // the actual chosen size, not a constant that assumed 2048.
  private static readonly RERANK_CTX_MB_PER_TOKEN = 0.28;

  // Tracks the size actually used to allocate the live rerank contexts.
  // `rerankImpl` needs this to compute the truncation budget against the
  // real allocation, not a static guess.  Cleared whenever the contexts
  // are torn down so the next `ensureRerankContexts` call re-probes VRAM.
  private rerankContextSize: number | null = null;

  /**
   * Pick a rerank context size that fits available VRAM.
   *
   * Order:
   * 1. `QMD_RERANK_CONTEXT_SIZE` env override — always wins, no probe.
   * 2. CPU mode (CPU offload forced or no GPU) — keeps the 4096 default
   *    since CPU RAM is plentiful and the cost model doesn't apply.
   * 3. GPU probe — query `getVramState`, shrink to 2048 when free VRAM
   *    is below the threshold.  A probe failure conservatively falls
   *    back to the 4096 default (caller's existing reclaim/retry path
   *    will catch a VRAM-too-tight allocation).
   */
  private async resolveRerankContextSize(): Promise<number> {
    const envValue = parseInt(process.env.QMD_RERANK_CONTEXT_SIZE ?? "", 10);
    if (Number.isFinite(envValue) && envValue > 0) return envValue;
    const llama = await this.ensureLlama();
    if (this.isCpuOffloadForced() || !llama.gpu) {
      return LlamaCpp.RERANK_CONTEXT_SIZE_DEFAULT;
    }
    try {
      const vram = await llama.getVramState();
      const freeMB = vram.free / (1024 * 1024);
      return freeMB < LlamaCpp.RERANK_VRAM_SHRINK_THRESHOLD_MB
        ? LlamaCpp.RERANK_CONTEXT_SIZE_TIGHT
        : LlamaCpp.RERANK_CONTEXT_SIZE_DEFAULT;
    } catch {
      return LlamaCpp.RERANK_CONTEXT_SIZE_DEFAULT;
    }
  }

  private static readonly EMBED_CONTEXT_SIZE: number = (() => {
    const v = parseInt(process.env.QMD_EMBED_CONTEXT_SIZE ?? "", 10);
    return Number.isFinite(v) && v > 0 ? v : 2048;
  })();
  private async ensureRerankContexts(): Promise<Awaited<ReturnType<LlamaModel["createRankingContext"]>>[]> {
    if (this.rerankContexts.length > 0) {
      this.touchActivity();
      return this.rerankContexts;
    }

    if (this.rerankContextsCreatePromise) {
      return await this.rerankContextsCreatePromise;
    }

    // Same mutex as ensureEmbedContexts: two overlapping query/rerank calls on a
    // cold MCP server both saw length === 0, both created ranking contexts, and
    // the inactivity timer disposed the loser → "Object is disposed" (#682).
    this.rerankContextsCreatePromise = (async () => {
      this.touchActivity();
      const model = await this.ensureRerankModel();
      const contextSize = await this.resolveRerankContextSize();
      this.rerankContextSize = contextSize;
      // perContextMB derives from the *actual* chosen size, so parallelism
      // is budgeted for the 4096 default and the 2048 fallback alike.
      const perContextMB = Math.ceil(contextSize * LlamaCpp.RERANK_CTX_MB_PER_TOKEN);
      const n = Math.min(await this.computeParallelism(perContextMB), 4);
      const threads = await this.threadsPerContext(n);
      for (let i = 0; i < n; i++) {
        try {
          this.rerankContexts.push(await model.createRankingContext({
            contextSize,
            ...(threads > 0 ? { threads } : {}),
          }));
        } catch (error) {
          if (this.rerankContexts.length === 0) {
            // In low-VRAM mode a VRAM failure must propagate so withReclaim
            // can evict heavies and retry instead of silently degrading.
            if (this.lowVram && isInsufficientVramError(error)) throw error;
            // Surface the underlying failure (e.g. out of VRAM). A previous
            // "retry without flash attention" path was dead: ranking contexts
            // never accepted that option, so the retry repeated identical
            // arguments and the real error was discarded.
            const detail = error instanceof Error ? error.message : String(error);
            console.warn(
              `Reranker unavailable — skipping reranking (${detail}). ` +
              "Use --no-rerank to silence this warning.",
            );
            return [];
          }
          // At least one context exists — continue with reduced parallelism.
          break;
        }
      }
      this.touchActivity();
      return this.rerankContexts;
    })();

    try {
      return await this.rerankContextsCreatePromise;
    } finally {
      this.rerankContextsCreatePromise = null;
    }
  }

  // ==========================================================================
  // Tokenization
  // ==========================================================================

  /**
   * Tokenize text using the embedding model's tokenizer
   * Returns tokenizer tokens (opaque type from node-llama-cpp)
   */
  async tokenize(text: string): Promise<readonly LlamaToken[]> {
    return this.withOperationLease(async () => {
      await this.ensureEmbedContext();  // Ensure model is loaded
      if (!this.embedModel) {
        throw new Error("Embed model not loaded");
      }
      return this.embedModel.tokenize(text);
    });
  }

  /**
   * Count tokens in text using the embedding model's tokenizer
   */
  async countTokens(text: string): Promise<number> {
    const tokens = await this.tokenize(text);
    return tokens.length;
  }

  /**
   * Detokenize token IDs back to text
   */
  async detokenize(tokens: readonly LlamaToken[]): Promise<string> {
    return this.withOperationLease(async () => {
      await this.ensureEmbedContext();
      if (!this.embedModel) {
        throw new Error("Embed model not loaded");
      }
      return this.embedModel.detokenize(tokens);
    });
  }

  // ==========================================================================
  // Core API methods
  // ==========================================================================

  /**
   * Truncate text to fit within the embedding model's context window.
   * Uses the model's own tokenizer for accurate token counting, then
   * detokenizes back to text if truncation is needed.
   * Returns the (possibly truncated) text and whether truncation occurred.
   */
  private resolveEmbedTokenLimit(): number {
    const trainedContextSize = this.embedModel?.trainContextSize;
    if (typeof trainedContextSize === "number" && Number.isFinite(trainedContextSize) && trainedContextSize > 0) {
      return Math.max(1, Math.min(LlamaCpp.EMBED_CONTEXT_SIZE, trainedContextSize));
    }
    return LlamaCpp.EMBED_CONTEXT_SIZE;
  }

  private async truncateToContextSize(
    text: string
  ): Promise<{ text: string; truncated: boolean; limit: number }> {
    if (!this.embedModel) return { text, truncated: false, limit: LlamaCpp.EMBED_CONTEXT_SIZE };

    const maxTokens = this.resolveEmbedTokenLimit();
    if (maxTokens <= 0) return { text, truncated: false, limit: maxTokens };

    const tokens = this.embedModel.tokenize(text);
    if (tokens.length <= maxTokens) return { text, truncated: false, limit: maxTokens };

    // Leave a small margin (4 tokens) for BOS/EOS overhead
    const safeLimit = Math.max(1, maxTokens - 4);
    const truncatedTokens = tokens.slice(0, safeLimit);
    const truncatedText = this.embedModel.detokenize(truncatedTokens);
    return { text: truncatedText, truncated: true, limit: maxTokens };
  }

  async embed(text: string, options: EmbedOptions = {}): Promise<EmbeddingResult | null> {
    // Remote embedding is an in-flight operation too: dispose()/close must not
    // proceed while the HTTP request and its result mapping are pending.
    if (this.remoteEmbedder) {
      return this.withOperationLease(async () => (await this.embedRemote([text], options))[0]!);
    }

    return this.withOperationLease(async () => {
      // Ping activity at start to keep models alive during this operation
      this.touchActivity();

      try {
        return await this.withReclaim("embed", () => this.embedImpl(text, options));
      } catch (error) {
        console.error("Embedding error:", error);
        return null;
      }
    });
  }

  private async embedImpl(text: string, options: EmbedOptions): Promise<EmbeddingResult> {
    const context = await this.ensureEmbedContext();

    // Guard: truncate text that exceeds model context window to prevent GGML crash
    const { text: safeText, truncated, limit } = await this.truncateToContextSize(text);
    if (truncated) {
      console.warn(`⚠ Text truncated to fit embedding context (${limit} tokens)`);
    }

    const embedding = await context.getEmbeddingFor(safeText);

    return {
      embedding: Array.from(embedding.vector),
      model: options.model ?? this.embedModelUri,
    };
  }

  /**
   * Batch embed multiple texts efficiently
   * Uses Promise.all for parallel embedding - node-llama-cpp handles batching internally
   */
  async embedBatch(texts: string[], options: EmbedOptions = {}): Promise<(EmbeddingResult | null)[]> {
    if (this.remoteEmbedder) return this.withOperationLease(() => this.embedRemote(texts, options));
    if (this._ciMode) throw new Error("LLM operations are disabled in CI (set CI=true)");
    if (texts.length === 0) return [];

    return this.withOperationLease(() => this.embedBatchOnContexts(texts, options));
  }

  /**
   * Body of embedBatch, run under an operation lease: the pooled contexts it
   * borrows cannot be disposed by an idle unload until it returns.
   */
  private async embedBatchOnContexts(
    texts: string[],
    options: EmbedOptions
  ): Promise<(EmbeddingResult | null)[]> {
    // Ping activity at start to keep models alive during this operation
    this.touchActivity();

    try {
      return await this.withReclaim("embed", () => this.embedBatchImpl(texts, options));
    } catch (error) {
      console.error("Batch embedding error:", error);
      return texts.map(() => null);
    }
  }

  private async embedBatchImpl(texts: string[], options: EmbedOptions): Promise<(EmbeddingResult | null)[]> {
    const contexts = await this.ensureEmbedContexts();
    const n = contexts.length;

    if (n === 1) {
      // Single context: sequential (no point splitting)
      const context = contexts[0]!;
      const embeddings: ({ embedding: number[]; model: string } | null)[] = [];
      for (const text of texts) {
        try {
          const { text: safeText, truncated, limit } = await this.truncateToContextSize(text);
          if (truncated) {
            console.warn(`⚠ Batch text truncated to fit embedding context (${limit} tokens)`);
          }
          const embedding = await context.getEmbeddingFor(safeText);
          this.touchActivity();
          embeddings.push({ embedding: Array.from(embedding.vector), model: options.model ?? this.embedModelUri });
        } catch (err) {
          console.error("Embedding error for text:", err);
          embeddings.push(null);
        }
      }
      return embeddings;
    }

    // Multiple contexts: split texts across contexts for parallel evaluation
    const chunkSize = Math.ceil(texts.length / n);
    const chunks = Array.from({ length: n }, (_, i) =>
      texts.slice(i * chunkSize, (i + 1) * chunkSize)
    );

    const chunkResults = await Promise.all(
      chunks.map(async (chunk, i) => {
        const ctx = contexts[i]!;
        const results: (EmbeddingResult | null)[] = [];
        for (const text of chunk) {
          try {
            const { text: safeText, truncated, limit } = await this.truncateToContextSize(text);
            if (truncated) {
              console.warn(`⚠ Batch text truncated to fit embedding context (${limit} tokens)`);
            }
            const embedding = await ctx.getEmbeddingFor(safeText);
            this.touchActivity();
            results.push({ embedding: Array.from(embedding.vector), model: options.model ?? this.embedModelUri });
          } catch (err) {
            console.error("Embedding error for text:", err);
            results.push(null);
          }
        }
        return results;
      })
    );

    return chunkResults.flat();
  }

  async generate(prompt: string, options: GenerateOptions = {}): Promise<GenerateResult | null> {
    if (this._ciMode) throw new Error("LLM operations are disabled in CI (set CI=true)");
    return this.withOperationLease(() => this.generateOnContext(prompt, options));
  }

  /** Body of generate(), run under an operation lease. */
  private async generateOnContext(prompt: string, options: GenerateOptions): Promise<GenerateResult | null> {
    // Ping activity at start to keep models alive during this operation
    this.touchActivity();

    // Ensure model is loaded
    await this.ensureGenerateModel();

    // Create fresh context -> sequence -> session for each call
    const context = await this.generateModel!.createContext();
    const sequence = context.getSequence();
    const { LlamaChatSession } = await loadNodeLlamaCpp();
    const session = new LlamaChatSession({ contextSequence: sequence });

    const maxTokens = options.maxTokens ?? 150;
    // Qwen3 recommends temp=0.7, topP=0.8, topK=20 for non-thinking mode
    // DO NOT use greedy decoding (temp=0) - causes repetition loops
    const temperature = options.temperature ?? 0.7;

    let result = "";
    try {
      await session.prompt(prompt, {
        maxTokens,
        temperature,
        topK: 20,
        topP: 0.8,
        onTextChunk: (text: string) => {
          result += text;
        },
      });

      return {
        text: result,
        model: this.generateModelUri,
        done: true,
      };
    } finally {
      // Sequence dispose is async as of node-llama-cpp 3.20; await it before the parent context.
      await disposeSequenceThenContext(sequence, context);
    }
  }

  async modelExists(modelUri: string): Promise<ModelInfo> {
    if (isRemoteEmbedModel(modelUri) || modelUri.startsWith("remote-openai:") || isJevModel(modelUri) || modelUri.startsWith("remote-typesafe:")) {
      return { name: modelUri, exists: false }; // configured, not a verified local model
    }
    // For HuggingFace URIs, we assume they exist
    // For local paths, check if file exists
    if (modelUri.startsWith("hf:")) {
      return { name: modelUri, exists: true };
    }

    const exists = existsSync(modelUri);
    return {
      name: modelUri,
      exists,
      path: exists ? modelUri : undefined,
    };
  }

  // ==========================================================================
  // High-level abstractions
  // ==========================================================================

  async expandQuery(query: string, options: { context?: string, includeLexical?: boolean } = {}): Promise<Queryable[]> {
    if (!this.lowVram) {
      return this.expandQueryImpl(query, options);
    }
    // Low-VRAM: serialize and dispose the generate model after each call so
    // peak VRAM stays bounded. Concurrent callers queue through generateChain.
    // withReclaim retries if loading generate or creating its context fails
    // for lack of VRAM: it drains the rerank chain and disposes rerank, then
    // retries. When every attempt fails, expansion degrades to the plain
    // query, as it does outside low-VRAM mode.
    const next = this.generateChain.then(async () => {
      try {
        return await this.withReclaim("generate", () => this.expandQueryImpl(query, options));
      } catch (error) {
        if (!isInsufficientVramError(error)) throw error;
        console.error("Structured query expansion failed:", error);
        return LlamaCpp.plainQueryExpansion(query, options.includeLexical ?? true);
      } finally {
        await this.disposeGenerateModel();
      }
    });
    this.generateChain = next.catch(() => undefined);
    return next as Promise<Queryable[]>;
  }

  private async expandQueryImpl(query: string, options: { context?: string, includeLexical?: boolean } = {}): Promise<Queryable[]> {
    if (this._ciMode) throw new Error("LLM operations are disabled in CI (set CI=true)");
    return this.withOperationLease(() => this.expandQueryOnContext(query, options));
  }

  /** Body of expandQuery(), run under an operation lease. */
  private async expandQueryOnContext(
    query: string,
    options: { context?: string, includeLexical?: boolean }
  ): Promise<Queryable[]> {
    // Ping activity at start to keep models alive during this operation
    this.touchActivity();

    const llama = await this.ensureLlama();
    await this.ensureGenerateModel();

    const includeLexical = options.includeLexical ?? true;
    const context = options.context;

    // The expansion prompt consumes ONLY the query text. Caller intent is
    // free-form meta-language that the expansion model reproduced verbatim as
    // lex/vec sub-queries — degenerate terms that match nothing. Intent still
    // shapes retrieval where it belongs: the reranker query prefix and
    // keyword-based chunk/snippet selection.
    const prompt = `/no_think Expand this search query: ${query}`;

    // Set up inside the try so any failure (grammar creation, context
    // allocation/VRAM, session prompt) falls back to the original query
    // instead of propagating and failing the caller's operation. In low-VRAM
    // mode a VRAM failure propagates instead, so withReclaim can evict heavies
    // and retry.
    let genContext: Awaited<ReturnType<LlamaModel["createContext"]>> | undefined;
    let sequence: { dispose: () => void | Promise<void> } | undefined;
    try {
      const grammar = await llama.createGrammar({
        grammar: `
        root ::= line+
        line ::= type ": " content "\\n"
        type ::= "lex" | "vec" | "hyde"
        content ::= [^\\n]+
      `
      });

      // Create a bounded context for expansion to prevent large default VRAM allocations.
      genContext = await this.generateModel!.createContext({
        contextSize: this.expandContextSize,
      });
      sequence = genContext.getSequence();
      const { LlamaChatSession } = await loadNodeLlamaCpp();
      const session = new LlamaChatSession({ contextSequence: sequence });

      // Qwen3 recommended settings for non-thinking mode:
      // temp=0.7, topP=0.8, topK=20, presence_penalty for repetition
      // DO NOT use greedy decoding (temp=0) - causes infinite loops
      const result = await session.prompt(prompt, {
        grammar,
        maxTokens: 600,
        temperature: 0.7,
        topK: 20,
        topP: 0.8,
        repeatPenalty: {
          lastTokens: 64,
          presencePenalty: 0.5,
        },
      });

      const lines = result.trim().split("\n");
      const queryLower = query.toLowerCase();
      const queryTerms = queryLower.replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean);

      const hasQueryTerm = (text: string): boolean => {
        const lower = text.toLowerCase();
        if (queryTerms.length === 0) return true;
        return queryTerms.some(term => lower.includes(term));
      };

      const queryables: Queryable[] = lines.map(line => {
        const colonIdx = line.indexOf(":");
        if (colonIdx === -1) return null;
        const type = line.slice(0, colonIdx).trim();
        if (type !== 'lex' && type !== 'vec' && type !== 'hyde') return null;
        const text = line.slice(colonIdx + 1).trim();
        if (!hasQueryTerm(text)) return null;
        return { type: type as QueryType, text };
      }).filter((q): q is Queryable => q !== null);

      // Filter out lex entries if not requested
      const filtered = includeLexical ? queryables : queryables.filter(q => q.type !== 'lex');
      if (filtered.length > 0) return filtered;

      const fallback: Queryable[] = [
        { type: 'hyde', text: `Information about ${query}` },
        { type: 'lex', text: query },
        { type: 'vec', text: query },
      ];
      return includeLexical ? fallback : fallback.filter(q => q.type !== 'lex');
    } catch (error) {
      if (this.lowVram && isInsufficientVramError(error)) throw error;
      console.error("Structured query expansion failed:", error);
      return LlamaCpp.plainQueryExpansion(query, includeLexical);
    } finally {
      if (genContext) await disposeSequenceThenContext(sequence, genContext);
    }
  }

  private static plainQueryExpansion(query: string, includeLexical: boolean): Queryable[] {
    const fallback: Queryable[] = [{ type: 'vec', text: query }];
    if (includeLexical) fallback.unshift({ type: 'lex', text: query });
    return fallback;
  }

  // Qwen3 reranker chat template overhead (system prompt, tags, separators).
  // Measured at ~350 tokens on real queries; use 512 as a safe upper bound so
  // the truncation budget never lets a document slip past the context limit.
  private static readonly RERANK_TEMPLATE_OVERHEAD = 512;
  private static readonly RERANK_TARGET_DOCS_PER_CONTEXT = 10;

  async rerank(
    query: string,
    documents: RerankDocument[],
    options: RerankOptions = {}
  ): Promise<RerankResult> {
    const jevReranker = this.jevReranker;
    if (jevReranker) {
      // Same lease discipline as the local path: the pending HTTP request and
      // its result mapping must finish before dispose() tears anything down.
      return this.withOperationLease(async () => {
        if (options.model !== undefined && options.model !== this.rerankModelName) {
          throw new Error("TypeSafe rerank model override does not match configured identity");
        }
        return jevReranker.rerank(query, documents, options.signal);
      });
    }
    if (!this.lowVram) {
      return this.rerankImpl(query, documents, options);
    }
    // Low-VRAM: serialize and dispose the rerank model after each call.
    // withReclaim retries once if loading rerank fails for lack of VRAM:
    // it drains the generate chain and disposes generate, then retries.
    const next = this.rerankChain.then(async () => {
      try {
        return await this.withReclaim("rerank", () => this.rerankImpl(query, documents, options));
      } finally {
        await this.disposeRerankModel();
      }
    });
    this.rerankChain = next.catch(() => undefined);
    return next as Promise<RerankResult>;
  }

  private async rerankImpl(
    query: string,
    documents: RerankDocument[],
    options: RerankOptions = {}
  ): Promise<RerankResult> {
    if (this._ciMode) throw new Error("LLM operations are disabled in CI (set CI=true)");
    return this.withOperationLease(() => this.rerankOnContexts(query, documents));
  }

  /** Body of rerank(), run under an operation lease. */
  private async rerankOnContexts(query: string, documents: RerankDocument[]): Promise<RerankResult> {
    // Ping activity at start to keep models alive during this operation
    this.touchActivity();
    const contexts = await this.ensureRerankContexts();

    if (contexts.length === 0) {
      return {
        results: documents.map((d, index) => ({ ...d, score: 0.5, index })),
        model: "fallback",
      };
    }
    const model = await this.ensureRerankModel();

    // Truncate documents that would exceed the rerank context size.
    // Budget = contextSize - template overhead - query tokens.
    // The size matches whatever `ensureRerankContexts` actually allocated
    // (`resolveRerankContextSize` may have shrunk it under VRAM pressure),
    // so the budget never under-truncates relative to the live context.
    const queryTokens = model.tokenize(query).length;
    const contextSize = this.rerankContextSize ?? LlamaCpp.RERANK_CONTEXT_SIZE_DEFAULT;
    const maxDocTokens = contextSize - LlamaCpp.RERANK_TEMPLATE_OVERHEAD - queryTokens;
    const truncationCache = new Map<string, string>();

    const truncatedDocs = documents.map((doc) => {
      const cached = truncationCache.get(doc.text);
      if (cached !== undefined) {
        return cached === doc.text ? doc : { ...doc, text: cached };
      }

      const tokens = model.tokenize(doc.text);
      const truncatedText = tokens.length <= maxDocTokens
        ? doc.text
        : model.detokenize(tokens.slice(0, maxDocTokens));
      truncationCache.set(doc.text, truncatedText);

      if (truncatedText === doc.text) return doc;
      return { ...doc, text: truncatedText };
    });

    // Deduplicate identical effective texts before scoring.
    // This avoids redundant work for repeated chunks and fixes collisions where
    // multiple docs map to the same chunk text.
    const textToDocs = new Map<string, { file: string; index: number }[]>();
    truncatedDocs.forEach((doc, index) => {
      const existing = textToDocs.get(doc.text);
      if (existing) {
        existing.push({ file: doc.file, index });
      } else {
        textToDocs.set(doc.text, [{ file: doc.file, index }]);
      }
    });

    // Extract just the text for ranking
    const texts = Array.from(textToDocs.keys());

    // Split documents across contexts for parallel evaluation.
    // Each context has its own sequence with a lock, so parallelism comes
    // from multiple contexts evaluating different chunks simultaneously.
    const activeContextCount = Math.max(
      1,
      Math.min(
        contexts.length,
        Math.ceil(texts.length / LlamaCpp.RERANK_TARGET_DOCS_PER_CONTEXT)
      )
    );
    const activeContexts = contexts.slice(0, activeContextCount);
    const chunkSize = Math.ceil(texts.length / activeContexts.length);
    const chunks = Array.from({ length: activeContexts.length }, (_, i) =>
      texts.slice(i * chunkSize, (i + 1) * chunkSize)
    ).filter(chunk => chunk.length > 0);

    const allScores = await Promise.all(
      chunks.map((chunk, i) => activeContexts[i]!.rankAll(query, chunk))
    );

    // Reassemble scores in original order and sort
    const flatScores = allScores.flat();
    const ranked = texts
      .map((text, i) => ({ document: text, score: flatScores[i]! }))
      .sort((a, b) => b.score - a.score);

    // Map back to our result format.
    const results: RerankDocumentResult[] = [];
    for (const item of ranked) {
      const docInfos = textToDocs.get(item.document) ?? [];
      for (const docInfo of docInfos) {
        results.push({
          file: docInfo.file,
          score: item.score,
          index: docInfo.index,
        });
      }
    }

    return {
      results,
      model: this.rerankModelUri,
    };
  }

  /**
   * Get device/GPU info for status display.
   * Initializes llama if not already done.
   */
  async getDeviceInfo(options: { allowBuild?: boolean } = {}): Promise<{
    gpu: string | false;
    gpuOffloading: boolean;
    gpuDevices: string[];
    vram?: { total: number; used: number; free: number };
    cpuCores: number;
  }> {
    return this.withOperationLease(async () => {
      const llama = await this.ensureLlama(options.allowBuild ?? true);
      const cpuForced = this.isCpuOffloadForced();
      const gpuDevices = cpuForced ? [] : await llama.getGpuDeviceNames();
      let vram: { total: number; used: number; free: number } | undefined;
      if (!cpuForced && llama.gpu) {
        try {
          const state = await llama.getVramState();
          vram = { total: state.total, used: state.used, free: state.free };
        } catch { /* no vram info */ }
      }
      return {
        gpu: cpuForced ? false : llama.gpu,
        gpuOffloading: !cpuForced && llama.supportsGpuOffloading,
        gpuDevices,
        vram,
        cpuCores: llama.cpuMathCores,
      };
    });
  }

  /**
   * Wrap a heavy-model operation so that, in lowVram mode, an insufficient-VRAM
   * failure triggers a one-shot recovery: drain the OTHER models' chains (so
   * their in-flight callers complete their own finally-dispose), dispose those
   * models defensively, then retry the operation once.
   *
   * The `needs` argument names which model the operation requires — we never
   * dispose or await our own chain. `"generate"` (used by expandQuery) frees
   * rerank; `"rerank"` (used by rerank) frees generate; `"embed"` frees both,
   * since embed doesn't sit on either chain.
   *
   * Awaiting our own chain would deadlock — we're already inside its current
   * link. The `needs` discrimination prevents that.
   *
   * Outside lowVram mode, this is a pass-through.
   */
  private async withReclaim<T>(needs: "embed" | "generate" | "rerank", fn: () => Promise<T>): Promise<T> {
    if (!this.lowVram) return fn();
    try {
      return await fn();
    } catch (error) {
      if (!isInsufficientVramError(error)) throw error;
      await this.reclaimNonNeededHeavies(needs);
      try {
        return await fn();
      } catch (retryError) {
        if (!isInsufficientVramError(retryError)) throw retryError;
        // Second pass: the embed model is the only heavy weight we held back
        // on pass one. Drop it now (308 MiB of weights) and try once more. Skip when the
        // caller is embed itself — it cannot make progress without the model.
        if (needs === "embed") throw retryError;
        await this.bestEffort(() => this.disposeEmbedModel(), "disposeEmbedModel");
        return await fn();
      }
    }
  }

  /**
   * First-pass reclaim: drop everything that isn't what the caller needs.
   * Generate + rerank models go entirely; embed contexts are released but
   * the embed model is kept (small, and reload cost dominates the win on
   * cards with plenty of headroom). The embed-model evict is the second-
   * pass escalation in `withReclaim`.
   *
   * Each dispose runs best-effort: a failure is logged but does not skip
   * the remaining disposes or abort the retry. A retry against a partially
   * reclaimed state is still more likely to succeed than no retry at all,
   * and the original VRAM error is more informative than a dispose error.
   */
  private async reclaimNonNeededHeavies(needs: "embed" | "generate" | "rerank"): Promise<void> {
    const drains: Promise<unknown>[] = [];
    const disposes: { label: string; fn: () => Promise<void> }[] = [];
    if (needs !== "generate") {
      drains.push(this.generateChain);
      disposes.push({ label: "disposeGenerateModel", fn: () => this.disposeGenerateModel() });
    }
    if (needs !== "rerank") {
      drains.push(this.rerankChain);
      disposes.push({ label: "disposeRerankModel", fn: () => this.disposeRerankModel() });
    }
    if (needs !== "embed") {
      disposes.push({ label: "disposeEmbedContexts", fn: () => this.disposeEmbedContexts() });
    }
    await Promise.allSettled(drains);
    for (const { label, fn } of disposes) {
      await this.bestEffort(fn, label);
    }
  }

  private async bestEffort(fn: () => Promise<void>, label: string): Promise<void> {
    try {
      await fn();
    } catch (error) {
      console.warn(`LlamaCpp reclaim: ${label} failed, continuing:`, error);
    }
  }

  /**
   * Dispose the generate model and reset its load promise so the next call
   * to expandQuery lazily reloads it. Only safe to call between serialized
   * expandQuery calls — the lowVram chain handles that.
   */
  private async disposeGenerateModel(): Promise<void> {
    if (this.lifecycle.isTerminal) return;
    const model = this.generateModel;
    this.generateModel = null;
    this.generateModelLoadPromise = null;
    if (model) {
      await model.dispose();
    }
  }

  /**
   * Dispose embedding contexts (68 MiB each when created, up to ~128 MiB after use) but keep the embed model
   * resident. Used by withReclaim on non-embed paths to free a few hundred MB
   * of context VRAM without paying the embed model's reload cost. The next
   * embed call lazily recreates the contexts.
   *
   * Embed has no serialization chain, so a concurrent in-flight embed could
   * be mid-call against a context we dispose here. That collision implies
   * VRAM is already exhausted (which is why withReclaim fired); the embed
   * caller's null-return contract absorbs the failure on retry.
   */
  private async disposeEmbedContexts(): Promise<void> {
    if (this.lifecycle.isTerminal) return;
    const contexts = this.embedContexts;
    this.embedContexts = [];
    this.embedContextsCreatePromise = null;
    for (const ctx of contexts) {
      await ctx.dispose();
    }
  }

  /**
   * Drop the embed model and any live contexts that depend on it. Used as
   * `withReclaim`'s second-pass escalation when first-pass eviction (which
   * keeps the embed model resident) didn't free enough VRAM. Next embed call
   * pays a one-time reload cost (~200 ms from a hot disk cache).
   */
  private async disposeEmbedModel(): Promise<void> {
    if (this.lifecycle.isTerminal) return;
    await this.disposeEmbedContexts();
    const model = this.embedModel;
    this.embedModel = null;
    this.embedModelLoadPromise = null;
    if (model) {
      await model.dispose();
    }
  }

  /**
   * Dispose the rerank model and its ranking contexts, then reset the load
   * promise. Only safe to call between serialized rerank calls.
   */
  private async disposeRerankModel(): Promise<void> {
    if (this.lifecycle.isTerminal) return;
    const contexts = this.rerankContexts;
    const model = this.rerankModel;
    this.rerankContexts = [];
    this.rerankContextSize = null;
    this.rerankModel = null;
    this.rerankModelLoadPromise = null;
    for (const ctx of contexts) {
      await ctx.dispose();
    }
    if (model) {
      await model.dispose();
    }
  }

  /**
   * Terminate the instance.
   *
   * The terminal transition is synchronous and rejects new sessions and
   * operations. Already-running operations and any idle unload already in
   * progress are then awaited to ACTUAL completion before their contexts and
   * models are destroyed, so no native object is torn down while it is still
   * in use. Resource safety wins over bounded close: a stuck operation or
   * native disposal can therefore delay termination indefinitely.
   *
   * Session leases are deliberately NOT awaited: a session callback may call
   * dispose() after its awaited operation and must not deadlock itself.
   *
   * Concurrent callers share one teardown: the first performs it, every other
   * caller awaits the same completion, so none of them continues (for example
   * to close SQLite) while resources are still being drained. Calls after
   * "disposed" resolve immediately.
   */
  async dispose(): Promise<void> {
    // Terminal transition is synchronous: new sessions/operations are rejected
    // instead of borrowing resources that are about to be destroyed, and
    // callers parked on an idle unload wake up to the terminal state.
    const terminal = this.lifecycle.beginDispose();
    if (!terminal) {
      // Another caller owns the teardown. Await the SAME completion instead of
      // returning early: a second dispose() (e.g. createStore().close()) must
      // not proceed — closing SQLite, say — while that teardown is still
      // draining an in-flight search. Calls after "disposed" resolve at once.
      await this.lifecycle.whenDisposed();
      return;
    }

    try {
      await this.teardownResources(terminal);
    } finally {
      // Always publish completion so concurrent/late callers cannot hang.
      this.lifecycle.finishDispose();
    }
  }

  /**
   * Dispose every native resource in dependency order (terminal path only).
   * The caller owns the lifecycle transition and publishes its completion.
   */
  private async teardownResources(terminal: LlamaCppDisposePlan): Promise<void> {
    // Clear inactivity timer
    if (this.inactivityTimer) {
      clearTimeout(this.inactivityTimer);
      this.inactivityTimer = null;
    }

    // Operations that were already running may still be holding contexts and
    // models; destroying those underneath the operation is what produced the
    // dispose-vs-operation race (SDK close during a search). New operations
    // are rejected, so this drains monotonically and is awaited to completion.
    await terminal.pendingOperations;

    // An idle unload that already detached its resources owns their disposal.
    // Await it to completion too: timing out here would let this routine
    // dispose a context/model while the unload is still disposing a related
    // one, or while a parked caller is about to borrow a fresh context.
    if (terminal.pendingUnload) await terminal.pendingUnload;

    // Explicitly dispose in dependency order: contexts first, then models, then llama.
    // Relying only on llama.dispose() leaves Metal resource sets alive until process
    // finalization on Apple Silicon, where ggml_metal_device_free can abort after
    // otherwise-successful CLI output (#368).
    const { embed, rerank } = this.drainContextPools();
    for (const ctx of embed) {
      await disposeWithTimeout("embedding context", () => ctx.dispose());
    }
    for (const ctx of rerank) {
      await disposeWithTimeout("rerank context", () => ctx.dispose());
    }
    this.rerankContextSize = null;

    if (this.embedModel) {
      await disposeWithTimeout("embedding model", () => this.embedModel!.dispose());
      this.embedModel = null;
      this.embedModelPath = null;
    }
    if (this.generateModel) {
      await disposeWithTimeout("generation model", () => this.generateModel!.dispose());
      this.generateModel = null;
    }
    if (this.rerankModel) {
      await disposeWithTimeout("rerank model", () => this.rerankModel!.dispose());
      this.rerankModel = null;
    }

    if (this.llama) {
      await disposeWithTimeout("llama runtime", () => this.llama!.dispose());
      this.llama = null;
    }

    // Clear any in-flight load/create promises
    this.embedModelLoadPromise = null;
    this.embedContextsCreatePromise = null;
    this.generateModelLoadPromise = null;
    this.rerankModelLoadPromise = null;
    this.rerankContextsCreatePromise = null;
    this.llamaLoadPromise = null;
  }
}

// =============================================================================
// Session Management Layer
// =============================================================================

/**
 * Error thrown when an operation is attempted on a released or aborted session.
 */
export class SessionReleasedError extends Error {
  constructor(message = "LLM session has been released or aborted") {
    super(message);
    this.name = "SessionReleasedError";
  }
}

/**
 * Scoped LLM session with automatic lifecycle management.
 * Wraps LlamaCpp methods with operation tracking and abort handling.
 *
 * The session lease is taken through the instance's lifecycle rather than a
 * per-call counter, so the instance's own inactivity timer sees every open
 * session — including one opened with withLLMSessionForLlm — and declines to
 * unload while the lease is held.
 */
class LLMSession implements ILLMSession {
  private llm: LLM;
  private lifecycle: LlmResourceLifecycle;
  private released = false;
  private abortController: AbortController;
  private maxDurationTimer: ReturnType<typeof setTimeout> | null = null;
  private name: string;

  private constructor(llm: LLM, lifecycle: LlmResourceLifecycle, options: LLMSessionOptions = {}) {
    this.llm = llm;
    this.lifecycle = lifecycle;
    this.name = options.name || "unnamed";
    this.abortController = new AbortController();

    // Link external abort signal if provided
    if (options.signal) {
      if (options.signal.aborted) {
        this.abortController.abort(options.signal.reason);
      } else {
        options.signal.addEventListener("abort", () => {
          this.abortController.abort(options.signal!.reason);
        }, { once: true });
      }
    }

    // Set up max duration timer
    const maxDuration = options.maxDuration ?? 60 * 60 * 1000; // Default 60 minutes (generous for SBC batch operations)
    if (maxDuration > 0) {
      this.maxDurationTimer = setTimeout(() => {
        this.abortController.abort(new Error(`Session "${this.name}" exceeded max duration of ${maxDuration}ms`));
      }, maxDuration);
      this.maxDurationTimer.unref(); // Don't keep process alive
    }
  }

  /**
   * Open a session against `llm`.
   *
   * Parks while an idle unload is disposing resources, so a lease is only ever
   * granted on a ready instance, and rejects once the instance terminates.
   */
  static async open(llm: LLM, options: LLMSessionOptions = {}): Promise<LLMSession> {
    const lifecycle = lifecycleFor(llm);
    await lifecycle.acquireSessionLease();
    try {
      return new LLMSession(llm, lifecycle, options);
    } catch (error) {
      // Never leak the lease if wiring the abort timer throws.
      lifecycle.releaseSessionLease();
      throw error;
    }
  }

  get isValid(): boolean {
    return !this.released && !this.abortController.signal.aborted;
  }

  get signal(): AbortSignal {
    return this.abortController.signal;
  }

  /**
   * Release the session and its lease.
   * Called automatically by withLLMSession when the callback completes.
   */
  release(): void {
    if (this.released) return;
    this.released = true;

    if (this.maxDurationTimer) {
      clearTimeout(this.maxDurationTimer);
      this.maxDurationTimer = null;
    }

    this.abortController.abort(new Error("Session released"));
    this.lifecycle.releaseSessionLease();
  }

  /**
   * Wrap an operation with tracking and abort checking.
   *
   * The operation lease is taken after the abort check and released in the
   * finally block, so a throwing or aborting operation cannot leak it and
   * strand the idle unload.
   */
  private async withOperation<T>(fn: () => Promise<T>): Promise<T> {
    if (!this.isValid) {
      throw new SessionReleasedError();
    }

    await this.lifecycle.acquireOperationLease();
    try {
      // Check abort before starting
      if (this.abortController.signal.aborted) {
        throw new SessionReleasedError(
          this.abortController.signal.reason?.message || "Session aborted"
        );
      }
      return await fn();
    } finally {
      this.lifecycle.releaseOperationLease();
    }
  }

  private operationSignal(caller?: AbortSignal): AbortSignal {
    return caller ? AbortSignal.any([this.signal, caller]) : this.signal;
  }

  async embed(text: string, options?: EmbedOptions): Promise<EmbeddingResult | null> {
    return this.withOperation(() => this.llm.embed(text, { ...options, signal: this.operationSignal(options?.signal) }));
  }

  async embedBatch(texts: string[], options?: EmbedOptions): Promise<(EmbeddingResult | null)[]> {
    return this.withOperation(() => this.llm.embedBatch(texts, { ...options, signal: this.operationSignal(options?.signal) }));
  }

  async expandQuery(
    query: string,
    options?: { context?: string; includeLexical?: boolean; intent?: string }
  ): Promise<Queryable[]> {
    return this.withOperation(() => this.llm.expandQuery(query, options));
  }

  async rerank(
    query: string,
    documents: RerankDocument[],
    options?: RerankOptions
  ): Promise<RerankResult> {
    return this.withOperation(() => this.llm.rerank(query, documents, { ...options, signal: this.operationSignal(options?.signal) }));
  }
}

/**
 * Run `fn` with a session opened on `llm`, releasing the lease even when the
 * callback throws.
 */
async function runWithSession<T>(
  llm: LLM,
  fn: (session: ILLMSession) => Promise<T>,
  options?: LLMSessionOptions
): Promise<T> {
  const session = await LLMSession.open(llm, options);
  try {
    return await fn(session);
  } finally {
    session.release();
  }
}

/**
 * Execute a function with a scoped LLM session.
 * The session provides lifecycle guarantees - resources won't be disposed mid-operation.
 *
 * @example
 * ```typescript
 * await withLLMSession(async (session) => {
 *   const expanded = await session.expandQuery(query);
 *   const embeddings = await session.embedBatch(texts);
 *   const reranked = await session.rerank(query, docs);
 *   return reranked;
 * }, { maxDuration: 10 * 60 * 1000, name: 'querySearch' });
 * ```
 */
export async function withLLMSession<T>(
  fn: (session: ILLMSession) => Promise<T>,
  options?: LLMSessionOptions
): Promise<T> {
  return runWithSession(getDefaultLLM(), fn, options);
}

/**
 * Execute a function with a scoped LLM session using a specific LlamaCpp instance.
 * Unlike withLLMSession, this does not use the global singleton.
 *
 * The session is counted on that instance's lifecycle, so its idle timer will
 * not unload resources while the session is open.
 */
export async function withLLMSessionForLlm<T>(
  llm: LLM,
  fn: (session: ILLMSession) => Promise<T>,
  options?: LLMSessionOptions
): Promise<T> {
  return runWithSession(llm, fn, options);
}

/**
 * Check if idle unload is safe for the default LLM instance: no active
 * sessions, no in-flight operations, and no lifecycle transition in progress.
 */
export function canUnloadLLM(): boolean {
  return defaultLlamaCpp === null || lifecycleFor(defaultLlamaCpp).canUnload;
}

// =============================================================================
// Darwin Metal exit-crash mitigation
// =============================================================================
//
// libggml-metal on macOS keeps allocated model memory wired via "residency
// sets" with a 180-second keep_alive timer (added in ggml-org/llama.cpp#11427).
// The process-static `std::vector<std::unique_ptr<ggml_metal_device>>`
// destructor fires during libc `exit()` → `__cxa_finalize_ranges` and asserts
// `[rsets->data count] == 0` — but the keep_alive hasn't expired, so the
// assertion fails and `ggml_abort` dumps a multi-kilobyte stack trace to
// stderr after the user-visible output. See ggml-org/llama.cpp#22593.
//
// No JS-side dispose call (`llama.dispose()`, `model.dispose()`, etc.) can
// prevent it: the static destructor runs after every JS-reachable cleanup,
// and `process.reallyExit` on Node calls libc `exit()` not `_exit()` (it
// does NOT skip C++ static destructors — verified in
// node/src/api/environment.cc).
//
// The actual fix is to disable residency sets via `GGML_METAL_NO_RESIDENCY=1`,
// which we set from `bin/qmd` before Node loads the native binding. For QMD's
// short-lived CLI workflow this has no measurable cost (subsequent calls
// don't reuse the warm mapping). The functions below report whether that
// mitigation is in effect — kept here, in the module that depends on the
// underlying resource, so doctor can answer "is the protection active?"
// without reaching into env handling directly.
//
// Setting `QMD_METAL_KEEP_RESIDENCY=1` opts back into residency sets (with
// the visible-noise consequences). The legacy `QMD_DISABLE_DARWIN_SAFE_EXIT`
// env var is accepted as a no-op alias for back-compat; it had no effect on
// Node prior to this fix.

/**
 * Whether QMD's darwin Metal exit-crash mitigation is active in this process:
 *   true  → residency sets disabled, process exit completes silently
 *   false → either non-darwin, or `QMD_METAL_KEEP_RESIDENCY=1` overrode it,
 *           in which case the libggml-metal teardown assertion may fire
 */
export function isDarwinMetalMitigationActive(): boolean {
  if (process.platform !== "darwin") return false;
  if (process.env.QMD_METAL_KEEP_RESIDENCY === "1") return false;
  return process.env.GGML_METAL_NO_RESIDENCY === "1";
}

/**
 * Compatibility shim: previous releases installed a `process.on('exit')` hook
 * that tried to skip the C++ static destructor by calling `process.reallyExit`.
 * That mechanism didn't work on Node (Environment::Exit still calls libc
 * `exit()`), so it was replaced by `GGML_METAL_NO_RESIDENCY=1` from bin/qmd.
 * Kept as a no-op for code paths that still call it; safe to remove once no
 * production launcher predates the residency-set fix.
 */
export function installDarwinExitGuard(): void {
  // Intentional no-op. See isDarwinMetalMitigationActive() for the real check.
}

/** @deprecated Replaced by isDarwinMetalMitigationActive. */
export function isDarwinExitGuardInstalled(): boolean {
  return isDarwinMetalMitigationActive();
}

// =============================================================================
// Singleton for default LlamaCpp instance
// =============================================================================

let defaultLlamaCpp: LlamaCpp | null = null;
let defaultLLM: LLM | null = null;

/**
 * Get the default LLM instance.
 * If a remote server URL is configured (via QMD_REMOTE_URL or setDefaultLLM),
 * returns a RemoteQMD; otherwise returns the local LlamaCpp instance.
 */
export function getDefaultLLM(): LLM {
  if (defaultLLM) return defaultLLM;
  // Auto-detect QMD_REMOTE_URL env var as a safety net —
  // the CLI sets defaultLLM explicitly, but SDK consumers and
  // internal callers (e.g. chunkDocumentByTokens) may reach here
  // without the CLI having run setDefaultLLM first.
  const remoteUrl = process.env.QMD_REMOTE_URL;
  if (remoteUrl) {
    const remote: LLM = new RemoteQMD({ serverUrl: remoteUrl });
    defaultLLM = remote;
    return remote;
  }
  return getDefaultLlamaCpp();
}

/**
 * Set a custom default LLM instance (remote or local).
 * When set, getDefaultLLM() will return this instead of the local LlamaCpp.
 */
export function setDefaultLLM(llm: LLM | null): void {
  defaultLLM = llm as LLM;
}

/**
 * Get the default LlamaCpp instance (creates one if needed). The LlamaCpp
 * constructor installs the darwin exit guard, so any code path that obtains
 * the singleton is protected.
 */
export function getDefaultLlamaCpp(): LlamaCpp {
  if (!defaultLlamaCpp) {
    defaultLlamaCpp = new LlamaCpp();
  }
  return defaultLlamaCpp;
}

/**
 * Set a custom default LlamaCpp instance (useful for testing). Setting a
 * non-null instance also ensures the darwin exit guard is installed — keeps
 * the invariant intact for test doubles that didn't go through the real
 * constructor.
 */
export function setDefaultLlamaCpp(llm: LlamaCpp | null): void {
  if (llm !== null) installDarwinExitGuard();
  defaultLlamaCpp = llm;
}

/**
 * Peek at the default LlamaCpp instance without instantiating one. Used by
 * doctor and lifecycle diagnostics.
 */
export function hasDefaultLlamaCpp(): boolean {
  return defaultLlamaCpp !== null;
}

/**
 * Dispose the default LlamaCpp instance if it exists.
 * Call this before process exit to prevent NAPI crashes.
 */
export async function disposeDefaultLlamaCpp(): Promise<void> {
  if (defaultLLM) {
    await defaultLLM.dispose();
    defaultLLM = null;
  }
  if (defaultLlamaCpp) {
    await defaultLlamaCpp.dispose();
    defaultLlamaCpp = null;
  }
}
