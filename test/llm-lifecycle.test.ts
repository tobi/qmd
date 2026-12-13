/**
 * llm-lifecycle.test.ts - Regression tests for the LLM resource lifecycle.
 *
 * The two race paths these cover were reproduced against the real LlamaCpp
 * methods with a controlled asynchronous context:
 *
 * 1. A session opened with withLLMSessionForLlm was invisible to the global
 *    canUnloadLLM() check, so the instance's inactivity timer disposed the
 *    context the session was using.
 * 2. A session admitted after the timer had started an async ctx.dispose()
 *    still saw the old context array and borrowed the context being disposed.
 *
 * Fake contexts/models and fake remote clients only: no GGUF files and no
 * network. The inactivity timer's decision is driven through
 * `handleInactivityTimeout()` — the exact callback the timer runs — and
 * readiness is observed by awaiting real events or by flushing the microtask
 * queue. No platform fake-timer API is used, so the file runs under both the
 * Bun and Vitest runners.
 */

import { describe, test, expect, afterEach } from "vitest";
import { availableParallelism } from "os";
import type { Llama } from "node-llama-cpp";
import {
  LlamaCpp,
  setNodeLlamaCppModuleForTest,
  withLLMSession,
  withLLMSessionForLlm,
  setDefaultLlamaCpp,
} from "../src/llm.js";

type FakeEmbedContext = {
  getEmbeddingFor: (text: string) => Promise<{ vector: Float32Array }>;
  dispose: () => Promise<void>;
};

type LlmInternals = {
  _ciMode: boolean;
  llama: unknown;
  embedContexts: FakeEmbedContext[];
  embedModel: unknown;
  generateModel: unknown;
  expandSequence: { disposed: boolean } | null;
  rerankModel: unknown;
  rerankContexts: unknown[];
  remoteEmbedder: unknown;
  jevReranker: unknown;
  touchActivity: () => void;
  handleInactivityTimeout: () => void;
  computeParallelism: (perContextMB?: number, reserveMB?: number) => Promise<number>;
  threadsPerContext: () => Promise<number>;
  ensureLlama: () => Promise<unknown>;
  ensureGenerateModel: () => Promise<unknown>;
  ensureRerankModel: () => Promise<unknown>;
  ensureRerankContexts: () => Promise<unknown[]>;
};

/**
 * Runtime check for the in-process test seam: the private lifecycle fields and
 * the methods these tests drive. LlamaCpp keeps them private, so the shape is
 * verified here instead of asserted; a rename in src/llm.ts then fails this
 * check with a named error instead of silently writing a property nothing reads.
 */
function hasLlmTestSeam(value: unknown): value is LlmInternals {
  if (typeof value !== "object" || value === null) return false;
  return (
    "_ciMode" in value &&
    "llama" in value &&
    "embedContexts" in value &&
    Array.isArray(value.embedContexts) &&
    "embedModel" in value &&
    "generateModel" in value &&
    "expandSequence" in value &&
    "rerankModel" in value &&
    "rerankContexts" in value &&
    Array.isArray(value.rerankContexts) &&
    "remoteEmbedder" in value &&
    "jevReranker" in value &&
    "touchActivity" in value &&
    typeof value.touchActivity === "function" &&
    "handleInactivityTimeout" in value &&
    typeof value.handleInactivityTimeout === "function" &&
    "computeParallelism" in value &&
    typeof value.computeParallelism === "function" &&
    "threadsPerContext" in value &&
    typeof value.threadsPerContext === "function" &&
    "ensureLlama" in value &&
    typeof value.ensureLlama === "function" &&
    "ensureGenerateModel" in value &&
    typeof value.ensureGenerateModel === "function" &&
    "ensureRerankModel" in value &&
    typeof value.ensureRerankModel === "function" &&
    "ensureRerankContexts" in value &&
    typeof value.ensureRerankContexts === "function"
  );
}

function internals(llm: LlamaCpp): LlmInternals {
  if (!hasLlmTestSeam(llm)) {
    throw new Error(
      "LlamaCpp test seam is missing: expected embedContexts/embedModel/remoteEmbedder/jevReranker fields and touchActivity/handleInactivityTimeout/computeParallelism/threadsPerContext methods (see src/llm.ts)",
    );
  }
  return llm;
}

function deferred(): { promise: Promise<void>; resolve: () => void } {
  return Promise.withResolvers<void>();
}

/**
 * Drain the microtask queue a few turns. Everything the lifecycle parks on is
 * promise-based, so nothing can resolve here unless the awaited event happened.
 */
async function flushMicrotasks(turns = 32): Promise<void> {
  for (let i = 0; i < turns; i++) await Promise.resolve();
}

/** Embed model stub: enough of the API for embed() and pool creation. */
function fakeEmbedModel(createContext: () => FakeEmbedContext) {
  return {
    trainContextSize: 2048,
    tokenize: (text: string) => Array.from({ length: text.length }, () => 1),
    detokenize: (tokens: readonly number[]) => "x".repeat(tokens.length),
    createEmbeddingContext: async () => createContext(),
    dispose: async () => {},
  };
}

/** Pooled embedding context that traces borrows and disposals. */
function fakeContext(vector: number[], trace: string[], name: string): FakeEmbedContext {
  return {
    getEmbeddingFor: async () => {
      trace.push(`embed:${name}`);
      return { vector: new Float32Array(vector) };
    },
    dispose: async () => {
      trace.push(`dispose:${name}`);
    },
  };
}

/**
 * An instance whose pool holds a context whose dispose() parks, so tests can
 * observe the "unloading" window deterministically.
 */
function createUnloadingInstance() {
  const trace: string[] = [];
  const disposalStarted = deferred();
  const finishDisposal = deferred();

  const staleContext: FakeEmbedContext = {
    getEmbeddingFor: async () => {
      trace.push("embed:stale");
      throw new Error("borrowed a context that was being disposed");
    },
    dispose: async () => {
      disposalStarted.resolve();
      await finishDisposal.promise;
      trace.push("dispose:stale");
    },
  };
  const freshContext: FakeEmbedContext = fakeContext([7], trace, "fresh");

  const llm = new LlamaCpp({ inactivityTimeoutMs: 10 });
  const state = internals(llm);
  state.embedContexts = [staleContext];
  state.embedModel = fakeEmbedModel(() => freshContext);
  state.computeParallelism = async () => 1;
  state.threadsPerContext = async () => 0;

  return { llm, trace, disposalStarted, finishDisposal };
}

afterEach(() => {
  setDefaultLlamaCpp(null);
});

describe("LlamaCpp embedding batches", () => {
  test("keeps a full input in one batch in every pooled context", async () => {
    const configuredSize = Number.parseInt(process.env.QMD_EMBED_CONTEXT_SIZE ?? "", 10);
    const expectedSize = configuredSize > 0 ? configuredSize : 2048;
    const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
    const state = internals(llm);
    const contextOptions: Array<{ contextSize: number; batchSize?: number }> = [];
    state.embedModel = {
      ...fakeEmbedModel(() => fakeContext([1], [], "pool")),
      trainContextSize: expectedSize,
      createEmbeddingContext: async (options: { contextSize: number; batchSize?: number }) => {
        contextOptions.push(options);
        return {
          ...fakeContext([1], [], "pool"),
          getEmbeddingFor: async (text: string) => {
            const batchSize = options.batchSize ?? Math.min(options.contextSize, 512);
            return { vector: Float32Array.of(Math.min(batchSize, text.length)) };
          },
        };
      },
    };
    state.computeParallelism = async () => 2;
    state.threadsPerContext = async () => 4;
    // Leave room for special tokens in the synthetic sequence.
    const input = "x".repeat(Math.max(1, expectedSize - 4));

    try {
      const result = await llm.embed(input);
      expect(result?.embedding).toEqual([input.length]);
      expect(contextOptions).toEqual(
        Array.from({ length: 2 }, () => ({ contextSize: expectedSize, batchSize: expectedSize, threads: 4 })),
      );
    } finally {
      await llm.dispose();
    }
  });
});

describe("LlamaCpp resource lifecycle", () => {
  test("a withLLMSessionForLlm session blocks that instance's own idle unload", async () => {
    const trace: string[] = [];
    const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
    internals(llm).embedContexts = [fakeContext([1], trace, "pool")];

    const opened = deferred();
    const close = deferred();
    const run = withLLMSessionForLlm(llm, async () => {
      opened.resolve();
      await close.promise;
    });

    await opened.promise;
    // Run the exact decision the inactivity timer runs: it must consult THIS
    // instance's lifecycle, which holds the lease for the per-instance session.
    internals(llm).handleInactivityTimeout();
    await flushMicrotasks();
    expect(trace).toEqual([]);
    expect(llm.lifecycleState).toBe("ready");

    close.resolve();
    await run;

    // Released: the same callback now unloads, without any further activity.
    internals(llm).handleInactivityTimeout();
    await flushMicrotasks();
    expect(trace).toEqual(["dispose:pool"]);
    expect(llm.lifecycleState).toBe("ready");
    await llm.dispose();
  });

  test("a session admitted while idle disposal is running waits for it and borrows a fresh context", async () => {
    const { llm, trace, disposalStarted, finishDisposal } = createUnloadingInstance();
    setDefaultLlamaCpp(llm);

    // Arm the instance's real inactivity timer. The disposal signal is the
    // event that proves the timer fired and the unload reached ctx.dispose().
    internals(llm).touchActivity();
    await disposalStarted.promise;
    expect(llm.lifecycleState).toBe("unloading");

    let settled = false;
    const run = withLLMSession(async (session) => session.embed("after idle unload"));
    void run.then(
      () => { settled = true; },
      () => { settled = true; },
    );

    await flushMicrotasks();
    // Admission is parked on the unload completion: no context is borrowed
    // while disposal is in progress.
    expect(settled).toBe(false);
    expect(trace).toEqual([]);

    // The gate is the actual disposal promise, not a timeout: further progress
    // of the microtask queue must not reopen admission.
    await flushMicrotasks();
    expect(settled).toBe(false);
    expect(trace).toEqual([]);
    expect(llm.lifecycleState).toBe("unloading");

    finishDisposal.resolve();
    const result = await run;

    expect(result).not.toBeNull();
    expect(result!.embedding).toEqual([7]);
    expect(trace).toEqual(["dispose:stale", "embed:fresh"]);
    await llm.dispose();
  });

  test("a direct LlamaCpp operation admitted during idle disposal waits for it", async () => {
    const { llm, trace, disposalStarted, finishDisposal } = createUnloadingInstance();

    const unload = llm.unloadIdleResources();
    await disposalStarted.promise;

    let settled = false;
    const run = llm.embed("direct call during unload");
    void run.then(
      () => { settled = true; },
      () => { settled = true; },
    );

    await flushMicrotasks();
    expect(settled).toBe(false);
    expect(trace).toEqual([]);

    finishDisposal.resolve();
    const result = await run;
    await unload;

    expect(result).not.toBeNull();
    expect(result!.embedding).toEqual([7]);
    expect(trace).toEqual(["dispose:stale", "embed:fresh"]);
    await llm.dispose();
  });

  test("remote embedding holds an operation lease until its request settles", async () => {
    const requestStarted = deferred();
    const finishRequest = deferred();
    const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
    internals(llm).remoteEmbedder = {
      modelName: "remote-openai:test",
      embedBatch: async () => {
        requestStarted.resolve();
        await finishRequest.promise;
        return [[0.25, 0.75]];
      },
    };

    let embedDone = false;
    const embed = llm.embed("remote text").then((result) => {
      embedDone = true;
      return result;
    });
    await requestStarted.promise;

    let disposalDone = false;
    const disposal = llm.dispose();
    void disposal.then(() => { disposalDone = true; });

    await flushMicrotasks();
    // The HTTP request is still pending, so teardown (and a store close that
    // awaited it) must not proceed past the search's continuation.
    expect(llm.lifecycleState).toBe("disposing");
    expect(disposalDone).toBe(false);
    expect(embedDone).toBe(false);

    finishRequest.resolve();
    const result = await embed;
    await disposal;

    expect(result!.embedding).toEqual([0.25, 0.75]);
    expect(llm.lifecycleState).toBe("disposed");
  });

  test("remote TypeSafe rerank holds an operation lease until its request settles", async () => {
    const requestStarted = deferred();
    const finishRequest = deferred();
    const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
    internals(llm).jevReranker = {
      modelName: "remote-typesafe:test",
      rerank: async () => {
        requestStarted.resolve();
        await finishRequest.promise;
        return { results: [{ file: "a.md", score: 0.9, index: 0 }], model: "remote-typesafe:test" };
      },
    };

    let rerankDone = false;
    const rerank = llm.rerank("query", [{ file: "a.md", text: "doc" }]).then((result) => {
      rerankDone = true;
      return result;
    });
    await requestStarted.promise;

    let disposalDone = false;
    const disposal = llm.dispose();
    void disposal.then(() => { disposalDone = true; });

    await flushMicrotasks();
    expect(llm.lifecycleState).toBe("disposing");
    expect(disposalDone).toBe(false);
    expect(rerankDone).toBe(false);

    finishRequest.resolve();
    const result = await rerank;
    await disposal;

    expect(result.results).toEqual([{ file: "a.md", score: 0.9, index: 0 }]);
    expect(llm.lifecycleState).toBe("disposed");
  });

  test("dispose waits for an in-flight operation before tearing down contexts", async () => {
    const trace: string[] = [];
    const embeddingStarted = deferred();
    const finishEmbedding = deferred();

    const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
    internals(llm).embedContexts = [
      {
        getEmbeddingFor: async () => {
          embeddingStarted.resolve();
          await finishEmbedding.promise;
          trace.push("embed:done");
          return { vector: new Float32Array([3]) };
        },
        dispose: async () => {
          trace.push("dispose:pool");
        },
      },
    ];
    internals(llm).embedModel = fakeEmbedModel(() => fakeContext([3], trace, "unused"));

    const operation = llm.embed("in flight");
    await embeddingStarted.promise;

    let disposalDone = false;
    const disposal = llm.dispose();
    void disposal.then(() => { disposalDone = true; });

    await flushMicrotasks();
    // Terminal admission is already in effect, but the borrowed context is not
    // destroyed under the operation: teardown waits for actual completion.
    expect(llm.lifecycleState).toBe("disposing");
    expect(disposalDone).toBe(false);
    expect(trace).toEqual([]);

    finishEmbedding.resolve();
    const result = await operation;
    expect(result!.embedding).toEqual([3]);

    await disposal;
    expect(trace).toEqual(["embed:done", "dispose:pool"]);
    expect(llm.lifecycleState).toBe("disposed");
  });

  test("concurrent dispose callers await the same teardown completion", async () => {
    const trace: string[] = [];
    const embeddingStarted = deferred();
    const finishEmbedding = deferred();

    const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
    internals(llm).embedContexts = [
      {
        getEmbeddingFor: async () => {
          embeddingStarted.resolve();
          await finishEmbedding.promise;
          trace.push("embed:done");
          return { vector: new Float32Array([4]) };
        },
        dispose: async () => {
          trace.push("dispose:pool");
        },
      },
    ];
    internals(llm).embedModel = fakeEmbedModel(() => fakeContext([4], trace, "unused"));

    const operation = llm.embed("in flight");
    await embeddingStarted.promise;

    const settled = { first: false, second: false };
    const first = llm.dispose().then(() => { settled.first = true; });
    const second = llm.dispose().then(() => { settled.second = true; });

    await flushMicrotasks();
    // Neither caller may resolve while the first teardown is still draining the
    // operation: a second close() (createStore().close()) must not proceed —
    // closing SQLite, say — underneath an in-flight search.
    expect(llm.lifecycleState).toBe("disposing");
    expect(settled).toEqual({ first: false, second: false });
    expect(trace).toEqual([]);

    finishEmbedding.resolve();
    await operation;
    await Promise.all([first, second]);

    expect(settled).toEqual({ first: true, second: true });
    expect(trace).toEqual(["embed:done", "dispose:pool"]);
    expect(llm.lifecycleState).toBe("disposed");

    // Calls after "disposed" resolve immediately.
    await expect(llm.dispose()).resolves.toBeUndefined();
  });

  test("a session callback may dispose the instance after its awaited operation", async () => {
    const trace: string[] = [];
    const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
    internals(llm).embedContexts = [fakeContext([5], trace, "pool")];
    internals(llm).embedModel = fakeEmbedModel(() => fakeContext([5], trace, "fresh"));

    const result = await withLLMSessionForLlm(llm, async (session) => {
      const embedding = await session.embed("before close");
      expect(embedding!.embedding).toEqual([5]);

      // Must not wait for this session's own lease, or the callback deadlocks.
      await llm.dispose();
      return embedding;
    });

    expect(result!.embedding).toEqual([5]);
    expect(llm.lifecycleState).toBe("disposed");
    expect(trace).toEqual(["embed:pool", "dispose:pool"]);
  });

  test("nested sessions keep the instance unloadable only after the outermost release", async () => {
    const trace: string[] = [];
    const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
    internals(llm).embedContexts = [fakeContext([1], trace, "pool")];

    await withLLMSessionForLlm(llm, async () => {
      await withLLMSessionForLlm(llm, async () => {
        await llm.unloadIdleResources();
        expect(trace).toEqual([]);
      });
      // Inner session released, outer lease still held.
      await llm.unloadIdleResources();
      expect(trace).toEqual([]);
    });

    await llm.unloadIdleResources();
    expect(trace).toEqual(["dispose:pool"]);
    expect(llm.lifecycleState).toBe("ready");
    await llm.dispose();
  });

  test("dispose during an idle unload completes and rejects new work", async () => {
    const disposalStarted = deferred();
    const finishDisposal = deferred();
    const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
    internals(llm).embedContexts = [
      {
        getEmbeddingFor: async () => ({ vector: new Float32Array([1]) }),
        dispose: async () => {
          disposalStarted.resolve();
          await finishDisposal.promise;
        },
      },
    ];

    const unload = llm.unloadIdleResources();
    await disposalStarted.promise;

    let disposalDone = false;
    const disposal = llm.dispose();
    void disposal.then(() => { disposalDone = true; });
    expect(llm.lifecycleState).toBe("disposing");

    // Terminal admission: new sessions and direct operations fail fast instead
    // of parking on a completion that belongs to a dying instance.
    await expect(withLLMSessionForLlm(llm, async () => "never")).rejects.toThrow(
      "LLM has been disposed",
    );
    await expect(llm.embed("after dispose")).rejects.toThrow("LLM has been disposed");

    // Teardown must not proceed while the idle context disposal is still
    // running: dispose waits for that promise, not for a timer.
    await flushMicrotasks();
    expect(disposalDone).toBe(false);

    finishDisposal.resolve();
    await unload;
    await disposal;

    expect(llm.lifecycleState).toBe("disposed");
  });

  test("expandQuery pools grammar/context, disposes chat session without sequence, resets on error, and unloads on idle", async () => {
    const events: string[] = [];
    let ctxCount = 0;
    let promptCalls = 0;

    const createFakeExpandContext = () => {
      const id = ++ctxCount;
      const sequence = {
        nextTokenIndex: 0,
        disposed: false,
        clearHistory: async () => {
          events.push(`clearHistory:${id}`);
          sequence.nextTokenIndex = 0;
        },
        eraseContextTokenRanges: async () => {
          events.push(`erase:${id}`);
          sequence.nextTokenIndex = 0;
        },
        dispose: async () => {
          sequence.disposed = true;
          events.push(`disposeSeq:${id}`);
        },
      };
      return {
        getSequence: () => sequence,
        dispose: async () => {
          events.push(`disposeCtx:${id}`);
        },
      };
    };

    const fakeGenModel = {
      createContext: async () => {
        events.push(`createCtx:${ctxCount + 1}`);
        return createFakeExpandContext();
      },
      dispose: async () => {},
    };

    const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
    const seam = internals(llm);
    seam._ciMode = false;
    const fakeLlama = {
      createGrammar: async () => {
        events.push("createGrammar");
        return { grammar: "mock" };
      },
      dispose: async () => {},
    };
    seam.llama = fakeLlama;
    seam.generateModel = fakeGenModel;
    seam.ensureLlama = async () => fakeLlama;
    seam.ensureGenerateModel = async () => fakeGenModel;

    setNodeLlamaCppModuleForTest({
      LlamaLogLevel: { error: "error" },
      resolveModelFile: async () => "",
      getLlama: async () => {
        throw new Error("getLlama should not be called when ensureLlama is stubbed");
      },
      LlamaChatSession: class {
        private seq: { nextTokenIndex: number };
        constructor(opts: { contextSequence: unknown }) {
          if (typeof opts.contextSequence !== "object" || opts.contextSequence === null || !("nextTokenIndex" in opts.contextSequence)) {
            throw new Error("expected contextSequence with nextTokenIndex");
          }
          this.seq = opts.contextSequence as { nextTokenIndex: number };
        }
        async prompt() {
          promptCalls++;
          this.seq.nextTokenIndex = 42;
          if (promptCalls === 3) {
            throw new Error("simulated decode error");
          }
          return "lex: alpha test\nvec: alpha semantic test\n";
        }
        dispose(opts?: { disposeSequence?: boolean }) {
          events.push(`sessionDispose:${String(opts?.disposeSequence)}`);
        }
      },
    });

    try {
      const first = await llm.expandQuery("alpha");
      expect(first.length).toBe(2);
      const second = await llm.expandQuery("alpha");
      expect(second.length).toBe(2);

      // Grammar and context allocated once; second call clears history and disposes each chat session safely.
      expect(events).toEqual([
        "createGrammar",
        "createCtx:1",
        "sessionDispose:false",
        "clearHistory:1",
        "sessionDispose:false",
      ]);

      // Error resets the broken pooled context and falls back cleanly.
      const errored = await llm.expandQuery("alpha");
      expect(errored).toEqual([
        { type: "lex", text: "alpha" },
        { type: "vec", text: "alpha" },
      ]);
      expect(events).toContain("disposeSeq:1");
      expect(events).toContain("disposeCtx:1");

      // Next call creates fresh context #2; if its sequence becomes disposed externally,
      // the next expandQuery must dispose stale context #2 before allocating context #3.
      await llm.expandQuery("alpha");
      expect(events).toContain("createCtx:2");
      if (seam.expandSequence) seam.expandSequence.disposed = true;
      await llm.expandQuery("alpha");
      expect(events).toContain("disposeCtx:2");
      expect(events).toContain("createCtx:3");

      await llm.unloadIdleResources();
      expect(events.slice(-2)).toEqual(["disposeSeq:3", "disposeCtx:3"]);
      await llm.dispose();
    } finally {
      setNodeLlamaCppModuleForTest(null);
    }
  });

  test("session expansion preserves the original grammar, 600-token budget, and lexical option", async () => {
    const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
    const seam = internals(llm);
    seam._ciMode = false;
    const grammars: string[] = [];
    const grammar = { name: "expansion" };
    const prompts: { text: string; options: Record<string, unknown> | undefined }[] = [];
    const sequence = {
      nextTokenIndex: 0,
      disposed: false,
      clearHistory: async () => { sequence.nextTokenIndex = 0; },
      dispose: async () => { sequence.disposed = true; },
    };
    let contextCreations = 0;
    const fakeLlama = {
      createGrammar: async (options: { grammar: string }) => {
        grammars.push(options.grammar);
        return grammar;
      },
      dispose: async () => {},
    };
    seam.llama = fakeLlama;
    seam.ensureLlama = async () => fakeLlama;
    seam.ensureGenerateModel = async () => ({
      createContext: async () => {
        contextCreations++;
        return { getSequence: () => sequence, dispose: async () => {} };
      },
      dispose: async () => {},
    });
    const lines = [
      "lex: alpha exact", "vec: alpha meaning", "hyde: alpha explanation",
      "vec: alpha second", "lex: alpha alternative", "vec: alpha third",
      "hyde: alpha seventh",
    ];
    setNodeLlamaCppModuleForTest({
      LlamaLogLevel: { error: "error" },
      resolveModelFile: async () => "",
      getLlama: async () => { throw new Error("unexpected native runtime initialization"); },
      LlamaChatSession: class {
        async prompt(text: string, options?: Record<string, unknown>) {
          prompts.push({ text, options });
          sequence.nextTokenIndex = 42;
          return lines.join("\n") + "\n";
        }
        dispose() {}
      },
    });
    try {
      await withLLMSessionForLlm(llm, async session => {
        const full = await session.expandQuery("alpha", { context: "private caller intent" });
        expect(full).toEqual(lines.map(line => {
          const [type, text] = line.split(": ");
          return { type, text };
        }));
        const semantic = await session.expandQuery("alpha", { includeLexical: false });
        expect(semantic).toEqual(full.filter(query => query.type !== "lex"));
      });
      expect(grammars.map(value => value.trim().split("\n").map(line => line.trim()))).toEqual([[
        "root ::= line+",
        'line ::= type ": " content "\\n"',
        'type ::= "lex" | "vec" | "hyde"',
        'content ::= [^\\n]+',
      ]]);
      expect(contextCreations).toBe(1);
      expect(prompts).toHaveLength(2);
      for (const prompt of prompts) {
        expect(prompt.text).toBe("/no_think Expand this search query: alpha");
        expect(prompt.options).toEqual({
          grammar,
          maxTokens: 600,
          temperature: 0.7,
          topK: 20,
          topP: 0.8,
          repeatPenalty: { lastTokens: 64, presencePenalty: 0.5 },
        });
      }
    } finally {
      await llm.dispose();
      setNodeLlamaCppModuleForTest(null);
    }
    expect(sequence.disposed).toBe(true);
  });

  test("expandQuery serializes overlapping concurrent calls and computeParallelism caps CPU large models at 2", async () => {
    const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
    const seam = internals(llm);
    seam._ciMode = false;
    seam.llama = {
      gpu: false,
      cpuMathCores: 32,
      createGrammar: async () => ({ grammar: true }),
      dispose: async () => {},
    };
    seam.ensureLlama = async () => seam.llama;

    // CPU parallelism cap: >2000 MB/context caps at 2; <=2000 MB/context allows up to 4.
    const prevParallel = process.env.QMD_EMBED_PARALLELISM;
    delete process.env.QMD_EMBED_PARALLELISM;
    try {
      expect(await seam.computeParallelism(2500)).toBe(2);
      expect(await seam.computeParallelism(1000)).toBe(4);
    } finally {
      if (prevParallel === undefined) delete process.env.QMD_EMBED_PARALLELISM;
      else process.env.QMD_EMBED_PARALLELISM = prevParallel;
    }

    let inFlight = 0;
    let maxInFlight = 0;
    const firstPromptStarted = deferred();
    const finishFirstPrompt = deferred();
    let promptCalls = 0;
    const seq = {
      nextTokenIndex: 0,
      disposed: false,
      clearHistory: async () => { seq.nextTokenIndex = 0; },
      dispose: () => { seq.disposed = true; },
    };
    seam.ensureGenerateModel = async () => ({
      createContext: async () => ({
        getSequence: () => seq,
        dispose: async () => {},
      }),
      dispose: async () => {},
    });
    setNodeLlamaCppModuleForTest({
      LlamaLogLevel: { error: "error" },
      resolveModelFile: async () => "",
      getLlama: async () => {
        throw new Error("getLlama should not be called when ensureLlama is stubbed");
      },
      LlamaChatSession: class {
        async prompt(promptText: string) {
          inFlight++;
          maxInFlight = Math.max(maxInFlight, inFlight);
          promptCalls++;
          if (promptCalls === 1) {
            firstPromptStarted.resolve();
            await finishFirstPrompt.promise;
          }
          expect(seq.disposed).toBe(false);
          inFlight--;
          const term = promptText.includes("q2") ? "q2" : "q1";
          return `lex: ${term} concurrent\nvec: ${term} concurrent\n`;
        }
        dispose() {}
      },
    });
    try {
      const expansions = Promise.all([llm.expandQuery("q1"), llm.expandQuery("q2")]);
      await firstPromptStarted.promise;
      const disposal = llm.dispose();
      await flushMicrotasks();
      expect(seq.disposed).toBe(false);
      expect(promptCalls).toBe(1);
      finishFirstPrompt.resolve();
      const [a, b] = await expansions;
      await disposal;
      expect(seq.disposed).toBe(true);
      expect(promptCalls).toBe(2);
      expect(a.some(q => q.text.includes("concurrent"))).toBe(true);
      expect(b.some(q => q.text.includes("concurrent"))).toBe(true);
      expect(maxInFlight).toBe(1);
    } finally {
      finishFirstPrompt.resolve();
      await llm.dispose();
      setNodeLlamaCppModuleForTest(null);
    }
  });

  test("rerank preserves exact file-to-score mapping across LPT-balanced multi-context buckets", async () => {
    const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
    const seam = internals(llm);
    seam._ciMode = false;
    const fakeRerankModel = {
      tokenize: (text: string) => Array.from({ length: text.length }, (_, i) => i + 1),
      detokenize: (tokens: readonly number[]) => "t".repeat(tokens.length),
      dispose: async () => {},
    };
    const scoreText = (text: string) => {
      const match = /^id=(\d+):/.exec(text);
      return match ? Number(match[1]) / 100 : 0;
    };
    const ctxBatches: string[][] = [[], []];
    const makeRankCtx = (ctxIdx: number) => ({
      rankAll: async (_query: string, texts: string[]) => {
        ctxBatches[ctxIdx]!.push(...texts);
        return texts.map(scoreText);
      },
      dispose: async () => {},
    });
    seam.rerankModel = fakeRerankModel;
    seam.rerankContexts = [makeRankCtx(0), makeRankCtx(1)];
    seam.ensureRerankModel = async () => fakeRerankModel;
    seam.ensureRerankContexts = async () => seam.rerankContexts;

    // >= 11 distinct texts so activeContextCount > 1 (RERANK_TARGET_DOCS_PER_CONTEXT = 10)
    // and both contexts execute the LPT bucket-assignment + score-scattering branch.
    const specs: { file: string; id: number; pad: number }[] = [
      { file: "doc01.md", id: 10, pad: 8 },
      { file: "doc02.md", id: 95, pad: 420 },
      { file: "doc03.md", id: 45, pad: 150 },
      { file: "doc04.md", id: 80, pad: 12 },
      { file: "doc05.md", id: 30, pad: 390 },
      { file: "doc06.md", id: 60, pad: 220 },
      { file: "doc07.md", id: 25, pad: 5 },
      { file: "doc08.md", id: 85, pad: 310 },
      { file: "doc09.md", id: 50, pad: 90 },
      { file: "doc10.md", id: 70, pad: 260 },
      { file: "doc11.md", id: 40, pad: 180 },
      { file: "doc12.md", id: 90, pad: 40 },
    ];
    const docs = [
      ...specs.map(s => ({ file: s.file, text: `id=${s.id}: ${"x".repeat(s.pad)}` })),
      // Duplicate text verifies deduplication + fan-out across original indices.
      { file: "doc02_dup.md", text: `id=95: ${"x".repeat(420)}` },
    ];
    const res = await llm.rerank("query", docs);
    expect(ctxBatches[0]!.length).toBeGreaterThan(0);
    expect(ctxBatches[1]!.length).toBeGreaterThan(0);
    expect(ctxBatches[0]!.length + ctxBatches[1]!.length).toBe(specs.length);
    // Heaviest two documents (doc02 pad=420, doc05 pad=390) must be split across contexts by LPT.
    const heavy0InCtx0 = ctxBatches[0]!.some(t => t.startsWith("id=95:"));
    const heavy1InCtx0 = ctxBatches[0]!.some(t => t.startsWith("id=30:"));
    expect(heavy0InCtx0).not.toBe(heavy1InCtx0);

    const expected = [
      ...specs.map(s => [s.file, s.id / 100] as const),
      ["doc02_dup.md", 0.95] as const,
    ].sort((a, b) => b[1] - a[1]);
    expect(res.results.map(r => [r.file, r.score])).toEqual(expected);
    await llm.dispose();
  });

  test("CPU runtime respects process affinity without raising an existing thread limit", async () => {
    const available = availableParallelism();
    const previous = process.env.QMD_FORCE_CPU;
    process.env.QMD_FORCE_CPU = "1";
    try {
      const fewerCores = Math.max(1, Math.floor(available / 2));
      for (const [gpu, cpuMathCores, initial, expected] of [
        [false, available + 1, available + 1, available],
        [false, available + 1, 1, 1],
        ["metal", available + 1, 0, available],
        ["metal", fewerCores, 0, fewerCores],
      ] as const) {
        const runtime: Pick<Llama, "gpu" | "cpuMathCores" | "maxThreads" | "dispose"> = {
          gpu, cpuMathCores, maxThreads: initial, dispose: async () => {},
        };
        setNodeLlamaCppModuleForTest({
          LlamaLogLevel: { error: "error" },
          getLlama: async () => runtime as Llama,
          resolveModelFile: async () => { throw new Error("unexpected model load"); },
          LlamaChatSession: class { async prompt(): Promise<string> { throw new Error("unexpected prompt"); } },
        });
        const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
        try {
          await internals(llm).ensureLlama();
          expect(runtime.maxThreads).toBe(expected);
        } finally {
          await llm.dispose();
        }
      }
    } finally {
      setNodeLlamaCppModuleForTest(null);
      if (previous === undefined) delete process.env.QMD_FORCE_CPU;
      else process.env.QMD_FORCE_CPU = previous;
    }
  });

  test("rerank creates a single default context on GPU and pooled default contexts on CPU", async () => {
    const prevForceCpu = process.env.QMD_FORCE_CPU;
    const prevLlamaGpu = process.env.QMD_LLAMA_GPU;
    delete process.env.QMD_FORCE_CPU;
    delete process.env.QMD_LLAMA_GPU;
    try {
      const gpuCalls: Record<string, unknown>[] = [];
      const gpuLlm = new LlamaCpp({ inactivityTimeoutMs: 0 });
      const gpuSeam = internals(gpuLlm);
      gpuSeam._ciMode = false;
      gpuSeam.llama = { gpu: "vulkan", dispose: async () => {} };
      const scoredTexts: string[][] = [];
      gpuSeam.ensureRerankModel = async () => ({
        tokenize: (text: string) => Array.from({ length: text.length }, () => 1),
        detokenize: (tokens: readonly number[]) => "x".repeat(tokens.length),
        createRankingContext: async (opts: Record<string, unknown>) => {
          gpuCalls.push(opts);
          return {
            rankAll: async (_query: string, texts: string[]) => {
              scoredTexts.push(texts);
              return texts.map(text => text === "alpha" ? 0.9 : 0.2);
            },
            dispose: async () => {},
          };
        },
        dispose: async () => {},
      });
      gpuSeam.computeParallelism = async () => 4;
      const documents = [
        { file: "alpha.md", text: "alpha" },
        { file: "beta.md", text: "beta" },
      ];
      const first = await gpuLlm.rerank("query", documents);
      const second = await gpuLlm.rerank("query", documents);
      expect(first.results).toEqual([
        { file: "alpha.md", score: 0.9, index: 0 },
        { file: "beta.md", score: 0.2, index: 1 },
      ]);
      expect(second).toEqual(first);
      expect(scoredTexts).toEqual([["alpha", "beta"], ["alpha", "beta"]]);
      expect(gpuCalls).toEqual([{ contextSize: 4096 }]);
      await gpuLlm.dispose();

      const cpuCalls: Record<string, unknown>[] = [];
      const cpuLlm = new LlamaCpp({ inactivityTimeoutMs: 0 });
      const cpuSeam = internals(cpuLlm);
      cpuSeam.llama = { gpu: false, dispose: async () => {} };
      cpuSeam.ensureRerankModel = async () => ({
        createRankingContext: async (opts: Record<string, unknown>) => {
          cpuCalls.push(opts);
          return { dispose: async () => {} };
        },
        dispose: async () => {},
      });
      cpuSeam.computeParallelism = async () => 3;
      await cpuSeam.ensureRerankContexts();
      expect(cpuCalls).toEqual([
        { contextSize: 4096 },
        { contextSize: 4096 },
        { contextSize: 4096 },
      ]);
      await cpuLlm.dispose();

      // Forced CPU over a packaged GPU binding (e.g. QMD_FORCE_CPU=1 on Metal) must stay in CPU pooled mode.
      process.env.QMD_FORCE_CPU = "1";
      const forcedCpuCalls: Record<string, unknown>[] = [];
      const forcedCpuLlm = new LlamaCpp({ inactivityTimeoutMs: 0 });
      try {
        const forcedSeam = internals(forcedCpuLlm);
        forcedSeam.llama = { gpu: "metal", dispose: async () => {} };
        forcedSeam.ensureRerankModel = async () => ({
          createRankingContext: async (opts: Record<string, unknown>) => {
            forcedCpuCalls.push(opts);
            return { dispose: async () => {} };
          },
          dispose: async () => {},
        });
        forcedSeam.computeParallelism = async () => 3;
        await forcedSeam.ensureRerankContexts();
        expect(forcedCpuCalls).toEqual([
          { contextSize: 4096 },
          { contextSize: 4096 },
          { contextSize: 4096 },
        ]);
      } finally {
        await forcedCpuLlm.dispose();
      }
    } finally {
      if (prevForceCpu === undefined) delete process.env.QMD_FORCE_CPU;
      else process.env.QMD_FORCE_CPU = prevForceCpu;
      if (prevLlamaGpu === undefined) delete process.env.QMD_LLAMA_GPU;
      else process.env.QMD_LLAMA_GPU = prevLlamaGpu;
    }
  });
});
