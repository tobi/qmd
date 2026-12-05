import { afterEach, beforeEach, describe, expect, test } from "vitest";
import { createStore } from "../src/index.js";
import { LlamaCpp } from "../src/llm.js";

type TestContext = { dispose: () => Promise<void> };
type TestLlm = {
  embedContexts: TestContext[];
  inactivityTimer: ReturnType<typeof setTimeout> | null;
  touchActivity: () => void;
};

function isTestLlm(value: unknown): value is TestLlm {
  return typeof value === "object" && value !== null &&
    "embedContexts" in value && Array.isArray(value.embedContexts) &&
    "inactivityTimer" in value && "touchActivity" in value &&
    typeof value.touchActivity === "function";
}

function instrument(llm: LlamaCpp): { state: TestLlm; disposed: Promise<void> } {
  const value: unknown = llm;
  if (!isTestLlm(value)) throw new Error("LlamaCpp lifecycle test seam changed");
  const state = value;
  let finish!: () => void;
  const disposed = new Promise<void>(resolve => { finish = resolve; });
  state.embedContexts = [{ dispose: async () => { finish(); } }];
  return { state, disposed };
}

async function mustDisposeSoon(disposed: Promise<void>): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    await Promise.race([
      disposed,
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error("idle context was not disposed")), 2500);
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

let previous: string | undefined;
beforeEach(() => { previous = process.env.QMD_INACTIVITY_TIMEOUT_MS; delete process.env.QMD_INACTIVITY_TIMEOUT_MS; });
afterEach(() => {
  if (previous === undefined) delete process.env.QMD_INACTIVITY_TIMEOUT_MS;
  else process.env.QMD_INACTIVITY_TIMEOUT_MS = previous;
});

describe("model inactivity timeout configuration", () => {
  test("keeps the existing idle timer when the setting is absent", async () => {
    const llm = new LlamaCpp();
    try {
      const { state } = instrument(llm);
      state.touchActivity();
      expect(state.inactivityTimer).not.toBeNull();
    } finally {
      await llm.dispose();
    }
  });

  test("zero leaves models and contexts resident until explicit disposal", async () => {
    process.env.QMD_INACTIVITY_TIMEOUT_MS = "0";
    const llm = new LlamaCpp();
    const { state, disposed } = instrument(llm);
    try {
      state.touchActivity();
      expect(state.inactivityTimer).toBeNull();
    } finally {
      await llm.dispose();
    }
    await mustDisposeSoon(disposed);
  });

  test("a configured idle timeout unloads the SDK store's resources", async () => {
    process.env.QMD_INACTIVITY_TIMEOUT_MS = "25";
    const store = await createStore({ dbPath: ":memory:", config: { collections: {} } });
    try {
      const llm = store.internal.llm;
      if (!(llm instanceof LlamaCpp)) throw new Error("expected an SDK-owned LlamaCpp");
      const { state, disposed } = instrument(llm);
      state.touchActivity();
      await mustDisposeSoon(disposed);
    } finally {
      await store.close();
    }
  });

  test("an explicit constructor timeout overrides the environment", async () => {
    process.env.QMD_INACTIVITY_TIMEOUT_MS = "0";
    const llm = new LlamaCpp({ inactivityTimeoutMs: 25 });
    try {
      const { state, disposed } = instrument(llm);
      state.touchActivity();
      await mustDisposeSoon(disposed);
    } finally {
      await llm.dispose();
    }
  });

  test.each(["-1", "abc", "1.5", "2147483648"])("rejects an invalid timeout: %s", value => {
    process.env.QMD_INACTIVITY_TIMEOUT_MS = value;
    expect(() => new LlamaCpp()).toThrow("QMD_INACTIVITY_TIMEOUT_MS");
  });
});
