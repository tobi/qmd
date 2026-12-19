/**
 * `qmd mcp --http --daemon` from a TypeScript checkout starts its child under
 * Node with tsx's loader. Node resolves `--import` like an import specifier, so
 * the loader must arrive as a file URL wherever the checkout lives.
 */
import { describe, test, expect } from "vitest";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { mcpDaemonSpawnArgs } from "../src/cli/qmd.js";

const isBunRuntime = typeof (globalThis as { Bun?: unknown }).Bun !== "undefined";

describe("mcpDaemonSpawnArgs", () => {
  // The child is a Node process; under Bun, process.execPath is Bun.
  test.skipIf(isBunRuntime)("Node loads tsx's loader from a checkout whose path holds '#'", () => {
    const root = mkdtempSync(join(tmpdir(), "qmd#checkout-"));
    try {
      const loader = join(root, "node_modules", "tsx", "dist", "esm", "index.mjs");
      mkdirSync(dirname(loader), { recursive: true });
      writeFileSync(loader, `process.stdout.write("loader ran");\n`);

      const [flag, specifier] = mcpDaemonSpawnArgs(join(root, "src", "cli", "qmd.ts"), [], false);
      const child = spawnSync(process.execPath, [flag!, specifier!, "-e", ""], { encoding: "utf8", windowsHide: true });

      expect({ status: child.status, stdout: child.stdout, stderr: child.stderr })
        .toMatchObject({ status: 0, stdout: "loader ran" });
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});
