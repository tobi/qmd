/**
 * The config write lock is a per-run artefact, so it lives in the cache
 * directory rather than next to the config.
 *
 * The location matters because every command takes that lock, read-only ones
 * included: a configuration the process cannot write to — a home-manager or
 * NixOS symlink into an immutable store, a read-only mount, a package-managed
 * system config — must still be usable. Colocating the lock with the config made
 * those setups fail with `SQLITE_CANTOPEN` before a single document was read.
 *
 * The pending-rename journal is the opposite case and stays beside the config:
 * it is durable evidence a later run needs (see the tests in
 * `config-sync-regression.test.ts`).
 */
import { describe, test, expect, afterEach, beforeEach } from "vitest";
import { chmodSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, sep } from "node:path";
import { CollectionConfigScope, getConfigLockPath } from "../src/collections.js";

const tempDirs: string[] = [];
let savedCacheHome: string | undefined;

beforeEach(() => {
  savedCacheHome = process.env.XDG_CACHE_HOME;
  process.env.XDG_CACHE_HOME = makeTempDir("qmd-cache-");
});

afterEach(() => {
  if (savedCacheHome === undefined) delete process.env.XDG_CACHE_HOME;
  else process.env.XDG_CACHE_HOME = savedCacheHome;
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    chmodSync(dir, 0o755);
    rmSync(dir, { recursive: true, force: true });
  }
});

function makeTempDir(prefix = "qmd-config-lock-"): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function writeConfig(dir: string, name = "index.yml"): string {
  const configPath = join(dir, name);
  writeFileSync(configPath, "collections: {}\n");
  return configPath;
}

describe("config lock location", () => {
  test("lives under the cache directory, not next to the config", () => {
    const configPath = writeConfig(makeTempDir());
    const lockPath = getConfigLockPath(configPath);

    expect(dirname(lockPath)).toBe(join(process.env.XDG_CACHE_HOME!, "qmd", "locks"));
    expect(dirname(lockPath)).not.toBe(dirname(configPath));
    expect(basename(lockPath).endsWith(".lock.sqlite")).toBe(true);
  });

  test("follows XDG_CACHE_HOME", () => {
    const configPath = writeConfig(makeTempDir());
    const otherCache = makeTempDir("qmd-cache-");
    process.env.XDG_CACHE_HOME = otherCache;

    expect(getConfigLockPath(configPath).startsWith(otherCache + sep)).toBe(true);
  });

  test("is shared by every spelling of the same config", () => {
    const realPath = writeConfig(makeTempDir());
    const linkPath = join(makeTempDir(), "link.yml");
    symlinkSync(realPath, linkPath);

    expect(getConfigLockPath(linkPath)).toBe(getConfigLockPath(realPath));
  });

  test("separates configs that share a basename", () => {
    const first = writeConfig(makeTempDir("qmd-config-a-"));
    const second = writeConfig(makeTempDir("qmd-config-b-"));

    expect(basename(first)).toBe(basename(second));
    expect(getConfigLockPath(first)).not.toBe(getConfigLockPath(second));
  });

  test("still serialises a config whose directory cannot be written", () => {
    const dir = makeTempDir();
    const configPath = writeConfig(dir);
    chmodSync(dir, 0o555);

    try {
      const scope = new CollectionConfigScope({ configPath });
      try {
        const collections = scope.withLockedConfig(
          (config) => Object.keys(config.collections ?? {}).length,
        );
        expect(collections).toBe(0);
      } finally {
        scope.close();
      }
    } finally {
      chmodSync(dir, 0o755);
    }
  });
});
