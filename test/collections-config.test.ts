/**
 * Unit tests for collection config path resolution (PR #190).
 *
 * Tests that getConfigDir() respects XDG_CONFIG_HOME, QMD_CONFIG_DIR,
 * and falls back to ~/.config/qmd.
 */

import { describe, test, expect, beforeEach, afterEach } from "vitest";
import { mkdtemp, rm, writeFile } from "fs/promises";
import { tmpdir } from "os";
import { join } from "path";
import { qmdHomedir } from "../src/paths.js";
import { findContextForPath, getConfigPath, loadConfig, setConfigIndexName } from "../src/collections.js";

// Save/restore env vars around each test
let savedEnv: Record<string, string | undefined>;

beforeEach(() => {
  savedEnv = {
    HOME: process.env.HOME,
    USERPROFILE: process.env.USERPROFILE,
    QMD_CONFIG_DIR: process.env.QMD_CONFIG_DIR,
    XDG_CONFIG_HOME: process.env.XDG_CONFIG_HOME,
  };
  // Reset index name to default
  setConfigIndexName("index");
});

afterEach(() => {
  // Reset index name to default (prevents leaking into other test files under bun test)
  setConfigIndexName("index");
  for (const [key, val] of Object.entries(savedEnv)) {
    if (val === undefined) {
      delete process.env[key];
    } else {
      process.env[key] = val;
    }
  }
});

describe("getConfigDir via getConfigPath", () => {
  test("defaults to ~/.config/qmd when no env vars are set", () => {
    delete process.env.QMD_CONFIG_DIR;
    delete process.env.XDG_CONFIG_HOME;
    expect(getConfigPath()).toBe(join(qmdHomedir(), ".config", "qmd", "index.yml"));
  });

  test("uses the same USERPROFILE fallback as default DB path when HOME is unset", () => {
    delete process.env.HOME;
    delete process.env.QMD_CONFIG_DIR;
    delete process.env.XDG_CONFIG_HOME;
    process.env.USERPROFILE = "/Users/windows-user";

    expect(getConfigPath()).toBe(join("/Users/windows-user", ".config", "qmd", "index.yml"));
  });

  test("QMD_CONFIG_DIR takes highest priority", () => {
    process.env.QMD_CONFIG_DIR = "/custom/qmd-config";
    process.env.XDG_CONFIG_HOME = "/xdg/config";
    expect(getConfigPath()).toBe(join("/custom/qmd-config", "index.yml"));
  });

  test("XDG_CONFIG_HOME is used when QMD_CONFIG_DIR is not set", () => {
    delete process.env.QMD_CONFIG_DIR;
    process.env.XDG_CONFIG_HOME = "/xdg/config";
    expect(getConfigPath()).toBe(join("/xdg/config", "qmd", "index.yml"));
  });

  test("XDG_CONFIG_HOME appends qmd subdirectory", () => {
    delete process.env.QMD_CONFIG_DIR;
    process.env.XDG_CONFIG_HOME = "/home/agent/.config";
    expect(getConfigPath()).toBe(join("/home/agent/.config", "qmd", "index.yml"));
  });

  test("QMD_CONFIG_DIR overrides XDG_CONFIG_HOME", () => {
    process.env.QMD_CONFIG_DIR = "/override";
    process.env.XDG_CONFIG_HOME = "/should-not-use";
    expect(getConfigPath()).toBe(join("/override", "index.yml"));
  });

  test("respects custom index name", () => {
    delete process.env.QMD_CONFIG_DIR;
    process.env.XDG_CONFIG_HOME = "/xdg/config";
    setConfigIndexName("myindex");
    expect(getConfigPath()).toBe(join("/xdg/config", "qmd", "myindex.yml"));
  });

  test("sanitizes a Windows absolute index name into a safe filename", () => {
    delete process.env.QMD_CONFIG_DIR;
    process.env.XDG_CONFIG_HOME = "/xdg/config";
    setConfigIndexName("C:\\Users\\axulo\\Documents\\ppttest");
    expect(getConfigPath()).toBe(
      join("/xdg/config", "qmd", "C_Users_axulo_Documents_ppttest.yml")
    );
  });

  test("loadConfig treats an empty YAML file as an empty config", async () => {
    const dir = await mkdtemp(join(tmpdir(), "qmd-empty-config-"));
    try {
      process.env.QMD_CONFIG_DIR = dir;
      await writeFile(join(dir, "index.yml"), "");
      expect(loadConfig()).toEqual({ collections: {} });
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  test("findContextForPath matches whole path segments", async () => {
    const dir = await mkdtemp(join(tmpdir(), "qmd-context-config-"));
    try {
      process.env.QMD_CONFIG_DIR = dir;
      await writeFile(join(dir, "index.yml"), [
        "collections:",
        "  notes:",
        "    path: /notes",
        "    pattern: '**/*.md'",
        "    context:",
        "      /: Personal notes",
        "      /work: Work notes",
        "",
      ].join("\n"));
      expect(findContextForPath("notes", "work/plan.md")).toBe("Work notes");
      expect(findContextForPath("notes", "workshop/bench.md")).toBe("Personal notes");
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});
