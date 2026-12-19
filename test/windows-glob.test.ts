import { afterEach, describe, expect, test } from "vitest";
import * as fs from "node:fs";
import os from "node:os";
import path from "node:path";
import fastGlob from "fast-glob";
import { windowsCloudGlobFs } from "../src/windows-glob.ts";

const roots: string[] = [];
afterEach(() => {
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true });
});

describe("Windows cloud entries in collection scans", () => {
  test("indexes entries misreported as links, while excluding genuine or unreadable links", async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "qmd-cloud-glob-"));
    roots.push(root);
    fs.mkdirSync(path.join(root, "cloud-folder"));
    for (const file of ["cloud.md", "link.md", "unreadable.md", "cloud-folder/nested.md"]) {
      fs.writeFileSync(path.join(root, file), "sample");
    }
    const fakeRead = ((dir: string, options: unknown, callback: (err: NodeJS.ErrnoException | null, entries: fs.Dirent[]) => void) => {
      fs.readdir(dir, options as { withFileTypes: true }, (err, entries) => {
        if (err) return callback(err, []);
        callback(null, entries.map((entry) => {
          if (!["cloud.md", "cloud-folder", "link.md", "unreadable.md"].includes(entry.name)) return entry;
          const misleading = Object.create(entry) as fs.Dirent;
          misleading.isSymbolicLink = () => true;
          misleading.isDirectory = () => false;
          misleading.isFile = () => false;
          return misleading;
        }));
      });
    }) as fastGlob.FileSystemAdapter["readdir"];
    const fakeLstat = ((filename: string, callback: (err: NodeJS.ErrnoException | null, stats: fs.Stats) => void) => {
      if (filename.endsWith("unreadable.md")) {
        return callback(Object.assign(new Error("denied"), { code: "EACCES" }), fs.statSync(filename));
      }
      fs.lstat(filename, (err, stats) => {
        if (err) return callback(err, stats);
        if (filename.endsWith("link.md")) stats.isSymbolicLink = () => true;
        callback(null, stats);
      });
    }) as fastGlob.FileSystemAdapter["lstat"];
    const source = { readdir: fakeRead, lstat: fakeLstat };
    const opts = { cwd: root, onlyFiles: true, followSymbolicLinks: false };
    expect(await fastGlob("**/*.md", { ...opts, fs: source })).toEqual([]);
    const found = await fastGlob("**/*.md", { ...opts, fs: windowsCloudGlobFs(source) });
    expect(found.sort()).toEqual(["cloud-folder/nested.md", "cloud.md"]);
  });
});
