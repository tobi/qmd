import * as fs from "node:fs";
import path from "node:path";
import type fastGlob from "fast-glob";

export function windowsCloudGlobFs(source: Partial<fastGlob.FileSystemAdapter> = {}): Partial<fastGlob.FileSystemAdapter> {
  const read: fastGlob.FileSystemAdapter["readdir"] = source.readdir ?? fs.readdir;
  const lstat: fastGlob.FileSystemAdapter["lstat"] = source.lstat ?? fs.lstat;
  const readdir = (
    directory: string,
    options: { withFileTypes: true } | ((error: NodeJS.ErrnoException | null, names: string[]) => void),
    callback?: (error: NodeJS.ErrnoException | null, entries: fs.Dirent[]) => void,
  ): void => {
    if (typeof options === "function") {
      read(directory, options);
      return;
    }
    read(directory, options, (error, entries) => {
      if (error) {
        callback!(error, []);
        return;
      }
      Promise.all(entries.map((entry) => {
        if (!entry.isSymbolicLink()) return Promise.resolve(entry);
        return new Promise<typeof entry>((resolve) => {
          lstat(path.join(directory, entry.name), (statError, stats) => {
            if (statError || stats.isSymbolicLink()) {
              resolve(entry);
              return;
            }
            resolve({
              name: entry.name,
              isFile: () => stats.isFile(),
              isDirectory: () => stats.isDirectory(),
              isSymbolicLink: () => false,
              isBlockDevice: () => stats.isBlockDevice(),
              isCharacterDevice: () => stats.isCharacterDevice(),
              isFIFO: () => stats.isFIFO(),
              isSocket: () => stats.isSocket(),
            });
          });
        });
      })).then((corrected) => callback!(null, corrected as fs.Dirent[]));
    });
  };
  return { ...source, readdir: readdir as fastGlob.FileSystemAdapter["readdir"] };
}
