import { homedir as osHomedir } from "node:os";

export function qmdHomedir(): string {
  return process.env.HOME || process.env.USERPROFILE || osHomedir() || "/tmp";
}

function rooted(path: string): string {
  return path.startsWith("/") ? path : `/${path}`;
}

/**
 * Whether a collection context set at `contextPath` applies to `filePath`:
 * the same path, or anything below it. Compared by whole path segments, so a
 * context at `/work` does not reach `/workshop/notes.md`.
 */
export function contextPathCovers(contextPath: string, filePath: string): boolean {
  const base = rooted(contextPath).replace(/\/+$/, "");
  const target = rooted(filePath);
  return target === base || target.startsWith(`${base}/`);
}
