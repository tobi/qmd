---
name: contribute
description: Contribute to the QMD codebase — layout, build, test, lint, changelog, and hard project rules. Use when editing QMD source, writing tests, preparing a PR, or asking how to develop this repo.
license: MIT
compatibility: Requires a checkout of tobi/qmd with Bun (>=1) and Node (>=22).
metadata:
  author: tobi
  version: "2.9.0"
---

# Contribute to QMD

Guidance for agents changing this repository. For *using* QMD as a search tool,
prefer the `qmd` skill. For cutting a release, use the `release` skill.

## Stack and layout

- Runtime: TypeScript, runs on **Node (>=22)** and **Bun**. Prefer `bun` for
  install and local CLI (`bun` not `node`, `bun install` not `npm install`).
- Package: `@tobilu/qmd` — binary wrapper at `bin/qmd`, compiled JS in `dist/`.
- Source: `src/` (CLI in `src/cli/`, MCP in `src/mcp/`, core index/search under
  `src/`).
- Tests: `test/` — Vitest (Node) and Bun's test runner share fixtures.
- Skills / plugins: `skills/`, `.agents/plugins/`, `.claude-plugin/`,
  `.codex-plugin/`, `.mcp.json`. Do **not** add `.cursor-plugin` files.

Architecture (high level):

- SQLite FTS5 for BM25 full-text search
- sqlite-vec for vector similarity
- node-llama-cpp for embeddings, reranking, and query expansion
- Reciprocal Rank Fusion (RRF) to merge ranked lists
- Chunking: ~900 tokens with 15% overlap; markdown prefers headings; code can
  use AST boundaries via `--chunk-strategy auto`

Index location: `~/.cache/qmd/index.sqlite`. **Never** edit that database by
hand.

## Commands you will actually run

```sh
bun install
bun src/cli/qmd.ts <command>   # run CLI from source
npm run build                  # tsc → dist/ via scripts/build.mjs
npm run lint                   # oxlint (anti-slop fence)
npm test                       # scripts/test-all.mjs (Node + Bun suites)
npm run test:types             # tsc --noEmit on build config
npm run test:unit              # Vitest + bun test over test/
```

Focused loops:

```sh
npx vitest run --reporter=verbose test/path/to/file.test.ts
bun test --preload ./src/test-preload.ts test/path/to/file.test.ts
```

## Hard rules (do not violate)

1. **Do not** run `qmd collection add`, `qmd embed`, or `qmd update`
   automatically in this repo. Write the commands for a human if indexing is
   needed.
2. **Do not** run `bun build --compile`. It overwrites the `qmd` shell wrapper
   and breaks sqlite-vec. The `qmd` file in `bin/` must stay a shell script
   that launches compiled JS from `dist/`.
3. **Do not** modify the SQLite index directly.
4. Pin dependency versions exactly (no `^` / `~`). Update `bun.lock` with
   `bun install` when `package.json` changes.
5. Add user-facing notes under `## [Unreleased]` in `CHANGELOG.md` as you change
   behavior. Follow Keep a Changelog; credit external PRs as
   `#NNN (thanks @username)`.
6. Keep plugin versions in lockstep with `package.json` when you bump a release:
   `.claude-plugin/marketplace.json`, `.claude-plugin/plugin.json`, and
   `.codex-plugin/plugin.json`. The release script stamps these.

## Where to look before editing

| Concern | Start here |
| --- | --- |
| CLI surface | `src/cli/qmd.ts`, `CLAUDE.md`, `README.md` |
| MCP tools / HTTP | `src/mcp/server.ts`, `skills/qmd/references/mcp-setup.md` |
| Search / ranking | tests under `test/` plus README “How search works” |
| Processors | `docs/PROCESSORS.md` |
| Query syntax | `docs/SYNTAX.md` |
| Lint fence | `oxlint.config.ts`, `tools/oxlint/anti-slop/` |
| Release / hooks | `skills/release/SKILL.md`, `scripts/release.sh` |

## Change hygiene

- Prefer the smallest diff that fixes the bug or adds the feature.
- Match existing naming, imports, and test style in neighboring files.
- After touching TypeScript, run `npm run lint` and the relevant unit tests.
- If MCP or CLI output contracts change, update tests that assert them and the
  README / skill docs that describe them.
- Interface notes for visual or output-contract work belong in `DESIGN.md` when
  the project uses that checklist.

## Plugin marketplace files

Primary agent-agnostic catalog: `.agents/plugins/marketplace.json`.

Claude Code and Codex also ship manifests (`.claude-plugin/`, `.codex-plugin/`)
so those clients can install the same skills. Skills live under `skills/<name>/`
with a `SKILL.md` each. Keep skill paths `./`-relative in manifests.
