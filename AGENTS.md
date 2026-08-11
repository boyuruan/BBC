# Repository Guidelines

## Project Overview

BBC is a C++/Python research implementation for large-k approximate nearest
neighbor search. It contains baseline implementations and BBC-enhanced variants
for IVF+PQ/OPQ and IVF+RaBitQ. Treat top-level CMake, scripts, configs, and docs
as the modern entry points; legacy scripts remain beside original
implementations for reproducibility.

## Project Structure & Module Organization

- `src/baselines/opq/` and `src/baselines/rabitq/` contain baseline C++ and
  legacy helper scripts.
- `src/bbc/opq/` and `src/bbc/rabitq/` contain BBC-enhanced implementations,
  including disk-backed async query paths.
- `python/bbc_prep/` holds Python data-preparation utilities.
- `scripts/` provides parameterized build and query wrappers.
- `configs/` stores example environment files; copy these for local dataset
  paths instead of editing source.
- `docs/` contains architecture, async IO, and data-format notes.

## Build, Test, and Development Commands

Start from a local config:

```bash
cp configs/c4-10m.env configs/local.env
${EDITOR:-vi} configs/local.env
scripts/build.sh configs/local.env
```

For a full OPQ + async build, set `BBC_BUILD_OPQ=ON`,
`BBC_BUILD_ASYNC_IO=ON`, `BBC_X86_SIMD_SORT_INCLUDE_DIR`, and
`BBC_X86_SIMD_SORT_LIBRARY_DIR` in the config. Required native dependencies
include CMake 3.20+, a C++17 compiler with AVX2 support, Eigen 3.4, `libaio`,
and `x86-simd-sort`; OPQ async also links `liburing`.

Run query targets through the wrapper:

```bash
scripts/run_query.sh configs/local.env rabitq-baseline
scripts/run_query.sh configs/local.env rabitq-bbc-async
scripts/run_query.sh configs/local.env opq-bbc-async
```

Fast validation commands:

```bash
git diff --check
bash -n scripts/build.sh scripts/run_query.sh
python3 -m py_compile python/bbc_prep/__init__.py python/bbc_prep/utils/io.py
cmake --build "${BBC_BUILD_DIR:-build}" --parallel
```

## Coding Style & Naming Conventions

Use C++17 and keep headers self-contained: include standard headers such as
`<cstdint>` where types are used. Prefer CMake cache variables, config files,
and script arguments over hard-coded absolute paths. Keep new shell scripts
`set -euo pipefail` compatible. Existing C++ style is mixed; make local,
minimal edits and do not reformat legacy files unrelated to the change.

## Testing Guidelines

There is no unified test suite yet. Use successful CMake builds as the primary
compile check, then run the relevant query wrapper against a prepared dataset
when behavior changes. For async IO changes, validate the disk-backed targets:
`bbc_rabitq_search_async`, `opq_search_async`, and `bbc_opq_search_async`.

## Commit & Pull Request Guidelines

Use short imperative commit subjects, matching recent history such as
`Modernize repository layout`, `Wire async IO query paths`, and
`Fix full dependency build`. PRs should describe the affected algorithm family,
list build/test commands run, mention dataset/config assumptions, and avoid
committing generated build directories, local configs, or large result files.

## Project Memory Protocol

This repo is a shared memory hub. Each project's memory lives in
`projects/<name>/memory/` and is surfaced inside that project as a `.memory/`
symlink — created by `memlink`, committed by `memsync`. Treat `.memory/` as the
project's memory surface either way; never move, resolve, or recreate the
symlink unless the user asks.

The format below follows the Claude Code memory convention.

### When To Read

For non-trivial work, read `.memory/MEMORY.md` first — it is the index loaded
each session. Use its one-line summaries to pull only the few files the task
needs; do not bulk-read the directory. If `.memory/` is absent, continue
normally; do not create it just because this file mentions it.

### How To Interpret

Live code, tests, and git state are authoritative for facts that can drift.
Memory is durable context: prior decisions, project constraints, known traps,
user preferences, handoff state. Prefer it for facts expensive to rediscover,
not cheap to verify. If you rely on a drift-prone memory without checking it,
say so briefly.

### Each Memory Is One File

Frontmatter:

```markdown
---
name: kebab-case-slug
description: one-line summary used to judge relevance during recall
metadata:
  type: user | feedback | project | reference
---
```

- `user` — who the user is: role, expertise, durable preferences.
- `feedback` — how to work with them: corrections and confirmed approaches, with the why.
- `project` — ongoing work, goals, constraints not derivable from code or git; use absolute dates.
- `reference` — pointers to external resources (URLs, dashboards, tickets).

Body: state the fact. For `feedback` and `project`, follow with **Why:** and
**How to apply:** lines. Link related memories with `[[other-slug]]`.

### What To Write

Only durable, project-specific facts: accepted decisions, collaboration rules,
current build/branch/handoff state, non-obvious structure maps, known traps,
deferred leftovers with the evidence that motivated them.

Do not write: secrets or tokens, bulky logs or transcripts, generic advice,
unverified guesses stated as fact, or short-lived things cheap to rediscover
from code. Do not duplicate what the repo already records (code structure, past
fixes, git log).

### Before Writing

Search `MEMORY.md` and nearby files for an existing topic; update that file
rather than create a duplicate. Delete memories that turn out wrong. Preserve
uncertainty — if something was not run, say so; never fabricate benchmark, test,
or experiment outcomes.

### The Index

`MEMORY.md` is the index: one line per memory, no frontmatter.

```markdown
- [Human Title](slug.md) — high-signal hook: current status, decisive constraint, canonical pointer
```

Whenever you add, rename, or materially change a memory, update `MEMORY.md` in
the same edit. Inside bodies link with `[[slug]]`; inside `MEMORY.md` use normal
Markdown links.

### Safety

Project memories belong under `.memory/`, not global user-memory paths, unless
the user asks otherwise. Do not rewrite unrelated memories while recording one
fact. If a memory conflicts with current code or the user's request, surface the
conflict and let the user decide.

<!-- driftseal -->
<!-- driftseal-version: 4 -->

## Agent protocol: intent write-ahead log

This repo uses DriftSeal (`driftseal`) to prevent agent drift. Every work round:

1. **Write intent first**, before modifying a file or running a mutating command:
   `driftseal begin "<what this round will accomplish>" --verify "<command or check that proves it>"`.
   Add one `--decision <id>` for each existing decision this round may change.
2. **Execute only the intent.** Scope change? Close the current intent
   (`driftseal end -s partial|abandoned -n "<why>"`) and `driftseal begin` a new one.
3. **Verify, then close**: run the declared verification, then
   `driftseal end -s completed|partial|failed|abandoned -n "<what happened>" -r "<verify output>"`.
   Never report success without closing the intent.
   Before closing a linked intent as `completed` or `partial`, reconcile every
   declared decision with `driftseal decision update <id> --status <status> --note "<why>"`.
   DriftSeal rejects a successful close when a declared decision was not reconciled.
   Do not edit a decision after reconciling it; run `decision update` again so
   the final content hash is recorded. Interrupted reconciliation is recovered
   by the next linked `decision update` or successful `end`. Closing as
   `failed` or `abandoned` cancels pending recovery for that intent.
   An authorized Git commit that only stages and records the verified changes and
   just-closed log finalizes that round without requiring a new intent. Any content
   change made while preparing the commit does require a new intent.
4. **Re-anchor after context loss**: run `driftseal status` and `driftseal log --last 3` before
   doing anything else. The open intent is the source of truth.

Log: `.intent-log/events.jsonl` (override with `$DRIFTSEAL_HOME`); commit it with the code.
<!-- /driftseal -->

<!-- driftseal-decisions -->
<!-- driftseal-decisions-version: 4 -->

## Agent protocol: decision log

Record a MADR document only when it preserves decision context that cannot be
recovered from the intent log and Git history: a rejected or deferred path worth
revisiting, non-obvious rationale behind a long-lived or costly-to-reverse accepted
choice, or a deprecated or superseded decision. Do not record routine, local,
readily reversible choices.

`driftseal decision add "<title>" --context "<problem and constraints>" --outcome "<decision and rationale>" --option "<considered option>" --consequence "<result>"`

Add one `--driver`, `--option`, or `--consequence` flag per item. Use
`--status proposed|accepted|rejected|deferred|deprecated|superseded` when needed.
Use `proposed` for a choice still under active consideration. Use `deferred`
for a deliberately postponed choice and include its revisit trigger.
Count postponed choices with `driftseal decision list --status deferred --count`,
then review them with `driftseal decision list --status deferred`.
When an intent declares an existing decision with `--decision <id>`, use
`driftseal decision update` to record its status transition or explicit confirmation.
Commit `.decision-log/` with the code.
<!-- /driftseal-decisions -->
