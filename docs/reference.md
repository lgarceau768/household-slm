# reference/: read-only HRC checkout

`reference/household-report-card` is a shallow clone of the private household-report-card (HRC) repo, default
branch. It exists so agents and scripts working in this repo can read the real tool schemas, categorizer prompts and
API without reaching into the operator's own HRC checkouts.

- **Read only.** Never edit, commit, branch or build inside it from here. Changes to HRC belong in HRC's own repo.
- **Not vendored.** `reference/` is in `.gitignore`: it is private code, so it is never committed, copied into
  fixtures, or added as a submodule.
- **Refresh:** `bash scripts/sync_reference.sh` clones it if missing, otherwise fast-forwards it (and refuses if it
  has local changes). Override the remote with `HRC_REFERENCE_URL`.
- It is separate from `$HRC_REPO` (the operator's working checkout, see AGENTS.md) and from `hrc-db-export`; this
  script never touches either.

Where to look (paths inside the clone):

| What | Path |
|---|---|
| Agent tool definitions | `apps/server/src/intel/agent/tools.ts` |
| Agent loop, verification, recall | `apps/server/src/intel/agent/{runner,verify,recall,record}.ts` |
| Transaction categorizer | `apps/server/src/pipeline/categorize.ts`, `apps/server/src/taxonomy.ts` |
| HTTP API | `apps/server/src/api.ts` |
| LLM provider wiring | `apps/server/src/llm/` |
