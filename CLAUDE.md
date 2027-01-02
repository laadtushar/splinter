# CLAUDE.md

Splinter: a Twin of one person built from their own data, and a research study. Terms are in `CONTEXT.md`; requirements in `docs/REQUIREMENTS.md`; the module design in `docs/design/2026-12-05/`.

## Workflow
- Branch from the latest `origin/main`: `claude/feature/<kebab>`, `claude/fix/<kebab>`, `claude/docs/<kebab>`.
- Open PRs as drafts. **Squash-merge a PR you opened once every check is green, without waiting for the Owner** (Owner's standing permission, 2026-12-05). A red check is investigated and fixed first.
- One concern per PR. Conventional-commit prefixes (`feat:`, `fix:`, `docs:`, `test:`, `ci:`, `chore:`, `refactor:`).
- Bots (FOSSA, Gitar, GitGuardian) are advisory except a real secret finding.

## Rules
- Reuse first: a maintained open-source library before our own code; record its licence. GPL code is server-side only.
- Real Owner or Counterpart data never enters this repo (it is public), its tests, fixtures, PR text or CI logs; use `splinter.synthetic` and invented names. Real data, labels and consent records live only in the private `laadtushar/splinter-data`; only aggregate counts cross into `docs/RESEARCH_LOG.md`.
- `scripts/leak_guard.py` (CI job `leak-guard`) fails on real-looking emails, phone numbers and the names in the `LEAK_DENYLIST` secret. The secret is not set (found on 2026-12-26: CI had never checked a name), so CI checks only emails and phones and shows a warning: run the guard with the private list before every push. A daily job in the private repository also checks this repo's files, commits, issues and PRs against that list (since 2027-01-02); it finds a name after it is public, so it does not replace the guard. Add a Counterpart's name to that list the day they are added to `consent.tsv`; never write the list into the repo.
- A method decision (what data to collect, how to train, measure, remember or protect) starts with the `research-check` skill in `.claude/skills/`, which updates its row in `docs/research/decision-evidence.md`.
- Every decision, experiment and deviation is appended to `docs/RESEARCH_LOG.md` with a [Certain]/[Likely]/[Guessing] tag.
- Keep every status line true in the same PR that changes it: the README status table, a design doc, a runbook step, the paper plan (`docs/research/paper-method.md` and its "Last updated" line for any change to method, ethics, evaluation or related work). Done when a grep for each name the PR adds, renames or finishes finds no line that still calls it planned, missing or by its old name.
- Build for more than one Owner: the system will be replicated for other Owners and later offered as a hosted service. Per-Owner things (pseudonym key, Records, Grants, Facets, style pools, prompts, consent text, behaviour learners) are keyed by Owner behind a seam; code names no specific Owner. This Owner's data still never leaves the private repo.

## Checks
Done when every line that applies to the change passes.
- Core: `cd core && uv venv && uv pip install -e '.[dev,db,serve]' && SPLINTER_REQUIRE_DB=1 SPLINTER_TEST_DATABASE_URL=<postgres with pgvector> uv run --no-sync pytest -q`. Without `SPLINTER_REQUIRE_DB=1` the database tests skip and the run still looks green. CI runs the suite again as a second Owner (`SPLINTER_TEST_OWNER=B`); run that too when a change touches per-Owner code.
- Web, when `web/` changes: `cd web && pnpm install --frozen-lockfile && pnpm typecheck && pnpm test`.
- Leak guard, from the repo root: `LEAK_DENYLIST=<the private name list> python3 scripts/leak_guard.py`. With the variable unset it stops with an error; `--no-names` checks only emails and phone numbers.

## Agent skills

### Plugins and connectors

`.claude/settings.json` turns off the account's plugins that Splinter does not use. Read `docs/agents/claude-setup.md` before using a connector (which ones are allowed, and what may go to each), before running `supermatt`'s `ship-pr`, `commit` or `orchestrate`, before using any `academic-research-skills` skill (we use its practice peer review; `claude-science` does literature and references, whatever the plugin's start message says), and to bring a plugin back.

### Issue tracker

Issues live in this repo's GitHub Issues (public: no real data in them), driven through `gh api`. See `docs/agents/issue-tracker.md`.

### Triage labels

The seven default labels, each named after its role. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` at the root is the glossary; ADRs in `docs/adr/`. See `docs/agents/domain.md`.

### External peers

`host-only`: reviews stay inside Claude, with no second opinion from another company's model (Owner, 2027-01-02). See `docs/agents/cross-model.json`.
