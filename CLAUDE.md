# CLAUDE.md

Splinter: a Twin of one person built from their own data, and a research study. Terms are in `CONTEXT.md`; requirements in `docs/REQUIREMENTS.md`; the module design in `docs/design/2026-12-05/`.

## Workflow
- Branch from the latest `origin/main`: `claude/feature/<kebab>`, `claude/fix/<kebab>`, `claude/docs/<kebab>`.
- Open PRs as drafts. **Squash-merge a PR you opened once every check is green, without waiting for the Owner** (Owner's standing permission, 2026-12-05). A red check is investigated and fixed first.
- One concern per PR. Conventional-commit prefixes (`feat:`, `fix:`, `docs:`, `test:`, `ci:`, `chore:`, `refactor:`).
- Bots (FOSSA, Gitar, GitGuardian) are advisory except a real secret finding.

## Rules
- Reuse first: a maintained open-source library before our own code; record its licence. GPL code is server-side only.
- Real Owner or Counterpart data never enters the repo, tests or fixtures; use `splinter.synthetic`.
- Every decision, experiment and deviation is appended to `docs/RESEARCH_LOG.md` with a [Certain]/[Likely]/[Guessing] tag.

## Checks
- `cd core && uv venv && uv pip install -e '.[dev]' && uv run --no-sync pytest -q`
