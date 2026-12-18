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
- `scripts/leak_guard.py` (CI job `leak-guard`) fails on real-looking emails, phone numbers and the names in the `LEAK_DENYLIST` secret. Add a Counterpart's name to that secret the day they are added to `consent.tsv`; never write the list into the repo.
- Every decision, experiment and deviation is appended to `docs/RESEARCH_LOG.md` with a [Certain]/[Likely]/[Guessing] tag.
- Keep the paper plan current: a change to method, ethics, evaluation or related work updates `docs/research/paper-method.md` and its "Last updated" line in the same PR. Done when the plan names no superseded decision.
- Build for more than one Owner: the system will be replicated for other Owners and later offered as a hosted service. Per-Owner things (pseudonym key, Records, Grants, Facets, style pools, prompts, consent text, behaviour learners) are keyed by Owner behind a seam; code names no specific Owner. This Owner's data still never leaves the private repo.

## Checks
- `cd core && uv venv && uv pip install -e '.[dev]' && uv run --no-sync pytest -q`
- `python3 scripts/leak_guard.py` from the repo root

## Agent skills

### Issue tracker

Issues live in this repo's GitHub Issues (public: no real data in them), driven through `gh api`. See `docs/agents/issue-tracker.md`.

### Triage labels

The seven default labels, each named after its role. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` at the root is the glossary; ADRs in `docs/adr/`. See `docs/agents/domain.md`.

### External peers

`auto`: the Claude or Codex adapter chosen from the host. See `docs/agents/cross-model.json`.
