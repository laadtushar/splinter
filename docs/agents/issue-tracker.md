# Issue tracker: GitHub

Issues and specs for this repo live as GitHub issues on `laadtushar/splinter`. Use `gh api` (REST) for every operation: cloud sessions refuse `gh issue` and `gh pr`, which go through GraphQL, and the REST calls work everywhere.

**This repo is public.** Maps, tickets and comments hold no real Owner or Counterpart data, names or excerpts: aggregates only, as in PRs. Real data stays in the private data repository.

## Conventions

`R=repos/laadtushar/splinter` below.

- **Create an issue**: `gh api $R/issues -f title="..." -f body="$(cat <<'MD' ... MD)" -f 'labels[]=<name>'`. Returns the issue; `.number` is its `#`, `.id` its database id.
- **Read an issue**: `gh api $R/issues/<n> --jq '.title, .state, ([.labels[].name] | join(", ")), .body'` and its comments with `gh api $R/issues/<n>/comments --paginate --jq '.[] | "--- \(.user.login): \(.body)"'`.
- **List issues**: `gh api "$R/issues?state=open&labels=<a>,<b>&per_page=100" --paginate --jq '[.[] | select(.pull_request | not) | {number, title, labels: [.labels[].name]}]'`. The issues endpoint also returns PRs; the `select` drops them.
- **List children**: `gh api $R/issues/<n>/sub_issues --paginate --jq '.[] | select(.state == "open") | "\(.number) blocked_by=\(.issue_dependencies_summary.blocked_by) \(.title)"'`.
- **Comment on an issue**: `gh api $R/issues/<n>/comments -f body="..."`
- **Apply / remove labels**: `gh api $R/issues/<n>/labels -f 'labels[]=<name>'`; `gh api -X DELETE $R/issues/<n>/labels/<name>`
- **Create a missing label**: `gh api $R/labels -f name="<name>" -f color="ededed"` (a 422 means it already exists).
- **Close**: comment first, then `gh api -X PATCH $R/issues/<n> -f state=closed` (`-f state_reason=not_planned` for out of scope).

## Pull requests as a triage surface

**PRs as a request surface: no.** _(Set to `yes` if this repo treats external PRs as feature requests; `/triage` reads this flag.)_

When set to `yes`, PRs run through the same labels and states as issues: read with `gh api $R/pulls/<n>` and its diff with `gh api $R/pulls/<n> -H 'Accept: application/vnd.github.diff'`; list external PRs with `gh api "$R/pulls?state=open" --paginate --jq '[.[] | select(.author_association | IN("CONTRIBUTOR", "FIRST_TIME_CONTRIBUTOR", "NONE")) | {number, title, body, author: .user.login, labels: [.labels[].name]}]'`; comment, label and close through the issue routes above (a PR is an issue for those).

GitHub shares one number space across issues and PRs, so a bare `#42` may be either: `gh api $R/issues/42 --jq 'if .pull_request then "pr" else "issue" end'`.

## When a skill says "publish to the issue tracker"

Create a GitHub issue.

## When a skill says "fetch the issue"

Run the **Read an issue** commands above.

## Wayfinding operations

Used by `/wayfinder`; `/to-tickets` uses **Blocking** too. The **map** is a single issue with **child** issues as tickets.

- **Map**: a single issue labelled `wayfinder:map`, holding the Destination / Notes / Decisions so far / Added so far / Not yet specified / Out of scope body. Create it with the **Create an issue** call and `-f 'labels[]=wayfinder:map'`.
- **Child ticket**: an issue linked to the map as a GitHub sub-issue: `gh api $R/issues/<map>/sub_issues -F sub_issue_id=<child-db-id>`. Labels: `wayfinder:<type>` (`research`/`prototype`/`grilling`/`task`). Once claimed, the ticket is assigned to the driving dev.
- **Blocking**: GitHub's native issue dependencies: `gh api $R/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>`, where `<blocker-db-id>` is the blocker's database id (`gh api $R/issues/<n> --jq .id`), not the `#number`. `issue_dependencies_summary.blocked_by` counts open blockers only. A ticket is unblocked when every blocker is closed.
- **Frontier query**: the **List children** call; keep those with `blocked_by == 0` and no assignee (add `.assignees | length` to the `--jq`); first in map order wins.
- **Claim**: `gh api $R/issues/<n>/assignees -f 'assignees[]=laadtushar'`, the session's first write.
- **Resolve**: comment the answer, close the issue, then append a context pointer (gist + link) to the map's Decisions-so-far by PATCHing the map's body (`gh api -X PATCH $R/issues/<map> -f body="..."`).
