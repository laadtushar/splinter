# Claude setup for this repository

Which plugins and connectors a session working on Splinter uses, and why. Every plugin and connector on the Owner's Claude account was checked against this repository on 2026-12-31. The account also serves other work, so nothing is removed from it: this page and `.claude/settings.json` cover Splinter only.

## Plugins

`.claude/settings.json` turns off 34 of the account's 37 plugins. Three stay on:

| Plugin | Used here for |
|---|---|
| `supermatt` | The engineering skills. `docs/agents/` holds its configuration. |
| `modularity` | The code structure reviews in `docs/modularity-review/`. |
| `claude-science` | The paper: reference checks, literature search, statistics, figures. |

Four `supermatt` skills do something that a rule here forbids, so do that step by hand:

- `ship-pr` opens a PR that is not a draft; open a draft.
- `commit` commits on the current branch, `main` included; branch first.
- `orchestrate` answers its workers' permission prompts itself; leave each prompt to the Owner.
- `to-spec`, `to-tickets`, `triage` and `wayfinder` write public issues; invented names and totals only.

### Why the others are off

- **Same job as one that stays:** `mattpocock-skills` and `engineering` (with `supermatt`), `data` and `sci-bio-literature` (with `claude-science` and PubMed), `desktop-commander` and `pdf-viewer` (with the tools a session already has).
- **Not our tools:** `ai` moves code to Pydantic AI; `gsap-skills` animates web pages; `api-doc-generator`, `api-load-tester`, `logoloom`, `frontend-design`, `design`, `modern-web-guidance` (runs the newest published npm package each time, unpinned) and `delphi-dev` have no step in the plan.
- **`huggingface-skills`:** we train with our own loop (`core/src/splinter/voice/train.py`), and its tracker makes public pages unless told otherwise. The Hugging Face connector covers model look-ups.
- **`vercel`:** nothing is deployed yet, and it reports usage to Vercel by default. Turn it on for the deploy.
- **Other fields:** the 11 biology and chemistry `sci-*` plugins, `finance`, `marketing`, `market-researcher`, `product-management`, `productivity`, `cowork-plugin-management`.

### Where the file takes effect

| Session | Effect |
|---|---|
| Terminal, started in this repository | Yes, by the [plugin guide](https://code.claude.com/docs/en/plugins/loading.md#control-which-synced-plugins-load) ("To keep the plugin out of a project's terminal sessions, set the same key in the project's committed `.claude/settings.json`"). Not run here. |
| Cloud thread in a Claude project | Not by itself. Tested on 2026-12-31 with Claude Code 2.1.358: all 37 still loaded. The cloud environment's setup script has to copy the list to `~/.claude/settings.json`; with that, 3 plugins and 81 skills loaded instead of 37 and 275. |

The setup script, run from the folder that holds the clones:

```bash
#!/bin/bash
# Turns off, for this project only, the plugins that splinter/.claude/settings.json marks false.
list=splinter/.claude/settings.json
mine="$HOME/.claude/settings.json"
if [ -f "$list" ]; then
  mkdir -p "$HOME/.claude"
  [ -s "$mine" ] || echo '{}' > "$mine"
  jq -s '.[0].enabledPlugins += (.[1].enabledPlugins // {} | with_entries(select(.value == false))) | .[0]' \
    "$mine" "$list" > "$mine.new" && mv "$mine.new" "$mine"
fi || true
exit 0
```

To bring a plugin back, delete its line from `.claude/settings.json`. A plugin newly added to the account is on until it gets a line. Check with `claude plugin list`.

## Connectors

A connector cannot be switched off for one project: turning it off in a thread also turns it off for new threads and chats on the account ([Claude projects](https://code.claude.com/docs/en/claude-projects.md)). So this list is a rule for the session, not a lock. Use these, and ask the Owner before using any other:

| Connector | For | Limit |
|---|---|---|
| Lacuna, PubMed, Firecrawl | Papers and web pages | Search words hold no real data. Firecrawl costs credits. |
| Hugging Face | Looking up public models | Read only; nothing is uploaded. |
| Kaggle | Short checks on a free GPU | Invented text only (`docs/research/training-protocol.md`). |
| Modal | Training runs | What may go there, and the free-credit limit: `docs/research/training-protocol.md` and `docs/RESEARCH_LOG.md`. |
| Adaption | Training | Only what FR-5.3 in `docs/REQUIREMENTS.md` allows. |
| Google Drive | The Owner's raw exports | Read only; never share, move or delete. |
| Supabase, Vercel, Resend | The deploy | Not before the deploy starts; each change on the Owner's word. |

## Looked at and not added

- **Setup optimisers:** Claude Code's own `/doctor`, `/context` and `/skill-doctor` do this. Anthropic's `claude-code-setup` and `claude-md-management` plugins overlap with them; `claude-code-templates` is a large third-party catalogue, more outside code than this repository should take in.
- **OpenAlex connector:** `claude-science` already reads OpenAlex and Crossref; what it needs is network access to `api.openalex.org` and `api.crossref.org`, which the built-in cloud environment refuses.
- **promptfoo:** a tool for attack tests on the Twin. Whether to use it is a method decision for `research-check`, with #247.
- **A deep security scan (Anthropic's Claude Security plugin):** worth one run before friends use the live Twin.
- **Supabase's own plugin:** overlaps with the access tests in `core/tests/` and the connector's advisers.
