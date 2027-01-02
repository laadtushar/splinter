#!/bin/bash
# Prepares Claude Code for this project only. A Claude cloud environment's setup
# script calls it before Claude starts; docs/agents/claude-setup.md says why.
# A step that fails prints a line and the session still starts.
set -u
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
list="$repo/.claude/settings.json"
mine="$HOME/.claude/settings.json"

# The peer-review plugin. Changing the commit is an upgrade: read the changes first.
ars=academic-research-skills
ars_url=https://github.com/Imbad0202/academic-research-skills.git
ars_commit=8fe2f06ed7059b66aa07f40e0ecbfdfb4189dfbb # release v3.24.7
ars_dir="$HOME/.claude/vendor/$ars"

# 1. Turn off the account plugins that the repository marks false.
#    ARS_UPDATE_CHECK=0 stops the plugin's daily version check: its version is fixed here.
mkdir -p "$HOME/.claude"
[ -s "$mine" ] || echo '{}' > "$mine"
jq -s '.[0].enabledPlugins += (.[1].enabledPlugins // {} | with_entries(select(.value == false)))
       | .[0].env.ARS_UPDATE_CHECK = "0" | .[0]' "$mine" "$list" > "$mine.new" \
  && mv "$mine.new" "$mine" || echo "claude_setup: the plugin list was not applied"

# 2. Install the peer-review plugin at the fixed commit.
install_ars() {
  [ -d "$ars_dir/.git" ] || git init -q "$ars_dir" || return 1
  git -C "$ars_dir" fetch -q --depth 1 "$ars_url" "$ars_commit" || return 1
  git -C "$ars_dir" checkout -q --detach "$ars_commit" || return 1
  claude plugin marketplace add "$ars_dir" || return 1
  claude plugin install "$ars@$ars" --scope user
}
install_ars < /dev/null || echo "claude_setup: $ars was not installed"
exit 0
