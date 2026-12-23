"""Every private file is written and read through `splinter.private_files`, and a file of rows is split at newlines only
(#212). This reads the source, so a new hand-rolled reader or writer fails here: use the module, or add a line with a reason."""

from __future__ import annotations

import ast
from pathlib import Path

import splinter

SRC = Path(splinter.__file__).parent

# (module, what is split): why this `.splitlines()` does not cut a row of a JSON Lines file.
SPLIT_OK = {
    ("eval/data_counts.py", "a.canary.read_text(encoding='utf-8')"): "canary strings, one per line, not JSON",
    ("eval/decision_runner.py", "reply"): "a model's reply, not a file",
    ("eval/decisions.py", "args.drop_flagged.read_text(encoding='utf-8')"): "item ids, one per line, not JSON",
    ("eval/exp001.py", "raw.decode('utf-8')"): "runs on another machine over invented text",
    ("eval/leak_audit.py", "i"): "checks that an id holds no line break",
    ("eval/questions.py", "path.read_text(encoding='utf-8')"): "names, one per line, not JSON",
    ("eval/rating_trials.py", "data.decode('utf-8-sig')"): "hashes, one per line, not JSON",
    ("eval/retrieval_bench.py", "__doc__"): "a docstring",
    ("ingestion/parsers/calls.py", "path.read_text(encoding='utf-8-sig', errors='replace')"): "an export's own text format",
    ("ingestion/parsers/gmail.py", "path.read_text(encoding='utf-8-sig')"): "addresses, one per line, not JSON",
    ("privacy/judge.py", "whole"): "its own ASCII-escaped rows",
    ("privacy/names.py", "path.read_text(encoding='utf-8')"): "names, one per line, not JSON",
    ("voice/elicitation_export.py", "Path(path).read_text(encoding='utf-8')"): "names, one per line, not JSON",
    ("voice/generate.py", "meta.read_text(encoding='utf-8')"): "one line of a metadata file",
    ("voice/verify_claims.py", "files['train.jsonl'].decode('utf-8')"): "runs on another machine over invented text",
    ("voice/verify_claims.py", "block"): "a runbook's commands",
    ("voice/verify_claims.py", "help_text"): "a command's help text",
}

# module: why it opens a file for writing itself.
WRITE_OK = {
    "private_files.py": "the module",
    "synthetic.py": "invented corpus",
    "eval/exp001.py": "runs on another machine over invented text",
    "eval/results_tables.py": "aggregate-only tables, meant for the public repo",
    "eval/data_counts.py": "--out holds counts only, meant for the public repo",
    "eval/retrieval_bench.py": "a benchmark report, counts and scores only",
    "eval/h2a.py": "--report-out holds counts only",
    "ingestion/parsers/whatsapp.py": "a temporary directory",
    "privacy/judge.py": "appends replies at mode 600 and repairs a torn last line",
    "voice/verify_fixture.py": "invented fixtures",
}


def _writes(call: ast.Call) -> bool:
    f = call.func
    name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
    if name in ("write_text", "write_bytes"):
        return True
    if isinstance(f, ast.Attribute) and ast.unparse(f) == "os.open":
        return True
    if name != "open":
        return False
    at = 1 if isinstance(f, ast.Name) else 0  # open(path, mode) and path.open(mode)
    modes = [k.value for k in call.keywords if k.arg == "mode"] + call.args[at:at + 1]
    return any(isinstance(m, ast.Constant) and isinstance(m.value, str) and set(m.value) & set("wax+") for m in modes)


def _calls():
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                yield path.relative_to(SRC).as_posix(), node


# Names that moved to `private_files`, and the modules that were their homes.
MOVED = {"PUBLIC_MARKER", "PublicRepoError", "public_repo_roots", "refuse_public_repo", "write_private", "_open_append_private"}
OLD_HOMES = {"splinter.feedback.export", "splinter.eval.questions"}


def _old_home_uses(path: Path, package: tuple[str, ...]):
    """The moved names `path` takes from an old home, by `from ... import` or as an attribute of the imported module."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        base = [*package[: len(package) - node.level + 1], node.module] if node.level else [node.module]
        mod = ".".join(p for p in base if p)
        for a in node.names:
            if mod in OLD_HOMES and a.name in MOVED:
                yield a.name
            if f"{mod}.{a.name}" in OLD_HOMES:
                modules.add(a.asname or a.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in MOVED and isinstance(node.value, ast.Name) and node.value.id in modules:
            yield node.attr


def test_no_module_or_test_takes_a_moved_name_from_its_old_home():
    files = [(p, ("splinter", *p.relative_to(SRC).parts[:-1])) for p in SRC.rglob("*.py")]
    files += [(p, ()) for p in Path(__file__).parent.glob("*.py")]
    assert [(p.name, name) for p, package in files for name in _old_home_uses(p, package)] == [], "import it from splinter.private_files"


def test_no_module_splits_a_file_of_rows_on_its_own():
    found = {(m, ast.unparse(c.func.value)) for m, c in _calls() if isinstance(c.func, ast.Attribute) and c.func.attr == "splitlines"}
    assert sorted(found - set(SPLIT_OK)) == [], "read rows with private_files.read_rows"
    assert sorted(set(SPLIT_OK) - found) == [], "remove the unused entry"


def test_no_module_opens_a_file_for_writing_on_its_own():
    found = {m for m, c in _calls() if _writes(c)}
    assert sorted(found - set(WRITE_OK)) == [], "write with private_files.write_private or appending"
    assert sorted(set(WRITE_OK) - found) == [], "remove the unused entry"
