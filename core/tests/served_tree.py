"""The served app's module tree, for the check that it never reaches the service-role key (S4a/S4b).

`import_closure(roots)` follows `import` and `from ... import` statements (relative and absolute) from the
named modules through `src/splinter`, so a new import chain into the Owner CLI cannot hide."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "splinter"
SERVED_ROOTS = ("twin.app", "twin.ask", "twin.serve")


def import_closure(roots: tuple[str, ...]) -> set[str]:
    """Every module under src/splinter that `roots` import, directly or through each other (relative and absolute)."""
    seen, todo = set(), list(roots)
    while todo:
        mod = todo.pop()
        path = SRC / (mod.replace(".", "/") + ".py")
        if mod in seen or not path.exists():
            if (SRC / mod.replace(".", "/") / "__init__.py").exists() and mod not in seen:
                seen.add(mod)
            continue
        seen.add(mod)
        tree = ast.parse(path.read_text())
        pkg = mod.rsplit(".", 1)[0] if "." in mod else ""
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom):
                base = (node.module or "") if node.level == 0 else ".".join(filter(None, [*pkg.split(".")[: len(pkg.split(".")) - (node.level - 1)], node.module or ""]))
                base = base.removeprefix("splinter.")
                names = [base] + [f"{base}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name.removeprefix("splinter.") for a in node.names]
            todo += [n for n in names if n]
    return seen
