"""The live side of the package borrows from the study's (`eval`, `voice`) only where this list says so, and the list can only
shrink (docs/modularity-review/2026-12-23, issue 2, step 1). The study stays still once the paper is done while the live side
goes on changing, so every new line here would tie the two together again. Put shared code on the live side instead and let the
study import it. Imports inside functions count; an entry that is no longer used must go."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "splinter"
STUDY = ("eval", "voice")

TODAY = {
    "feedback/build.py": {"eval.testset"},
    "feedback/exemplars.py": {"eval.decision_runner"},
    "feedback/export.py": {"eval.elicitation_arms", "eval.testset"},
    "store/embedding.py": {"eval.retrieval_bench", "eval.retrieval_select", "eval.testset"},
    "store/evaluation.py": {"eval.testset"},
    "store/feedback_export.py": {"eval.testset"},
    "store/load.py": {"eval.freeze_input"},
    "store/postgres.py": {"eval.retrieval_bench", "eval.testset"},
    "store/retrieval.py": {"eval.retrieval_bench"},
    "store/sealed.py": {"eval.frozen"},  # moved out of store/embedding.py on 2026-12-31: the loader, prune and the service need it too
    "store/training_export.py": {"voice.export"},
    "twin/review.py": {"eval.testset"},
    "twin/serve.py": {"eval.testset"},
}


def borrowed(root: Path) -> dict[str, set[str]]:
    """{live file: the study modules it imports}, for every file under `root` outside the study's own packages."""
    out: dict[str, set[str]] = {}
    for path in sorted(root.rglob("*.py")):
        where = path.relative_to(root)
        if where.parts[0] in STUDY:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                package = ("splinter", *where.parts[:-1])
                base = ".".join([*package[:len(package) - node.level + 1], node.module or ""]).rstrip(".") if node.level else node.module
                names = [base, *(f"{base}.{a.name}" for a in node.names)] if base in ("splinter", *(f"splinter.{s}" for s in STUDY)) else [base]
            for name in names:
                parts = name.split(".")
                if parts[0] == "splinter" and len(parts) > 2 and parts[1] in STUDY:
                    out.setdefault(where.as_posix(), set()).add(".".join(parts[1:3]))
    return out


def test_the_live_side_imports_no_more_of_the_study_than_it_did():
    found = borrowed(PACKAGE)
    new = {f: sorted(found[f] - TODAY.get(f, set())) for f in found if found[f] - TODAY.get(f, set())}
    gone = {f: sorted(TODAY[f] - found.get(f, set())) for f in TODAY if TODAY[f] - found.get(f, set())}
    assert not new, f"a live module imports the study: {new}. Move the shared code to the live side"
    assert not gone, f"no longer imported, take it off the list: {gone}"


def test_every_way_of_importing_is_seen(tmp_path):
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "own.py").write_text("from ..voice import export\n")
    (tmp_path / "twin" / "deep").mkdir(parents=True)
    (tmp_path / "twin" / "a.py").write_text("from ..eval.testset import FrozenTestSet\nfrom .config import x\nfrom ..privacy import names\nimport json\n")
    (tmp_path / "twin" / "b.py").write_text("def f():\n    from ..eval import testset, frozen\n    import splinter.voice.train\n")
    (tmp_path / "twin" / "deep" / "c.py").write_text("from ...eval.replay import x\nfrom splinter.eval.probes import y\n")
    (tmp_path / "top.py").write_text("from .voice.render import z\nfrom . import privacy\n")
    assert borrowed(tmp_path) == {"twin/a.py": {"eval.testset"}, "twin/b.py": {"eval.testset", "eval.frozen", "voice.train"},
                                  "twin/deep/c.py": {"eval.replay", "eval.probes"}, "top.py": {"voice.render"}}
