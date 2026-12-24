"""`splinter.private_files`: the rules every private file follows, checked through its interface. Invented text only."""

import json
import os
import stat

import pytest

from splinter.private_files import PUBLIC_MARKER, PublicRepoError, appending, read_rows, refuse_public_repo, write_private

ODD = "one\u2028two\u2029three\u0085four\x0bfive\x0csix\x1cseven"  # every character str.splitlines() cuts at, bar \n and \r


class Bad(ValueError):
    pass


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


@pytest.fixture(autouse=True)
def loose_umask():
    old = os.umask(0o022)
    yield
    os.umask(old)


@pytest.fixture
def clone(tmp_path):
    root = tmp_path / "another-clone"
    (root / PUBLIC_MARKER).parent.mkdir(parents=True)
    (root / PUBLIC_MARKER).write_text("")
    return root


def test_a_row_reads_back_as_it_was_written_whatever_characters_it_holds(tmp_path):
    rows = [{"id": "a", "text": ODD}, {"id": "b", "text": "\r\n\n"}]
    with appending(tmp_path / "rows.jsonl") as add:
        for r in rows:
            add(r)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    write_private(tmp_path / "whole.jsonl", data)
    assert read_rows(tmp_path / "rows.jsonl", "rows", Bad) == list(enumerate(rows, start=1))
    assert read_rows(tmp_path / "whole.jsonl", "rows", Bad) == read_rows(data, "rows", Bad) == list(enumerate(rows, start=1))


def test_blank_lines_a_byte_order_mark_and_windows_line_ends_are_read(tmp_path):
    assert read_rows(b'\xef\xbb\xbf{"a": 1}\r\n\r\n{"a": 2}', "rows", Bad) == [(1, {"a": 1}), (3, {"a": 2})]
    assert read_rows(b"", "rows", Bad) == []


@pytest.mark.parametrize("data, says", [
    (b'{"a": 1}\nsecret words\n', "answers line 2: not JSON"),
    (b'{"a": 1}\n["secret"]\n', "answers line 2: not a JSON object"),
    (b"\xff\xfe secret", "answers: not UTF-8"),
])
def test_a_bad_file_raises_the_callers_error_naming_the_line_and_never_the_content(data, says):
    with pytest.raises(Bad) as e:
        read_rows(data, "answers", Bad)
    assert str(e.value) == says
    assert e.value.__context__ is None or e.value.__suppress_context__  # the decoder's error holds the text


def test_a_missing_file_raises_the_callers_error(tmp_path):
    with pytest.raises(Bad, match=r"^answers: cannot be read \(FileNotFoundError\)$"):
        read_rows(tmp_path / "none.jsonl", "answers", Bad)


@pytest.mark.skipif(os.name != "posix", reason="Windows files have no mode")
def test_every_way_of_writing_gives_the_owner_alone_access(tmp_path):
    write_private(tmp_path / "new" / "a", b"x")
    write_private(tmp_path / "b", b"x", replace=True)
    for name in ("c", "d"):
        (tmp_path / name).write_text("")  # left behind readable by everyone
        assert mode(tmp_path / name) == 0o644
    write_private(tmp_path / "c", b"x", replace=True)
    with appending(tmp_path / "d") as add:
        add({"a": 1})
    assert [mode(tmp_path / p) for p in ("new/a", "b", "c", "d")] == [0o600] * 4


def test_a_new_file_never_overwrites(tmp_path):
    write_private(tmp_path / "a", b"first")
    with pytest.raises(FileExistsError):
        write_private(tmp_path / "a", b"second")
    assert (tmp_path / "a").read_bytes() == b"first"


def test_replacing_swaps_the_whole_file_and_a_failure_leaves_the_old_one(tmp_path, monkeypatch):
    path = tmp_path / "a"
    write_private(path, b"first")
    write_private(path, b"second", replace=True)
    assert path.read_bytes() == b"second"

    def broken(fd):
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", broken)
    with pytest.raises(OSError, match="disk full"):
        write_private(path, b"third", replace=True)
    assert path.read_bytes() == b"second" and [p.name for p in tmp_path.iterdir()] == ["a"]


def test_appending_adds_to_the_rows_already_there_and_each_row_is_on_disk_at_once(tmp_path):
    path = tmp_path / "rows.jsonl"
    with appending(path) as add:
        add({"b": 1, "a": 2})
        assert path.read_bytes() == b'{"a": 2, "b": 1}\n'
    with pytest.raises(RuntimeError), appending(path) as add:
        add({"n": 2})
        raise RuntimeError("stopped")
    assert [r for _, r in read_rows(path, "rows", Bad)] == [{"a": 2, "b": 1}, {"n": 2}]


def test_nothing_is_written_inside_a_checkout_of_the_public_repo(clone):
    out = clone / "data" / "rows.jsonl"
    with pytest.raises(PublicRepoError):
        write_private(out, b"x")
    with pytest.raises(PublicRepoError):
        write_private(out, b"x", replace=True)
    with pytest.raises(PublicRepoError), appending(out):
        pass
    assert not (clone / "data").exists()


def test_the_marker_file_exists_so_this_checkout_is_recognised():
    from pathlib import Path

    import splinter

    root = Path(splinter.__file__).resolve().parents[3]
    assert (root / PUBLIC_MARKER).is_file()
    with pytest.raises(PublicRepoError):
        refuse_public_repo(root / "core")


def test_files_are_written_where_python_has_no_fchmod(tmp_path, monkeypatch):
    """Python 3.12 on Windows: an unguarded call was an AttributeError on the first private file of a laptop run."""
    monkeypatch.delattr(os, "fchmod", raising=False)
    write_private(tmp_path / "a", b"x\n")
    with appending(tmp_path / "b") as add:
        add({"n": 1})
    assert (tmp_path / "a").read_bytes() == b"x\n" and (tmp_path / "b").read_bytes() == b'{"n": 1}\n'
