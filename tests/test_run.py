import os
import sys
from pathlib import Path

import pytest

from xocall import run as run_module
from xocall.run import Run


def test_checkpoint_invalidated_by_input_change(tmp_path):
    inp = tmp_path / "in.txt"
    inp.write_text("A" * 3000)
    run = Run(str(tmp_path / "out"), "genomes", verbose=False)
    assert run.stage("align", [str(inp)], {"k": 1}) is False
    run.done("align")
    assert os.path.exists(os.path.join(run.work, "align.done"))
    assert run.stage("align", [str(inp)], {"k": 1}) is True
    assert run.stage("align", [str(inp)], {"k": 2}) is False        # parameters changed
    st = os.stat(inp)
    inp.write_text("A" * 2999 + "C")                                 # same size and mtime, new content
    os.utime(inp, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert run.stage("align", [str(inp)], {"k": 1}) is False
    run.done("align")
    assert run.stage("align", [str(inp)], {"k": 1}) is True
    log = Path(run.outdir, "xocall.log").read_text()
    assert "reusing" in log and "align" in log


def test_checkpoint_key_independent_of_param_order(tmp_path):
    inp = tmp_path / "in.txt"
    inp.write_text("x")
    run = Run(str(tmp_path / "out"), "family", verbose=False)
    run.stage("s", [str(inp)], {"a": 1, "b": [1, 2]})
    run.done("s")
    assert run.stage("s", [str(inp)], {"b": [1, 2], "a": 1}) is True


def test_done_without_stage_fails(tmp_path):
    run = Run(str(tmp_path / "out"), "pool", verbose=False)
    with pytest.raises(ValueError):
        run.done("never_staged")


def test_sh_failure_shows_stderr(tmp_path):
    run = Run(str(tmp_path / "out"), "genomes", verbose=False)
    code = "import sys; sys.stderr.write('first line\\nthe real reason\\n'); sys.exit(3)"
    with pytest.raises(SystemExit) as ex:
        run.sh([sys.executable, "-c", code])
    assert "the real reason" in str(ex.value) and "3" in str(ex.value)


def test_sh_stdout_to_file(tmp_path):
    run = Run(str(tmp_path / "out"), "genomes", verbose=False)
    out = os.path.join(run.work, "hello.txt")
    run.sh([sys.executable, "-c", "print('hello')"], stdout=out)
    assert Path(out).read_text() == "hello\n"
    with pytest.raises(SystemExit):
        run.sh([sys.executable, "-c", "print('partial'); raise SystemExit(1)"], stdout=out + ".2")
    assert not os.path.exists(out + ".2")                       # no half-written output left behind


def test_path_with_spaces(tmp_path):
    d = tmp_path / "my data dir"
    d.mkdir()
    inp = d / "input file.txt"
    inp.write_text("abc")
    run = Run(str(d / "out dir"), "genomes", verbose=False)
    out = os.path.join(run.work, "copy of input.txt")
    assert run.stage("copy", [str(inp)], {}) is False
    run.sh([sys.executable, "-c", "import sys; print(open(sys.argv[1]).read(), end='')", str(inp)], stdout=out)
    run.done("copy")
    assert Path(out).read_text() == "abc"
    assert run.stage("copy", [str(inp)], {}) is True


def test_tool_version(tmp_path):
    run = Run(str(tmp_path / "out"), "genomes", verbose=False)
    assert run.tool_version("samtools").startswith("samtools 1.")
    assert run.tools["samtools"].startswith("samtools 1.")


def test_tool_version_cannot_hang(tmp_path, monkeypatch):
    run = Run(str(tmp_path / "out"), "genomes", verbose=False)
    reader = tmp_path / "reader"
    reader.write_text("#!/bin/sh\nread x\necho reader 1.0\n")       # waits for input before answering
    sleeper = tmp_path / "sleeper"
    sleeper.write_text("#!/bin/sh\nexec sleep 20\n")
    for p in (reader, sleeper):
        p.chmod(0o755)
    assert run.tool_version(str(reader)) == "reader 1.0"
    monkeypatch.setattr(run_module, "_VERSION_WAIT", 1)
    assert run.tool_version(str(sleeper)) == "unknown"


def test_missing_tool_fails(tmp_path):
    run = Run(str(tmp_path / "out"), "genomes", verbose=False)
    with pytest.raises(SystemExit, match="no_such_tool_xyz"):
        run.sh(["no_such_tool_xyz", "--help"])
