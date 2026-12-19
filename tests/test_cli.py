import sys
import types

import pytest

from xocall import cli

DOORS = ["genomes", "family", "pool", "report"]


def test_help_lists_four_commands(capsys):
    with pytest.raises(SystemExit) as ex:
        cli.main(["--help"])
    assert ex.value.code == 0
    out = capsys.readouterr().out
    for door in DOORS:
        assert door in out
    assert "pooled gametes" in out and "offspring of a cross" in out
    listed = [ln.split()[0] for ln in out.splitlines() if ln.strip() and ln.split()[0] in DOORS]
    assert listed == DOORS


def test_version(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert "xocall 0.2.0" in capsys.readouterr().out


def test_not_built_door_exits_clearly(monkeypatch):
    monkeypatch.setitem(sys.modules, "xocall.pool.pipeline", None)     # as if the module did not exist
    with pytest.raises(SystemExit, match="not built"):
        cli.main(["pool", "-r", "ref.fa", "-o", "out"])


def test_door_dispatch_registers_arguments(monkeypatch):
    seen = {}

    def fake_main(args):
        seen["args"] = args
        return 7

    fake = types.ModuleType("xocall.pool.pipeline")
    fake.add_arguments = lambda p: p.add_argument("--foo", required=True, help="foo")
    fake.main = fake_main
    monkeypatch.setitem(sys.modules, "xocall.pool.pipeline", fake)
    assert cli.main(["pool", "--foo", "bar", "-v"]) == 7
    assert seen["args"].foo == "bar" and seen["args"].verbose is True

    def own_verbose(p):                       # a command may define -v itself without a clash
        p.add_argument("-v", "--verbose", action="count", default=0, help="more output")
    fake.add_arguments = own_verbose
    assert cli.main(["pool", "-v", "-v"]) == 7
    assert seen["args"].verbose == 2


def test_door_bug_is_not_reported_as_not_built(monkeypatch):
    def broken(name):
        raise ModuleNotFoundError("No module named 'somedep'", name="somedep")
    monkeypatch.setattr(cli.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="somedep"):
        cli.main(["family", "-h"])


def test_no_command_prints_help(capsys):
    assert cli.main([]) == 1
    assert "genomes" in capsys.readouterr().out


BLAS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def test_blas_threads_capped_at_entry(monkeypatch):
    """--threads bounds the whole run only if the main process holds one BLAS thread: the variables are set at
    command entry, before numpy is loaded, and values the user set are kept."""
    for k in BLAS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MKL_NUM_THREADS", "3")
    monkeypatch.setitem(sys.modules, "xocall.pool.pipeline", None)
    with pytest.raises(SystemExit):
        cli.main(["pool", "-r", "ref.fa"])
    import os
    assert [os.environ.get(k) for k in BLAS] == ["1", "1", "3", "1", "1"]


def test_cli_module_loads_without_numpy():
    """Importing the command line does not load numpy, so the cap comes first."""
    import subprocess
    code = "import sys, xocall.cli; sys.exit(1 if 'numpy' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
