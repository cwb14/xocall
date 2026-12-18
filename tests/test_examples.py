"""The example of docs/tutorial.md: examples/run_example.sh runs in a temporary folder and writes what the
tutorial shows; every number in the tutorial's text is the one that run gives; every command in the docs
parses."""
import ast
import json
import os
import re
import shlex
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from xocall import cli
from xocall.genomes import _constants as GK

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(REPO, "docs")
RUNS = ("lines", "f2", "pollen")
MAX_BYTES = 20_000_000


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    out = tmp_path_factory.mktemp("example") / "xocall_example"
    env = dict(os.environ, THREADS="4")
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")
    r = subprocess.run(["bash", os.path.join(REPO, "examples", "run_example.sh"), str(out)], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return out


def _table(path):
    with open(path) as fh:
        skip = 0
        while fh.readline().startswith("#"):
            skip += 1
    return pd.read_csv(path, sep="\t", skiprows=skip)


def _width(bp):
    return f"{bp:.0f} bp" if bp < 1_000 else f"{bp / 1_000:.1f} kb"


def _constant(name):
    """A constant of examples/make_example.py, read without importing it."""
    with open(os.path.join(REPO, "examples", "make_example.py")) as fh:
        tree = ast.parse(fh.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def _claims(example):
    """Phrases of the tutorial with the numbers this run gives."""
    out = {}

    pairs = _table(example / "lines" / "pairs.tsv")
    xo = _table(example / "lines" / "crossovers.tsv")
    ok = xo[xo["filter"] == "PASS"]
    out["lines pairs"] = f"{len(pairs)} pairs, of which {int(pairs['called'].sum())} could be called"
    out["lines crossovers"] = f"the {len(ok)} distinct crossovers"
    out["lines width"] = f"placed within {_width(np.median(ok['width']))}"
    with open(example / "lines" / "run.json") as fh:
        extra = json.load(fh)["extra"]
    assert extra["min_block_source"].endswith("(--features)")
    out["lines min block"] = f"gene length, {extra['min_block'] / 1_000:.1f} kb here, instead of the default " \
                             f"{GK.MIN_BLOCK_BP // 1_000} kb"

    samples = pd.read_csv(example / "f2" / "samples.tsv", sep="\t")
    n = int((samples["role"] == "offspring").sum())
    xo = _table(example / "f2" / "crossovers.tsv")
    ok = xo[xo["filter"] == "PASS"]
    gmap = _table(example / "f2" / "map.tsv")
    out["f2 plants"] = f"sequenced {n} F2 plants"
    out["f2 crossovers"] = f"{len(ok)} passed in the {n} plants, {len(ok) / (2 * n):.2f} per meiosis"
    out["f2 map"] = f"a map of {gmap.groupby('chrom')['cM'].max().sum():.0f} cM"
    out["f2 width"] = f"placed within {_width(np.median(ok['width']))}"
    out["f2 flagged"] = f"({len(xo) - len(ok)} here"

    out["pool exaggeration"] = f"makes {_constant('POOL_MORGANS'):.0f} times the crossovers"
    samples = pd.read_csv(example / "pollen" / "samples.tsv", sep="\t").set_index("role")
    pool, control = samples.loc["pool"], samples.loc["control"]
    assert control["crossover_reads"] == 0
    xo = _table(example / "pollen" / "crossovers.tsv")
    ok = xo[xo["filter"] == "PASS"]
    assert len(ok) == pool["crossover_reads"]
    out["pool reads"] = f"Of {pool['informative_reads']} informative pollen reads, {len(ok)} switch"
    out["pool all"] = f"lines up all {len(ok)} at the switch"
    out["leaf"] = f"The {control['reads']} leaf reads show no switch"
    out["pool width"] = f"placed within {_width(np.median(ok['width']))}"
    out["pool rate"] = f"{100 * pool['crossovers_per_mb']:,.0f} cM/Mb"

    cmp = pd.read_csv(example / "lines" / "xocall_compare_numbers.tsv", sep="\t").set_index("key")["value"]
    out["compare"] = f"only {int(cmp['n_windows'])} windows of {int(cmp['window']) // 1_000} kb in common"
    return out


def _prose(text):
    """The tutorial without code blocks, inline code and image lines."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " ", text)
    return re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)


NUMBER = re.compile(r"(?<![\w\-.,])\d[\d,]*(?:\.\d+)?(?![\w\-])")


def test_run_example_script(example):
    for run in RUNS:
        for f in ("crossovers.tsv", "summary.md", "xocall_report.png"):
            assert (example / run / f).is_file(), f"{run}/{f}"
    assert (example / "lines" / "xocall_compare.png").is_file()
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(example) for f in fs)
    assert size < MAX_BYTES, f"the example wrote {size:,} bytes"


def test_example_shows_the_planted_landscape(example):
    """Hot regions at the chromosome ends and a cold one in the middle, in every run; the family finds the
    hot region near the start of chr2."""
    for run in RUNS:
        hot = pd.read_csv(example / run / "hotspots.bed", sep="\t", header=None)
        cold = pd.read_csv(example / run / "coldspots.bed", sep="\t", header=None)
        assert ((hot[0] == "chr1") & (hot[1] == 0)).any(), run
        assert (cold[1] > 0).all() and len(cold) >= 2, run
    hot = pd.read_csv(example / "f2" / "hotspots.bed", sep="\t", header=None)
    assert ((hot[0] == "chr2") & (hot[1] <= 400_000) & (hot[2] >= 500_000)).any()


def test_tutorial_numbers_come_from_the_example(example):
    with open(os.path.join(DOCS, "tutorial.md")) as fh:
        text = fh.read()
    claims = _claims(example)
    missing = {k: v for k, v in claims.items() if v not in text}
    assert not missing, f"tutorial.md does not say what the example gives: {missing}"
    allowed = {m for v in claims.values() for m in NUMBER.findall(v)}
    stray = sorted(set(NUMBER.findall(_prose(text))) - allowed)
    assert not stray, f"numbers in tutorial.md that no claim checks: {stray}"


def test_tutorial_figures_exist():
    with open(os.path.join(DOCS, "tutorial.md")) as fh:
        images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", fh.read())
    assert len(images) == 4
    for img in images:
        assert os.path.isfile(os.path.join(DOCS, img)), img


@pytest.mark.parametrize("doc", ["tutorial.md", "inputs.md"])
def test_doc_commands_parse(doc):
    """Every xocall command shown in the docs is accepted by the command line (parsed, not run)."""
    with open(os.path.join(DOCS, doc)) as fh:
        text = fh.read()
    blocks = re.findall(r"```\n(.*?)```", text, flags=re.S)
    commands = [x for b in blocks for x in b.splitlines() if x.startswith("xocall ")]
    commands += re.findall(r"`(xocall \w+ [^`]*)`", text)
    assert len(commands) >= (4 if doc == "tutorial.md" else 20)
    for cmd in commands:
        argv = shlex.split(cmd)[1:]
        door = argv[0]
        parser = cli._parser(door, cli._door_module(door))
        parser.parse_args(argv)
