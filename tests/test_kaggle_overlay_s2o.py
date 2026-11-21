"""The S2o overlay patch (`kaggle/overlay_s2o`): the frozen W1 tree's submit.py and rank.py with omni's channels
joined before stage 2. Run in a copy of the frozen tree with the patch laid over it, as the staged overlay is."""

import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
PATCH = ROOT / "kaggle/overlay_s2o/src"
FROZEN = Path("/home/marvin/Documents/repositories/casmi/data/kaggle/casmi-overlay-v10-guided/src")

pytestmark = pytest.mark.skipif(not FROZEN.is_dir(), reason="the frozen W1 overlay is not staged here")

FAKE_SERVE = '''
import argparse
from pathlib import Path

import polars as pl

# Run from the copy beside the W1 tree, as real files: its file-relative data root is the run's tree.
here = Path(__file__)
assert not here.is_symlink() and here.resolve().parents[3] == Path.cwd().resolve(), here
ap = argparse.ArgumentParser()
for a in ("--table", "--queries", "--spectra", "--ckpt", "--work", "--out", "--workers"):
    ap.add_argument(a)
a = ap.parse_args()
t = pl.read_parquet(a.table)
assert a.ckpt.endswith("ema.pt")
n = pl.read_parquet(a.queries).select("qid", n_spec=pl.col("spectra").list.len().cast(pl.Int32))
t.join(n, on="qid").select(
    "qid", "ik14", score=pl.col("ik14").str.len_chars().cast(pl.Float64), ll=pl.lit(-1.0), r_cell=pl.lit(0.5),
    r_list=pl.lit(0.25), spec_max=pl.lit(2.0), spec_mean=pl.lit(1.0), spec_min=pl.lit(0.0), prior=pl.lit(0.0),
    n_spec="n_spec").filter(pl.col("ik14") != "UNSCORED").write_parquet(a.out)
'''


@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("overlay")
    shutil.copytree(FROZEN, root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for f in PATCH.rglob("*.py"):
        shutil.copy(f, root / "src" / f.relative_to(PATCH))
    # The release as the kernel lays it out: its files links into a read-only input dataset.
    dataset = tmp_path_factory.mktemp("input") / "omni"
    (dataset / "src/casmi/omni").mkdir(parents=True)
    for d in ("casmi", "casmi/omni"):
        (dataset / "src" / d / "__init__.py").write_text("")
    (dataset / "src/casmi/omni/serve.py").write_text(FAKE_SERVE)
    (dataset / "ema.pt").write_bytes(b"")
    (dataset / "omni.json").write_text('{"src": "src", "ckpt": "ema.pt"}')
    release = root / "data/models/omni"
    for f in dataset.rglob("*"):
        if f.is_file():
            (release / f.relative_to(dataset)).parent.mkdir(parents=True, exist_ok=True)
            (release / f.relative_to(dataset)).symlink_to(f)
    return root


def run(tree: Path, body: str) -> subprocess.CompletedProcess:
    code = textwrap.dedent(body)
    return subprocess.run([PY, "-c", code], cwd=tree, capture_output=True, text=True,
                          env={"PYTHONPATH": str(tree / "src"), "PATH": "/usr/bin:/bin"})


def test_omni_channels_are_renamed_to_the_columns_stage_2_reads(tree):
    done = run(tree, """
        import polars as pl
        from pathlib import Path
        from casmi import submit
        from casmi.spectra import SpectrumStore

        class Store:
            path = Path("store")

        # 1 of 40 rows unscored (.025, under OMNI_MAX_UNSCORED)
        filler = [f"X{i:02d}" for i in range(37)]
        table = pl.DataFrame({"qid": [0, 0, 1, *[1] * 37], "ik14": ["AB", "UNSCORED", "ABC", *filler],
                              "smiles": ["C", "CC", "CCC", *["C"] * 37]}, schema_overrides={"qid": pl.UInt32})
        queries = pl.DataFrame({"qid": [0, 1], "spectra": [[0, 1], [2]]}, schema_overrides={"qid": pl.UInt32})
        c = submit.omni_channels(Path("data/models/omni"), table, queries, Store(), 1, Path("work/omni"))
        joined = table.head(3).join(c, on=["qid", "ik14"], how="left").sort("qid", "ik14")
        print(sorted(c.columns))
        print(joined.select("ik14", "omni_total", "spec_n").rows())
        print(c.schema["qid"], c.schema["spec_n"])
    """)
    assert done.returncode == 0, done.stderr
    assert "1 of 40 shortlist rows unscored" in done.stdout
    assert not (tree / "work/omni").exists()
    columns, rows, dtypes = done.stdout.strip().split("\n")[-3:]
    assert columns == str(sorted(["qid", "ik14", "omni_total", "omni_ll", "omni_r_cell", "omni_r_list",
                                  "omni_spec_max", "omni_spec_mean", "omni_spec_min", "spec_n"]))
    assert rows == "[('AB', 2.0, 2.0), ('UNSCORED', None, None), ('ABC', 3.0, 1.0)]"
    assert dtypes == "UInt32 Float64"


def test_omni_leaving_much_of_the_shortlist_unscored_fails_the_run(tree):
    done = run(tree, """
        import polars as pl
        from pathlib import Path
        from casmi import submit

        class Store:
            path = Path("store")

        table = pl.DataFrame({"qid": [0, 0], "ik14": ["AB", "UNSCORED"], "smiles": ["C", "CC"]})
        queries = pl.DataFrame({"qid": [0], "spectra": [[0]]})
        submit.omni_channels(Path("data/models/omni"), table, queries, Store(), 1, Path("work/omni2"))
    """)
    assert done.returncode != 0 and "unscored" in done.stderr


def test_rank_features_derive_the_omni_features_s2o_reads(tree):
    done = run(tree, """
        import polars as pl
        from casmi import rank

        cands = pl.DataFrame({"qid": [0, 0, 0], "ik14": ["A", "B", "C"], "formula": ["C2", "C2", "C3"],
                              "mono": [30.0, 30.0, 42.0], "query_mass": [30.0, 30.0, 30.0],
                              "pc_literature": [1, 2, 3], "pc_patents": [0] * 3, "pc_synonyms": [1] * 3,
                              "pc_n_cids": [1] * 3, "coconut_organisms": [0] * 3, "lotus_organisms": [0] * 3,
                              "in_pubchem": [True] * 3, "in_coconut": [False] * 3, "in_lotus": [False] * 3,
                              "in_library": [False] * 3, "omni_total": [1.0, 3.0, None], "spec_n": [2.0, 2.0, 2.0]})
        x, names = rank.features(cands)
        omni = [n for n in names if n.startswith("omni_total")]
        print(omni)
        print(x["omni_total_gap"].to_list(), x["omni_total_fgap"].to_list(), x["spec_n"].to_list())
    """)
    assert done.returncode == 0, done.stderr
    omni, values = done.stdout.strip().split("\n")
    assert omni == str(["omni_total", "omni_total_gap", "omni_total_pct", "omni_total_fgap", "omni_total_fmax_gap",
                        "omni_total_fmean"])
    assert values == "[-2.0, 0.0, None] [-2.0, 0.0, None] [2.0, 2.0, 2.0]"


def test_without_an_omni_release_stage_2_is_the_frozen_one(tree):
    done = run(tree, """
        import inspect
        from casmi import submit
        print(inspect.signature(submit.rerank).parameters["omni"].default)
    """)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "None"
    frozen = (FROZEN / "casmi/submit.py").read_text()
    assert "args.omni if args.omni.exists() else None" not in frozen
