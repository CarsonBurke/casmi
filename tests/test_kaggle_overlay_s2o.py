"""The S2o overlay patch (`kaggle/overlay_s2o`): the frozen W1 tree's submit.py and rank.py with omni's channels
joined before stage 2. Run in a copy of the frozen tree with the patch laid over it, as the staged overlay is."""

import hashlib
import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
PATCH = ROOT / "kaggle/overlay_s2o/src"
OMNI_PACK = ROOT / "kaggle/overlay_s2o/omni_pack.py"
FROZEN = Path("/home/marvin/Documents/repositories/casmi/data/kaggle/casmi-overlay-v10-guided/src")

pytestmark = pytest.mark.skipif(not FROZEN.is_dir(), reason="the frozen W1 overlay is not staged here")

# omni's modules as the pack and the read use them: fwd-v2's config, a store, `evaluate`'s pack and score stage.
FAKES = {
    "casmi/e2s/kgroups.py": """
from pathlib import Path
FWD_V2 = Path(__file__).resolve().parents[3] / "runs/forward/v2/best.pt"
""",
    "casmi/forward/score.py": """
from types import SimpleNamespace
def load_model(path, device):
    assert path.read_bytes() == b"fwd-v2", path  # the tree's forward model, linked where omni looks
    return None, SimpleNamespace(high_res_only=True)
""",
    "casmi/spectra.py": """
import numpy as np
class SpectrumStore:
    def __init__(self, path):
        self.path = path
        self.readable = np.array([True, True, False])  # spectrum 2 is not one omni reads
""",
    "casmi/omni/evaluate.py": """
import argparse, json
from pathlib import Path
import polars as pl

def readable_spectra(store, high_res_only):
    assert high_res_only
    return store.readable

def pack(out, t, q, spectra, fwd_cfg, inputs, workers):
    # Run from the copy beside the W1 tree, as real files: its file-relative data root is the run's tree.
    here = Path(__file__)
    assert not here.is_symlink() and here.resolve().parents[3] == Path.cwd().resolve(), here
    assert not t["is_true"].any() and set(inputs) == {"table", "queries", "store"}
    out.mkdir(parents=True)
    t = t.join(q, on="qid", how="left")
    t.with_columns(ok=(pl.col("ik14") != "UNSCORED") & (pl.col("spectra").list.len() > 0)).write_parquet(out / "table.parquet")
    q.write_parquet(out / "queries.parquet")
    (out / "build.json").write_text(json.dumps({"store": str(spectra.path)}))

def score(out, ckpt, precision):
    assert ckpt.name == "ema.pt" and precision == "fp16"
    t = pl.read_parquet(out / "table.parquet")
    (out / "scores").mkdir()
    read = {"score": pl.col("ik14").str.len_chars().cast(pl.Float64), "ll": pl.lit(-1.0), "r_cell": pl.lit(0.5),
            "r_list": pl.lit(0.25), "prior": pl.lit(0.0), "spec_max": pl.lit(2.0), "spec_mean": pl.lit(1.0),
            "spec_min": pl.lit(0.0), "n_spec": pl.col("spectra").list.len().cast(pl.UInt32)}
    # as `evaluate.channels`: every channel null where the row is unscored
    t.select("qid", "ik14", **{k: pl.when("ok").then(v) for k, v in read.items()}).write_parquet(
        out / "scores/omni_channels.parquet")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    for a in ("--out", "--name", "--ckpt", "--precision"):
        ap.add_argument(a)
    a = ap.parse_args()
    assert a.stage == "score" and a.name == "omni"
    score(Path(a.out), Path(a.ckpt), a.precision)
""",
}
FWD = hashlib.sha256(b"fwd-v2").hexdigest()
ADDUCTS = "[M+H]+\n[M-H]-\n"  # the network's vocabulary, the corpus's, and the test store's


@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("overlay")
    shutil.copytree(FROZEN, root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for f in PATCH.rglob("*.py"):
        shutil.copy(f, root / "src" / f.relative_to(PATCH))
    (root / "data/models").mkdir(parents=True)
    (root / "data/models/forward.pt").write_bytes(b"fwd-v2")
    for store in ("data/corpus/spectra_store", "store"):
        (root / store).mkdir(parents=True)
        (root / store / "adducts.txt").write_text(ADDUCTS)
    (root / "other_store").mkdir()
    (root / "other_store/adducts.txt").write_text("[M+Na]+\n")
    # The release as the kernel lays it out: its files links into a read-only input dataset.
    dataset = tmp_path_factory.mktemp("input") / "omni"
    for name, source in FAKES.items():
        (dataset / "src" / name).parent.mkdir(parents=True, exist_ok=True)
        (dataset / "src" / name).write_text(textwrap.dedent(source))
    for d in ("casmi", "casmi/e2s", "casmi/forward", "casmi/omni"):
        (dataset / "src" / d / "__init__.py").write_text("")
    shutil.copy(OMNI_PACK, dataset / "src/omni_pack.py")
    torch.save({"omni": {"adducts": ADDUCTS.split()}}, dataset / "ema.pt")
    adducts = {"target": "data/corpus/spectra_store/adducts.txt", "sha256": hashlib.sha256(ADDUCTS.encode()).hexdigest()}
    (dataset / "omni.json").write_text(json.dumps({"src": "src", "ckpt": "ema.pt", "precision": "fp16", "links": {
        "runs/forward/v2/best.pt": {"target": "data/models/forward.pt", "sha256": FWD},
        "data/corpus/spectra_store/adducts.txt": adducts}}))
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
        # spectrum 2 is not readable: query 1 is read through spectrum 1 alone
        queries = pl.DataFrame({"qid": [0, 1], "spectra": [[0, 1], [1, 2]]}, schema_overrides={"qid": pl.UInt32})
        c = submit.omni_channels(Path("data/models/omni"), table, queries, Store(), 1, Path("work/omni"))
        joined = table.head(3).join(c, on=["qid", "ik14"], how="left").sort("qid", "ik14")
        print(sorted(c.columns))
        print(joined.select("ik14", "omni_total", "spec_n").rows())
        print(c.schema["qid"], c.schema["spec_n"])
    """)
    assert done.returncode == 0, done.stderr
    assert "1 of 40 rows of readable queries unscored" in done.stdout
    assert not (tree / "work/omni").exists()
    assert (tree / "runs/forward/v2/best.pt").resolve() == (tree / "data/models/forward.pt").resolve()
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


def test_a_file_omni_opens_that_is_not_the_qualified_one_fails_the_run(tree, tmp_path):
    other = tmp_path / "other"
    shutil.copytree(tree, other, symlinks=True, ignore=shutil.ignore_patterns("runs", "work"))
    (other / "data/models/forward.pt").write_bytes(b"fwd-v3")
    done = run(other, """
        import polars as pl
        from pathlib import Path
        from casmi import submit

        class Store:
            path = Path("store")

        table = pl.DataFrame({"qid": [0], "ik14": ["AB"], "smiles": ["C"]})
        submit.omni_channels(Path("data/models/omni"), table, pl.DataFrame({"qid": [0], "spectra": [[0]]}), Store(), 1,
                             Path("work/omni"))
    """)
    assert done.returncode != 0 and "not the file omni reads as runs/forward/v2/best.pt" in done.stderr


def test_a_test_store_whose_adducts_are_not_the_networks_fails_the_run(tree):
    done = run(tree, """
        import polars as pl
        from pathlib import Path
        from casmi import submit

        class Store:
            path = Path("other_store")

        table = pl.DataFrame({"qid": [0], "ik14": ["AB"], "smiles": ["C"]})
        submit.omni_channels(Path("data/models/omni"), table, pl.DataFrame({"qid": [0], "spectra": [[0]]}), Store(), 1,
                             Path("work/omni3"))
    """)
    assert done.returncode != 0 and "not the network's vocabulary" in done.stderr


def test_queries_without_a_readable_spectrum_are_null_by_design_but_bounded(tree):
    body = """
        import polars as pl
        from pathlib import Path
        from casmi import submit

        class Store:
            path = Path("store")

        n = N  # queries 1..n read only spectrum 2, which omni cannot read
        table = pl.DataFrame({"qid": list(range(20)), "ik14": [f"K{i}" for i in range(20)], "smiles": ["C"] * 20})
        queries = pl.DataFrame({"qid": list(range(20)), "spectra": [[0]] + [[2]] * n + [[1]] * (19 - n)})
        c = submit.omni_channels(Path("data/models/omni"), table, queries, Store(), 1, Path("work/omni4"))
        print(c.filter(pl.col("omni_total").is_null()).height)
    """
    done = run(tree, body.replace("N  #", "1  #"))
    assert done.returncode == 0, done.stderr
    assert "0 of 19 rows of readable queries unscored" in done.stdout and done.stdout.strip().endswith("1")
    done = run(tree, body.replace("N  #", "3  #"))
    assert done.returncode != 0 and "no spectrum omni reads" in done.stderr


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
