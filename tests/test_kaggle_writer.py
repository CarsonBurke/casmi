"""The writer kernel's seam in a frozen release (`kaggle/writer/w1.py`), with stub packages for both source trees."""

import subprocess
import sys
import textwrap
from pathlib import Path

import polars as pl
import pytest

W1 = Path(__file__).resolve().parents[1] / "kaggle/writer/w1.py"

# A frozen release: its ranking, then answers by score, then the file.
SUBMIT = """
import argparse
from pathlib import Path
import polars as pl

def top_answers(cands, score, workers):
    return cands.sort("qid", score, descending=[False, True]).group_by("qid", maintain_order=True).agg(pl.col("smiles").head(2))

def write_submission(answers, queries, sample, out):
    answers.with_columns(pl.col("smiles").list.join(";")).write_csv(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cands = pl.read_parquet(args.test / "cands.parquet")
    write_submission(top_answers(cands, "score", 1), None, None, args.out)
"""

# A writer stage that reverses the order of the rows it is given, or returns something else.
SERVE = """
import argparse, json
from pathlib import Path
import polars as pl

ap = argparse.ArgumentParser()
for name in ("ranked", "test", "run", "work", "out"):
    ap.add_argument(f"--{name}", type=Path)
ap.add_argument("--weight", type=float)
ap.add_argument("--top", type=int)
ap.add_argument("--workers", type=int)
args = ap.parse_args()
t = pl.read_parquet(args.ranked)
assert t.columns == ["qid", "ik14", "smiles", "formula", "score"]
out = t.select("qid", "ik14", score=pl.col("score").reverse().over("qid"))
out.head(MODE_ROWS(out.height)).write_parquet(args.out)
(args.work / "report.json").write_text(json.dumps({"rows": t.height, "weight": args.weight, "read_share_of_queries": READ}))
"""


@pytest.fixture
def trees(tmp_path):
    def package(root: Path, files: dict[str, str]) -> Path:
        for name, source in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(source))
        return root

    frozen = package(tmp_path / "frozen/src", {"casmi/__init__.py": "", "casmi/submit.py": SUBMIT})
    test = tmp_path / "test"
    test.mkdir()
    # Query 0: three shortlist rows (top 3) and one below; query 1: two rows.
    pl.DataFrame({"qid": [0, 0, 0, 0, 1, 1], "ik14": list("ABCDEF"), "smiles": list("abcdef"), "formula": ["X"] * 6,
                  "score": [9.0, 8.0, 7.0, -5.0, 2.0, 1.0], "other": range(6)}).write_parquet(test / "cands.parquet")

    def run(rows: str, *extra: str, read: float = 1.0) -> subprocess.CompletedProcess:
        writer = package(tmp_path / "writer/src", {"casmi/__init__.py": "", "casmi/aligned/__init__.py": "",
                                                   "casmi/aligned/serve.py": f"MODE_ROWS = {rows}\nREAD = {read}\n" + SERVE})
        return subprocess.run(
            [sys.executable, W1, "--source", writer, "--run", tmp_path / "run", "--weight", "2", "--top", "3", "--test", test,
             "--work", tmp_path / "work", *extra, "--", "--out", tmp_path / "submission.csv"],
            env={"PYTHONPATH": str(frozen)}, capture_output=True, text=True)

    return tmp_path, run


def test_the_frozen_release_answers_from_the_fused_shortlist_and_keeps_its_own(trees):
    root, run = trees
    done = run("lambda n: n", "--keep", str(root / "keep"))
    assert done.returncode == 0, done.stderr
    # The stage saw each query's top 3 and reversed them; the row below the shortlist kept its score.
    assert pl.read_csv(root / "submission.csv").rows() == [(0, "c;b"), (1, "f;e")]
    assert pl.read_csv(root / "keep/plain.csv").rows() == [(0, "a;b"), (1, "e;f")]
    assert pl.read_parquet(root / "keep/ranked.parquet")["ik14"].to_list() == list("ABCEF")
    assert (root / "keep/fused.parquet").is_file() and (root / "keep/report.json").is_file()


def test_without_keep_only_the_submission_is_written(trees):
    root, run = trees
    assert run("lambda n: n").returncode == 0
    assert pl.read_csv(root / "submission.csv").rows() == [(0, "c;b"), (1, "f;e")]
    assert not (root / "keep").exists()


def test_a_stage_that_returns_other_rows_fails_the_run(trees):
    root, run = trees
    done = run("lambda n: n - 1")
    assert done.returncode != 0 and "did not return the shortlist" in done.stderr
    assert not (root / "submission.csv").exists()


def test_a_failed_stage_fails_the_run(trees):
    root, run = trees
    done = run("lambda n: 1 / 0")
    assert done.returncode != 0 and not (root / "submission.csv").exists()


def test_a_stage_that_read_few_queries_fails_the_run(trees):
    root, run = trees
    done = run("lambda n: n", read=0.4)
    assert done.returncode != 0 and "would be the frozen release's" in done.stderr
    assert not (root / "submission.csv").exists()
