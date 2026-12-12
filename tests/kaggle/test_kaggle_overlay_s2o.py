"""The S2o overlay patch (`kaggle/overlay_s2o`): the frozen W1 tree's submit.py and rank.py with omni's channels
joined before stage 2. Run in a copy of the frozen tree with the patch laid over it, as the staged overlay is."""

import ast
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
PATCH = ROOT / "kaggle/overlay_s2o/src"
FROZEN = ROOT / "data/kaggle/casmi-overlay-v10-guided/src"  # a worktree links data/ to the main checkout's
if not FROZEN.is_dir() and ROOT.parent.name == ".worktrees":
    FROZEN = ROOT.parent.parent / FROZEN.relative_to(ROOT)

pytestmark = pytest.mark.skipif(not FROZEN.is_dir(), reason="the frozen W1 overlay is not staged here")

# omni's serve call as the hook runs it (`casmi.omni.serve`'s interface and refusals): spectrum 2 is not one omni
# reads, a row whose ik14 is UNSCORED has no record.
FAKES = {
    "casmi/omni/serve.py": """
import argparse, json, os
from pathlib import Path
import polars as pl
import torch

READABLE = [True, True, False]

def main():
    ap = argparse.ArgumentParser()
    for a in ("--table", "--queries", "--spectra", "--ckpt", "--work", "--out", "--precision", "--workers"):
        ap.add_argument(a, required=True)
    ap.add_argument("--counted-pack", type=Path)
    a = ap.parse_args()
    if os.environ.get("CASMI_TEST_PEER") == os.environ.get("CUDA_VISIBLE_DEVICES") and "CASMI_TEST_PEER" in os.environ:
        assert a.workers == "2"
        Path(os.environ["CASMI_TEST_STARTED"]).write_text(str(os.getpid()))
        if "CASMI_TEST_FAIL_PEER" in os.environ:
            raise RuntimeError("peer CUDA error")
    # Run from the copy beside the W1 tree, as real files: its file-relative data root is the run's tree.
    here = Path(__file__)
    assert not here.is_symlink() and here.resolve().parents[3] == Path.cwd().resolve(), here
    assert a.precision == "fp16" and Path(a.ckpt).name == "ema.pt"
    vocabulary = torch.load(a.ckpt, weights_only=False)["omni"]["adducts"]
    if (Path(a.spectra) / "adducts.txt").read_text().split() != vocabulary:
        raise ValueError(f"{a.spectra}'s adduct vocabulary is not the network's")
    t = pl.read_parquet(a.table)
    q = pl.read_parquet(a.queries)
    assert set(t["qid"]) <= set(q["qid"])
    q = q.with_columns(pl.col("spectra").list.eval(pl.element().filter(pl.element().map_elements(
        lambda s: READABLE[s], return_dtype=pl.Boolean))))
    t = t.join(q, on="qid", how="left", maintain_order="left")
    ok = (pl.col("ik14") != "UNSCORED") & (pl.col("spectra").list.len() > 0)
    read = {"score": pl.col("ik14").str.len_chars().cast(pl.Float64), "ll": pl.lit(-1.0), "r_cell": pl.lit(0.5),
            "r_list": pl.lit(0.25), "prior": pl.lit(0.0), "spec_max": pl.lit(2.0), "spec_mean": pl.lit(1.0),
            "spec_min": pl.lit(0.0), "n_spec": pl.col("spectra").list.len().cast(pl.UInt32)}
    Path(a.work).mkdir(parents=True)
    # every channel null where the row is unscored, in the table's order
    t.select("qid", "ik14", **{k: pl.when(ok).then(v) for k, v in read.items()}).write_parquet(a.out)
    if a.counted_pack:
        a.counted_pack.mkdir()
        t.with_columns(ok=ok).write_parquet(a.counted_pack / "table.parquet")
    print(json.dumps({"rows": t.height}))

if __name__ == "__main__":
    main()
""",
}
ADDUCTS = "[M+H]+\n[M-H]-\n"  # the network's vocabulary and the test store's


@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("overlay")
    shutil.copytree(FROZEN, root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for f in PATCH.rglob("*.py"):  # links (casmi/structure: this repository's modules) copied as files
        (root / "src" / f.relative_to(PATCH)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, root / "src" / f.relative_to(PATCH))
    (root / "store").mkdir()
    (root / "store/adducts.txt").write_text(ADDUCTS)
    (root / "other_store").mkdir()
    (root / "other_store/adducts.txt").write_text("[M+Na]+\n")
    # The release as the kernel lays it out: its files links into a read-only input dataset.
    dataset = tmp_path_factory.mktemp("input") / "omni"
    for name, source in FAKES.items():
        (dataset / "src" / name).parent.mkdir(parents=True, exist_ok=True)
        (dataset / "src" / name).write_text(textwrap.dedent(source))
    for d in ("casmi", "casmi/omni"):
        (dataset / "src" / d / "__init__.py").write_text("")
    torch.save({"omni": {"adducts": ADDUCTS.split()}}, dataset / "ema.pt")
    (dataset / "omni.json").write_text(json.dumps({"src": "src", "ckpt": "ema.pt", "precision": "fp16"}))
    release = root / "data/models/omni"
    for f in dataset.rglob("*"):
        if f.is_file():
            (release / f.relative_to(dataset)).parent.mkdir(parents=True, exist_ok=True)
            (release / f.relative_to(dataset)).symlink_to(f)
    return root


def run(tree: Path, body: str) -> subprocess.CompletedProcess:
    code = textwrap.dedent(body)
    return subprocess.run([PY, "-c", code], cwd=tree, capture_output=True, text=True,
                          env={"PYTHONPATH": str(tree / "src"), "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "2",
                               "CUDA_VISIBLE_DEVICES": ""})


def test_entropy_stamps_preserve_native_scores_with_and_without_rounded_losses(tree):
    done = run(tree, """
        from pathlib import Path
        import numpy as np
        from casmi.analogs import FlashEntropySearchCore, _index

        for precursor, fast in ((200.0, True), (float(2**21), False)):
            path = Path(f"index-{int(precursor)}")
            baseline = FlashEntropySearchCore()
            baseline.build_index([{"precursor_mz": precursor,
                                   "peaks": np.array([[100, 0.4], [100.05, 0.6]], np.float32)}])
            baseline.write(path)
            np.save(path / "mols.npy", np.array([7], np.int64))
            candidate, _ = _index(path)
            assert candidate._stamp_safe is fast
            if not fast:
                losses = candidate.index[candidate.index_names.index("all_nl_mass")]
                assert losses[0] == losses[1]
            query = {"precursor_mz": precursor + 50,
                     "peaks": np.array([[100, 0.4], [150, 0.6]], np.float32)}
            expected = baseline.search_hybrid(**query).view(np.uint32)
            np.testing.assert_array_equal(expected, candidate.search_hybrid(**query).view(np.uint32))
            candidate._thread.epoch = 0xFFFFFFFF
            np.testing.assert_array_equal(expected, candidate.search_hybrid(**query).view(np.uint32))
    """)
    assert done.returncode == 0, done.stderr


def test_live_entropy_search_preserves_the_incumbents_per_scan_cut_at_ties(tree):
    program = """
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from types import SimpleNamespace

        import numpy as np
        import polars as pl
        from casmi import analogs, spectral_tail

        index = Path('multi-depth-index')
        mode = index / 'positive'
        mode.mkdir(parents=True)
        np.save(mode / 'mols.npy', [40, 10, 1, 20, 30, 2])
        np.save(mode / 'rows.npy', np.arange(6))
        spectrum = SimpleNamespace(meta=pl.DataFrame({'mode': ['positive', 'positive']}),
                                   precursor_mz=np.array([200, 210]),
                                   peaks=lambda _: (np.array([100.]), np.array([1.])))
        queries = pl.DataFrame({'qid': [11], 'spectra': [[0, 1]]})
        depths = []

        def search(index, prec, peaks, exclude, k_spectra, width):
            depths.append(width)
            mol = np.array([[40, 10, 1], [20, 30, 2]])
            sim = np.full(mol.shape, .5, dtype=np.float32)
            return mol[:, :width], sim[:, :width], np.arange(6).reshape(mol.shape)[:, :width]

        analogs._pool = ThreadPoolExecutor
        analogs._search_chunk = search
        spectral_tail._pool = ThreadPoolExecutor
        spectral_tail._search_chunk = search
        short, wide = spectral_tail.search_analog_depths(queries, spectrum, index, (2, 3), 1, rows=True)
        assert depths == [3]
        assert short['mol_id'].to_list() == [10, 20]
        assert wide['mol_id'].to_list() == [1, 2, 10]
        assert short.equals(analogs.search_analogs(queries, spectrum, index, 1, k_analogs=2, rows=True))
    """
    done = run(tree, program)
    assert done.returncode == 0, done.stderr


@pytest.mark.slow(reason="runs frozen Stage 2 and the optional scorer in separate processes")
@pytest.mark.parametrize("mode", [
    "shadow", "shadow-bad-roster", "rerank", "live-rerank", "wide-live-rerank",
    "bad-roster", "ambiguous", "tie", "foreign-draw", "beam-live-shadow", "beam-fail-live-shadow",
])
def test_isoformer_uses_counted_pack_and_preserves_the_incumbent_on_failure(tree, mode):
    release = tree / "data/models/omni"
    header = release / "omni.json"
    original = header.read_text()
    metadata = json.loads(original)
    source = release / metadata["src"] / "casmi/isoformer/kaggle_serve.py"
    source.parent.mkdir(exist_ok=True)
    source.write_text(textwrap.dedent("""
        import argparse, json, os
        from pathlib import Path

        import polars as pl

        p = argparse.ArgumentParser()
        for name in ('release', 'pack', 'proposals', 'output', 'workers', 'query-store', 'counted-query-store',
                     'reference-root', 'hybrid-hits', 'hybrid-queries', 'hybrid-manifest',
                     'beam-incumbent', 'beam-inputs'):
            p.add_argument('--' + name)
        a = p.parse_args()
        if os.environ['TEST_MODE'].endswith(('live-rerank', 'live-shadow')):
            assert Path(a.query_store) == Path(a.counted_query_store) == Path('store')
            assert Path(a.reference_root).name == 'corpus'
            wanted = 'iso-analogs.parquet' if os.environ['TEST_MODE'] == 'wide-live-rerank' else 'analogs.parquet'
            assert Path(a.hybrid_hits).name == wanted
            assert Path(a.hybrid_queries).name == 'analog-queries.parquet'
            assert Path(a.hybrid_manifest).name == 'analog-input.json'
        else:
            assert a.hybrid_manifest is None
        pack = pl.read_parquet(Path(a.pack) / 'table.parquet')
        proposals = pl.read_parquet(a.proposals)
        assert proposals.select('qid', 'ik14').equals(pack.select('qid', 'ik14'))
        assert proposals['omni_total'].to_list() == [1., 2., 3.]
        slate = proposals.filter(pl.col('ik14') != 'BB').select('qid', 'ik14')
        out = Path(a.output)
        mode = os.environ['TEST_MODE']
        group = ['A', 'BB'] if mode == 'ambiguous' else ['A', 'unknown'] if mode == 'foreign-draw' else ['A']
        slate.with_columns(draws=pl.Series([group, ['CCC']])).write_parquet(out.with_name('iso-slate.parquet'))
        scores = slate.with_columns(score=pl.Series([1.0, 9.0]))
        if os.environ['TEST_MODE'].endswith('bad-roster'):
            scores = scores.reverse()
        scores.write_parquet(out)
        if a.beam_inputs is not None:
            ranking = pl.read_parquet(a.beam_incumbent)
            expected = json.loads(Path('iso-baseline/beam-rank.json').read_text())
            assert ranking['ik14'].to_list() == ['A', 'BB', 'CCC'] and ranking['score'].to_list() == expected
            assert ranking['db_eligible'].to_list() == [False, True, True]
            target = Path(a.beam_inputs)
            target.mkdir()
            (target / 'input.json').write_text('{}')
    """))
    beam = source.parents[1] / "absent/kaggle_beam.py"
    if mode.startswith("beam-"):
        beam.parent.mkdir(exist_ok=True)
        beam.write_text(textwrap.dedent("""
            import os, sys
            from pathlib import Path

            assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and '--served-only' in sys.argv
            assert Path(sys.argv[sys.argv.index('--scores') + 1]).is_file()
            if os.environ['TEST_MODE'].startswith('beam-fail'):
                raise ValueError('simulated beam failure')
            Path(sys.argv[sys.argv.index('--out') + 1]).mkdir()
        """))
    metadata["isoformer"] = {"mode": "shadow" if mode.startswith(("shadow", "beam-")) else "rerank",
                            "requires_library": mode.endswith(("live-rerank", "live-shadow"))}
    if mode == "wide-live-rerank":
        metadata["isoformer"]["live_donor_width"] = 25
    if mode.startswith("beam-"):
        metadata["isoformer"]["beam_shadow"] = "casmi.c3.served-only-shadow.v1"
    header.write_text(json.dumps(metadata))
    program = f"""
        import os
        from pathlib import Path
        from types import SimpleNamespace

        import numpy as np
        import polars as pl
        from casmi import submit
        from casmi.forward import score

        os.environ['TEST_MODE'] = {mode!r}
        pool = pl.DataFrame({{'qid': [0, 0, 0], 'ik14': ['A', 'BB', 'CCC'], 'smiles': ['C', 'CC', 'CCC'],
                             'formula': ['CH4', 'C2H6', 'C3H8'], 'score': [3., 2., 1.], 'in_pubchem': [False, True, False],
                             'in_lotus': [False, False, True], 'in_coconut': [None, False, False]}})
        queries = pl.DataFrame({{'qid': [0], 'spectra': [[0]]}})
        score.forward_scores = lambda _, table, *a, **k: table.select('qid', 'ik14').with_columns(fwd_ll=pl.lit(0.))
        submit.visible_gpus = lambda: ['0']
        alias_score = -4. if {mode!r} == 'ambiguous' else 1. if {mode!r} == 'tie' else 2.
        submit.predict = lambda *a: np.array([3., alias_score, 1.])
        arguments = (pool, queries, SimpleNamespace(path=Path('store')), Path('forward'), Path('ranker'), 3, 1)
        release = Path('data/models/omni')
        header = release / 'omni.json'
        import json
        staged = header.read_text()
        baseline_metadata = json.loads(staged)
        del baseline_metadata['isoformer']
        header.write_text(json.dumps(baseline_metadata))
        try:
            baseline = submit.rerank(*arguments, Path('iso-baseline'), omni=release)['score'].to_list()
        finally:
            header.write_text(staged)
        (Path('iso-baseline') / 'beam-rank.json').write_text(json.dumps(baseline))
        stale = Path('iso-test/iso-counted')
        stale.mkdir(parents=True)
        (stale / 'table.parquet').write_text('left by an interrupted attempt')
        previous = set(Path('iso-test').glob('iso-beam-shadow-*'))
        result = submit.rerank(*arguments, Path('iso-test'), omni=Path('data/models/omni'))['score'].to_list()
        assert Path('iso-test/iso-scores.parquet').is_file()
        assert not Path('iso-test/iso-counted').exists()
        if {mode!r} == 'ambiguous':
            assert result[2] == baseline[0] and result[0] == baseline[2] and result[1] < result[0]
        else:
            assert result == (baseline[::-1] if {mode!r}.endswith('rerank') else baseline)
        created = set(Path('iso-test').glob('iso-beam-shadow-*')) - previous
        assert len(created) == int({mode!r} == 'beam-live-shadow')
    """
    try:
        done = run(tree, program)
    finally:
        header.write_text(original)
        source.unlink()
        beam.unlink(missing_ok=True)
    assert done.returncode == 0, done.stderr
    assert ("FALLBACK: isoformer" in done.stdout) == (mode in {"bad-roster", "foreign-draw"})
    assert ("IsoFormer shadow failed" in done.stdout) == (mode == "shadow-bad-roster")
    assert ("C3 beam shadow failed" in done.stdout) == (mode == "beam-fail-live-shadow")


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
    assert "1 of 40 rows of read queries unscored" in done.stdout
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


def test_omni_refusing_the_test_store_fails_the_run(tree):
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
    assert done.returncode != 0 and "not the network's" in done.stderr


@pytest.mark.slow(reason="imports the frozen tree and runs up to three separate Omni scorers")
@pytest.mark.parametrize("failure", [None, "child", "launch"])
def test_stage_two_on_two_devices_preserves_stage_two_evidence_and_rank(tree, tmp_path, failure):
    done = run(tree, f"""
        import os
        import time
        from pathlib import Path
        from types import SimpleNamespace

        import numpy as np
        import polars as pl
        import torch

        from casmi import submit
        from casmi.forward import score

        root = Path({str(tmp_path)!r})
        failure = {failure!r}
        started = root / "started"
        qstore = SimpleNamespace(path=Path("store"))
        queries = pl.DataFrame({{"qid": [0, 1], "spectra": [[0], [1]]}})
        pool = pl.DataFrame({{"qid": [0, 0, 0, 1, 1, 1], "ik14": ["A", "BB", "CCC", "DD", "E", "FFF"],
                             "smiles": ["C", "CC", "CCC", "C", "CC", "CCCC"], "score": [5., 3., 1., 4., 2., 1.]}})
        outputs = []

        def candidate_store(smiles, workers):
            assert workers == 4
            assert not started.exists(), "Omni started before the forward cache was read"
            rows = np.arange(len(smiles))
            return SimpleNamespace(status=np.zeros(len(rows))), rows

        def score_items(model, store, spectra, items, *args, workers, **kw):
            assert workers == 4
            if "CASMI_TEST_PEER" in os.environ and failure != "launch":
                deadline = time.monotonic() + 20
                while not started.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert started.exists(), "Omni did not overlap the forward scoring call"
            return np.arange(len(items)) * -1.25, np.arange(len(items)) * 0.125

        score.candidate_store = candidate_store
        score.load_model = lambda *a: (SimpleNamespace(cfg=SimpleNamespace(disc=False)), object())
        score.score_items = score_items
        score.reads_fingerprints = lambda model: False
        torch.cuda.current_device = lambda: 0
        torch.cuda.is_initialized = lambda: False

        def predict(ranker, table):
            outputs.append(table)
            return (table["fwd_ll"] + 2 * table["omni_total"]).to_numpy()

        submit.predict = predict
        submit.visible_gpus = lambda: ["4"]
        args = pool, queries, qstore, Path("forward.pt"), Path("ranker"), 2, 4
        omni = Path("data/models/omni")
        serial = submit.rerank(*args, root / "serial", omni=omni)

        submit.visible_gpus = lambda: ["4", "7"]
        os.environ.update(CASMI_TEST_PEER="7", CASMI_TEST_STARTED=str(started))
        if failure == "child":
            os.environ["CASMI_TEST_FAIL_PEER"] = "1"
        if failure == "launch":
            popen = submit.subprocess.Popen

            def launch(args, **kwargs):
                if args[1:3] == ["-c", submit.OMNI_PART]:
                    raise OSError("cannot start peer")
                return popen(args, **kwargs)

            submit.subprocess.Popen = launch
        parallel = submit.rerank(*args, root / "parallel", omni=omni)
        assert outputs[0].equals(outputs[1])
        assert serial.equals(parallel)
        assert serial["score"].to_numpy().tobytes() == parallel["score"].to_numpy().tobytes()
        assert not (root / "parallel/omni").exists()
        print("exact")
    """)
    assert done.returncode == 0, done.stderr
    assert "overlapping forward on GPU 7" in done.stdout
    assert ("retrying serially" in done.stdout) == bool(failure)
    assert done.stdout.splitlines()[-1] == "exact"


def test_omni_guard_stops_scorer_and_worker_if_submit_is_killed(tmp_path):
    submit = ast.parse((PATCH / "casmi/submit.py").read_text())
    guard, = [ast.literal_eval(n.value) for n in submit.body if isinstance(n, ast.Assign)
              and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "OMNI_PART"]
    package = tmp_path / "casmi/omni"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").touch()
    (package / "__init__.py").touch()
    (package / "serve.py").write_text(textwrap.dedent("""\
        import os, subprocess, sys, time
        from pathlib import Path

        worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        out = Path(sys.argv[1])
        tmp = out.with_suffix(".tmp")
        tmp.write_text(f"{os.getpid()} {worker.pid}")
        tmp.replace(out)
        worker.wait()
        """))
    pids = tmp_path / "pids"
    launch = textwrap.dedent("""\
        import os, subprocess, sys
        subprocess.Popen([sys.executable, "-c", sys.argv[1], str(os.getpid()), sys.argv[2]],
                         start_new_session=True).wait()
        """)

    def stopped(pid):
        path = Path(f"/proc/{pid}/stat")
        try:
            return path.read_text().rpartition(") ")[2].startswith("Z ")
        except FileNotFoundError:
            return True

    process = subprocess.Popen([PY, "-c", launch, guard, str(pids)], cwd=tmp_path,
                               env={**os.environ, "PYTHONPATH": str(tmp_path)})
    try:
        deadline = time.monotonic() + 5
        while not pids.is_file() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        scorer, worker = map(int, pids.read_text().split())
        assert not stopped(scorer) and not stopped(worker)
    finally:
        process.kill()
        process.wait(timeout=5)
    deadline = time.monotonic() + 5
    while (not stopped(scorer) or not stopped(worker)) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert stopped(scorer) and stopped(worker)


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
    assert "0 of 19 rows of read queries unscored" in done.stdout and done.stdout.strip().endswith("1")
    done = run(tree, body.replace("N  #", "3  #"))
    assert done.returncode != 0 and "read nothing of" in done.stderr


def test_withheld_analog_features_leave_out_only_the_candidates_own_structure(tree):
    done = run(tree, """
        import numpy as np
        from casmi.analogs import FEATURES, _feature_chunk
        from casmi.chem import pack_morgan

        # Fingerprints as CSR rows of on-bit indices; rows 0-3 are candidates A-D, rows 4-6 the analogs' structures.
        bits = [[1, 2, 3], [1, 2, 9], [5, 6], [7], [1, 2, 3], [1, 2, 9, 10], [5, 6, 11]]
        off = np.cumsum([0, *map(len, bits)])
        idx = np.concatenate(bits).astype(np.uint16)

        class Fps:
            def arrays(self):
                return idx, None, off

        # query 0: analogs A (sim .9), B' (.6) and C' (.5): candidate A is the top analog, B and C are not analogs;
        # query 1: one analog, D itself, so D withheld has none.
        qid = np.array([0, 0, 0, 1])
        keys = np.array(["A", "B", "C", "D"])
        a_qid, a_key, a_sim = np.array([0, 0, 0, 1]), np.array(["A", "Bx", "Cx", "D"]), np.array([.9, .6, .5, .7])
        a_fp = pack_morgan(idx, off, np.array([4, 5, 6, 3]))
        rows = np.arange(4)
        plain = _feature_chunk(qid, Fps(), rows, a_qid, a_fp, a_sim)
        both = _feature_chunk(qid, Fps(), rows, a_qid, a_fp, a_sim, keys=keys, a_key=a_key)
        n = len(FEATURES)
        assert np.array_equal(both[:, :n], plain, equal_nan=True)  # ana_* are the frozen ones
        assert np.array_equal(both[1:3, n:], plain[1:3], equal_nan=True)  # not an analog: nothing withheld
        # A against B' and C' alone: Tanimoto .4 (2 bits of 5) and 0, sims .6 and .5
        w = np.array([.6, .5]) ** 4 / (np.array([.6, .5]) ** 4).sum()
        np.testing.assert_allclose(both[0, n:], [.4 * .6, .4 * w[0], .4, .4, .9], rtol=1e-6)
        assert np.isnan(both[3, n:n + 4]).all() and both[3, n + 4] == np.float32(.7)
        assert plain[0, 0] == np.float32(.9) and plain[3, 0] == np.float32(.7)  # each its own top analog, unwithheld
        print("ok")
    """)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_own_keys_key_exactly_the_rows_that_share_a_key_with_an_analog(tree):
    """The text gate is main's (`casmi.structure.composition`): a ring closure across a dot is a bond (`C1.C1` is
    ethane, the old tokenizer's miss), an unknown composition or ring count matches any, a salt meets its
    metal-bonded drawing, and the result is keying every row then keeping those an analog of the query shares."""
    done = run(tree, """
        import polars as pl
        from casmi.analogs import own_keys
        from casmi.chem import own_key

        rows = pl.DataFrame({"qid": [0, 0, 0, 0, 1, 1, 1], "smiles": [
            "C1.C1", "CCO", "OC(=O)C", "[Na+].[O-]C(=O)C", "CC(=O)O[Na]", "c1ccccc1", "C[C@H](N)C(=O)O"]})
        analogs = pl.DataFrame({"qid": [0, 0, 1, 1], "smiles": ["CC", "CC(=O)O", "CC(=O)[O-].[Na+]", "CC(N)C(=O)O"]})
        got = own_keys(rows["qid"], rows["smiles"], analogs["qid"], analogs["smiles"], 1)
        theirs = {(q, own_key(s)) for q, s in analogs.iter_rows()}
        want = [own_key(s) if (q, own_key(s)) in theirs else None for q, s in rows.iter_rows()]
        assert want[0] == own_key("CC") and want[1] is None and want[5] is None and want[6] is not None, want
        assert list(got) == want, (list(got), want)
        print("ok")
    """)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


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


def test_predict_by_query_blocks_is_the_whole_tables_score_bit_for_bit(tree, tmp_path):
    done = run(tree, f"""
        import lightgbm as lgb
        import numpy as np
        import polars as pl
        from casmi import rank

        rng = np.random.default_rng(0)
        sizes = rng.integers(1, 40, 60)
        qid = np.repeat(np.arange(60), sizes)
        n = len(qid)
        cands = pl.DataFrame({{"qid": qid, "ik14": [f"K{{i}}" for i in range(n)],
                              "formula": rng.choice(["C2", "C3", "C4"], n), "mono": 30 + rng.random(n),
                              "query_mass": np.full(n, 30.0), "pc_literature": rng.integers(0, 9, n),
                              "pc_patents": rng.integers(0, 9, n), "pc_synonyms": rng.integers(0, 9, n),
                              "in_pubchem": rng.random(n) < .5, "in_coconut": rng.random(n) < .5,
                              "in_lotus": rng.random(n) < .5, "in_library": rng.random(n) < .1,
                              "inv_mean": rng.normal(size=n), "omni_total": rng.normal(size=n)}})
        x, names = rank.features(cands)
        label = (rng.random(n) < .1).astype(int)
        booster = lgb.train({{"objective": "lambdarank", "verbose": -1, "min_data_in_leaf": 2}},
                            lgb.Dataset(x.select(names).to_numpy(), label, group=sizes, feature_name=names), 20)
        models = __import__("pathlib").Path("{tmp_path}")
        booster.save_model(models / "fold0.txt")
        booster.save_model(models / "fold1.txt")
        whole = rank.predict(models, cands, block_rows=n)
        assert np.unique(whole).size > 50  # the features (query-relative ones included) move the score
        for rows in (1, 7, 40, 100, 333):
            assert np.array_equal(rank.predict(models, cands, block_rows=rows), whole), rows
        # a query whose rows are not contiguous: no blocking keeps it whole, so the table is scored as one block
        shuffled = pl.concat([cands, cands.head(1)])
        assert np.array_equal(rank.predict(models, shuffled, block_rows=7),
                              rank.predict(models, shuffled, block_rows=shuffled.height))
        print("ok")
    """)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_omni_reads_a_relabelled_copy_of_the_store_under_omni_domain(tree, tmp_path):
    done = run(tree, f"""
        import os
        from pathlib import Path
        import numpy as np
        import polars as pl
        from casmi import submit
        from casmi.data.domains import DOMAIN_INDEX
        from casmi.spectra import SpectrumStore

        src = Path("{tmp_path}") / "store"
        src.mkdir()
        meta = pl.DataFrame({{"spec_id": [0, 1], "domain": ["timstof", "orbitrap"],
                              "domain_id": pl.Series([DOMAIN_INDEX["timstof"], DOMAIN_INDEX["orbitrap"]], dtype=pl.Int8)}})
        meta.write_parquet(src / "meta.parquet")
        np.save(src / "mz.npy", np.arange(3.0))
        store = SpectrumStore.__new__(SpectrumStore)
        store.path = src
        work = Path("{tmp_path}") / "work"
        assert submit.omni_store(store, work) == src  # unset: omni reads the store itself
        os.environ[submit.OMNI_DOMAIN] = "qtof"
        out = submit.omni_store(store, work)
        read = pl.read_parquet(out / "meta.parquet")
        assert read["domain"].to_list() == ["qtof", "qtof"] and read.schema["domain_id"] == pl.Int8
        assert (read["domain_id"] == DOMAIN_INDEX["qtof"]).all()
        assert read.drop("domain", "domain_id").equals(meta.drop("domain", "domain_id"))
        assert (out / "mz.npy").resolve() == (src / "mz.npy").resolve()
        assert pl.read_parquet(src / "meta.parquet").equals(meta)  # the test store is untouched
        os.environ[submit.OMNI_DOMAIN] = "tof"
        try:
            submit.omni_store(store, Path("{tmp_path}") / "work2")
            raise AssertionError("an unknown domain must fail")
        except ValueError:
            pass
        print("ok")
    """)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[-1] == "ok" and "read under the qtof domain" in done.stdout


def test_the_inverse_alone_reads_a_token_probes_domain(tree):
    done = run(tree, """
        import ast, os
        import numpy as np
        from casmi import submit
        from casmi.data.domains import DOMAIN_INDEX
        from casmi.spectra import SpectrumStore

        store = SpectrumStore.__new__(SpectrumStore)
        store.domain_id = np.array([0, 1, 2, 0], np.int8)
        store.mol_id = np.arange(4)
        assert submit.inverse_store(store) is store
        os.environ[submit.INVERSE_DOMAIN] = "qtof"
        view = submit.inverse_store(store)
        assert view is not store and view.mol_id is store.mol_id
        assert view.domain_id.dtype == np.int8 and (view.domain_id == DOMAIN_INDEX["qtof"]).all()
        assert store.domain_id.tolist() == [0, 1, 2, 0]
        os.environ[submit.INVERSE_DOMAIN] = "tof"
        try:
            submit.inverse_store(store)
            raise AssertionError("an unknown domain must fail")
        except ValueError:
            pass
        # Every inverse scoring call reads the view; nothing else calls inverse_store.
        tree = ast.parse(open(submit.__file__).read())
        calls = [c for c in ast.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
        scored = [c for c in calls if c.func.id == "score_candidates"]
        # (a split's part reads the view of the store its parent names: `score_part`)
        allowed = ("inverse_store(qstore)", "inverse_store(SpectrumStore(Path(qstore)))")
        assert len(scored) == 4 and all(ast.unparse(c.args[4]) in allowed for c in scored), \
            [ast.unparse(c) for c in scored]
        assert sum(c.func.id == "inverse_store" for c in calls) == 4
        print("ok")
    """)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().endswith("ok")


SPLIT = """
    import json, os
    from pathlib import Path
    import numpy as np
    import polars as pl
    import casmi.inverse.data, casmi.inverse.score, casmi.molgraph
    from casmi import submit

    # The scoring stubbed in this process and in each part's (`submit.PART`, run with this one's environment): every
    # call to the model's loader and scorer is a line of calls.jsonl (process, its one GPU, rows, workers).
    STUBS = '''
    import json, os, time
    import polars as pl
    import casmi.inverse.score
    from casmi import submit

    def log(what, **kw):
        role = "parent" if str(os.getpid()) == os.environ["PARENT"] else "part"
        with open("calls.jsonl", "a") as f:
            f.write(json.dumps({"what": what, "role": role, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), **kw}) + chr(10))

    def load_inverse(ckpt, device, lib):
        log("load")
        return object(), {}

    def score_candidates(model, cfg, cands, queries, store, device, workers):
        assert cands["qid"].is_sorted() and str(device) == "cuda:0"
        log("score", rows=cands.height, workers=workers)
        fail = dict(e.split(":")[::-1] for e in os.environ.get("FAIL", "").split(",") if e)  # GPU: how its part fails
        if os.environ["PARENT"] != str(os.getpid()) and (how := fail.get(os.environ["CUDA_VISIBLE_DEVICES"])):
            import subprocess, sys  # a worker of the part's own, as a DataLoader's or Inductor's would be
            worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], stdin=subprocess.DEVNULL,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open("workers", "a") as f:
                f.write(f"{worker.pid}" + chr(10))
            if how == "hang":
                time.sleep(600)
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        return cands.select("qid", "ik14", inv_mean=pl.col("ik14").str.len_chars().cast(pl.Float32) + pl.col("qid"))

    casmi.inverse.score.load_inverse, casmi.inverse.score.score_candidates = load_inverse, score_candidates
    submit.inverse_store = lambda q: q
    submit.SpectrumStore = lambda path: path
    '''
    os.environ["PARENT"] = str(os.getpid())
    exec(STUBS)
    import torch  # NVML counts as many GPUs as are named visible (this host may have one)
    torch.cuda._device_count_nvml = lambda: len(os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(","))
    submit.PART = STUBS + submit.PART
    filled = []

    class Cache:
        def rows(self, smiles):
            filled.append(len(smiles))
            return np.arange(len(smiles))

    casmi.inverse.data.fp_cache = casmi.molgraph.graph_cache = Cache

    class Store:
        path = Path("store")

    def alive(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False

    def calls():
        lines = Path("calls.jsonl").read_text().splitlines() if Path("calls.jsonl").exists() else []
        Path("calls.jsonl").unlink(missing_ok=True)
        return [json.loads(line) for line in lines]

    # 40 queries, query q with 1 + q % 3 spectra and 1,000 + 97 q candidates
    queries = pl.DataFrame({"qid": range(40), "spectra": [list(range(1 + q % 3)) for q in range(40)]})
    sizes = [1000 + 97 * q for q in range(40)]
    cands = pl.DataFrame({"qid": np.repeat(np.arange(40), sizes),
                          "ik14": [f"K{i % 9973:0{1 + i % 5}d}" for i in range(sum(sizes))]})
    cands = cands.with_columns(smiles=pl.col("ik14"), formula=pl.col("ik14"))
    expect = cands.select("qid", "ik14", inv_mean=pl.col("ik14").str.len_chars().cast(pl.Float32) + pl.col("qid"))
"""


def test_query_parts_are_runs_of_whole_queries_of_about_equal_cost(tree):
    done = run(tree, SPLIT + """
    for n in (1, 2, 3, 7):
        parts = submit.query_parts(cands, queries, n)
        assert len(parts) == n and pl.concat(parts).equals(cands)
        assert all(not set(a["qid"]) & set(b["qid"]) for a, b in zip(parts, parts[1:]))
        cost = [p.join(queries, on="qid").select((1 + pl.col("spectra").list.len()).sum()).item() for p in parts]
        biggest = max(sizes[q] * (2 + q % 3) for q in range(40))  # a part is off by at most its edge query
        assert max(cost) - min(cost) <= 2 * biggest, (n, cost)
    # more parts than queries: one query each
    few = cands.filter(pl.col("qid") < 3)
    assert [p["qid"].unique().to_list() for p in submit.query_parts(few, queries, 8)] == [[0], [1], [2]]
    print("ok")
    """)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().endswith("ok")


def test_the_visible_gpus_are_those_cuda_reads_and_nvml_counts(tree):
    done = run(tree, SPLIT + """
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    assert submit.visible_gpus() == ["0", "1"]
    for count, gpus in [(0, []), (-1, ["0"])]:  # NVML counts none / cannot count
        torch.cuda._device_count_nvml = lambda: count
        assert submit.visible_gpus() == gpus, (count, submit.visible_gpus())
    for visible, count, gpus in [("1,0", 2, ["1", "0"]), (" 2, 3 ", 2, ["2", "3"]), ("0,x,1", 1, ["0"]),
                                 ("GPU-a,GPU-b", 2, ["GPU-a", "GPU-b"]), ("0,1,2", 2, ["0", "1"]),
                                 ("0,0,1", 1, ["0"]), ("1,2,1", 2, ["1", "2"]), ("0,1", -1, ["0"]),
                                 ("-1", 0, []), ("", 0, []), ("3", 0, [])]:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible
        torch.cuda._device_count_nvml = lambda: count
        assert submit.visible_gpus() == gpus, (visible, submit.visible_gpus())
    # no GPU to split over, even when two parts are asked for: scored whole here, nothing started
    os.environ["CUDA_VISIBLE_DEVICES"], os.environ["CASMI_INVERSE_DEVICES"] = "-1", "2"
    torch.cuda._device_count_nvml = lambda: 0
    assert submit.scored_on_devices(Path("ckpt"), "unknown", cands, queries, Store(), Path("work"), 4).equals(expect)
    assert [(c["what"], c["role"]) for c in calls()] == [("load", "parent"), ("score", "parent")] and not filled
    print("ok")
    """)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().endswith("ok")


@pytest.mark.slow(reason="each part is a Python process importing torch, about 10 CPU-s a case")
@pytest.mark.parametrize("fail", [None, "error:1", "hang:0", "error:1,hang:0"])
def test_inverse_scores_split_across_gpus_are_the_unsplit_ones_in_order(tree, fail):
    done = run(tree, SPLIT + f"""
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
    if {fail!r}:
        os.environ["FAIL"] = {fail!r}
        submit.PART_TIMEOUT_S = 30 if {fail!r} == "hang:0" else 600
    import time
    Path("workers").unlink(missing_ok=True)  # the tree is the module's
    start = time.monotonic()
    whole = submit.scored_on_devices(Path("ckpt"), "unknown", cands, queries, Store(), Path("work"), 4)
    assert whole.equals(expect)
    # a part that fails stops the other: its hang is cut short, not waited out to the timeout
    assert time.monotonic() - start < 120, time.monotonic() - start
    seen = calls()
    parts = [c for c in seen if c["role"] == "part"]
    # the caches filled once, here, before any part reads them; one process per GPU, each with half the workers
    assert filled == [cands.height] * 2, filled
    assert sorted(c["gpu"] for c in parts if c["what"] == "load") == ["0", "1"], parts
    scored = [c for c in parts if c["what"] == "score"]
    assert sorted(c["gpu"] for c in scored) == ["0", "1"] and all(c["workers"] == 2 for c in scored), scored
    assert sum(c["rows"] for c in scored) == cands.height
    parent = [c for c in seen if c["role"] == "parent"]
    if {fail!r}:  # a part failed or hung: every part ended first, then everything was scored here, unsplit
        assert seen[-2:] == parent == [{{"what": "load", "role": "parent", "gpu": "0,1"}},
                                      {{"what": "score", "role": "parent", "gpu": "0,1", "rows": cands.height,
                                        "workers": 4}}], seen
    else:  # this process loaded no model and touched no GPU
        assert parent == [], seen
    assert not list(Path("work").glob(".inverse-parts-*"))
    # every worker a failed part started went with its part's session
    workers = [int(w) for w in Path("workers").read_text().split()] if Path("workers").exists() else []
    assert len(workers) == len({fail!r}.split(",")) if {fail!r} else not workers, workers
    for _ in range(50):
        if not any(alive(w) for w in workers):
            break
        time.sleep(0.1)
    assert not any(alive(w) for w in workers), workers
    # a failure in this process while splitting also leaves the pool scored unsplit: no scratch directory, an
    # unreadable part count, a molecule cache that raises
    Path("file").write_text("")
    def raises(*args):
        raise RuntimeError("no")
    fills = Cache.rows
    for case in ("work", "parts", "cache"):
        work, os.environ["CASMI_INVERSE_DEVICES"] = Path("file" if case == "work" else "work"), "two" if case == "parts" else "2"
        Cache.rows = raises if case == "cache" else fills
        assert submit.scored_on_devices(Path("ckpt"), "unknown", cands, queries, Store(), work, 4).equals(expect)
        assert [(c["what"], c["role"]) for c in calls()] == [("load", "parent"), ("score", "parent")], case
    del os.environ["CASMI_INVERSE_DEVICES"]
    Cache.rows = fills
    # a pool under SPLIT_ROWS, or one GPU, is scored whole in this process
    os.environ.pop("FAIL", None)
    small = cands.head(submit.SPLIT_ROWS - 1)
    assert submit.scored_on_devices(Path("ckpt"), "unknown", small, queries, Store(), Path("work"), 4).height == small.height
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    assert submit.scored_on_devices(Path("ckpt"), "unknown", cands, queries, Store(), Path("work"), 4).equals(expect)
    assert [(c["role"], c.get("rows")) for c in calls() if c["what"] == "score"] == [
        ("parent", small.height), ("parent", cands.height)]
    print("ok")
    """)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().endswith("ok")


def test_the_inverse_only_mode_ranks_by_inv_mean_with_unscored_rows_last(tree):
    done = run(tree, """
        import numpy as np
        import polars as pl
        from casmi import submit
        from casmi.inverse import score

        cands = pl.DataFrame({"qid": [0, 0, 0, 1, 1], "ik14": ["A", "B", "C", "D", "E"],
                              "smiles": ["C", "CC", "CCC", "CO", "CCO"], "formula": ["x"] * 5})
        seen = {}
        score.load_inverse = lambda ckpt, device, lib: (seen.setdefault("lib", lib), {})
        def scored(model, cfg, c, queries, spectra, device, workers):
            seen["store"] = spectra
            return c.select("qid", "ik14").with_columns(inv_mean=pl.Series([1.0, 3.0, np.nan, 2.0, 5.0], dtype=pl.Float32),
                                                        inv_max=pl.lit(0.0))
        score.score_candidates = scored
        store = object()
        out = submit.inverse_only(cands, None, store, "inverse.pt", "unknown", 2)
        assert seen == {"lib": "unknown", "store": store} and out.columns == [*cands.columns, "score"]
        top = submit.top_answers(out, "score", 1)
        assert top.sort("qid")["smiles"].to_list() == [["CC", "C", "CCC"], ["CCO", "CO"]], top
        score.score_candidates = lambda model, cfg, c, *a, **k: scored(model, cfg, c.reverse(), *a, **k)
        try:
            submit.inverse_only(cands, None, store, "inverse.pt", "unknown", 2)
            raise AssertionError("rows out of order must fail")
        except ValueError:
            pass
        print("ok")
    """)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().endswith("ok")


# The release's ranking levels with every stage's work stubbed: two queries, three candidates each, each level
# preferring another candidate (prior: "a"/"d", stage 1: "b"/"e", guided: "c"/"f", stage 2: back to "a"/"d").
LEVELS = """
import json, os, sys
from pathlib import Path
import numpy as np
import polars as pl
from casmi import submit

work = Path(sys.argv[1])
cands = pl.DataFrame({"qid": [0, 0, 0, 1, 1, 1], "ik14": list("ABCDEF"), "smiles": list("abcdef"),
                      "prior": [3.0, 2, 1, 3, 2, 1], "s1": [1.0, 3, 2, 1, 3, 2], "g": [1.0, 2, 3, 1, 2, 3],
                      "s2": [3.0, 1, 2, 3, 1, 2], "query_mass": [1.0] * 3 + [2.0] * 3})
submit.read_queries = lambda path: pl.DataFrame({"qid": [0, 1], "molecule_id": ["m0", "m1"], "spectra": [[0], [1]]})
submit.SpectrumStore = lambda *a: type("Store", (), {"meta": pl.DataFrame({"adduct": ["[M+H]+"] * 2, "precursor_mz": [1.0, 2]})})()
submit.query_masses = lambda queries, meta: pl.DataFrame({"qid": [0, 1], "query_mass": [1.0, 2]})
submit.build_candidates = lambda masses, library, ppm: cands
submit.library_structures = lambda: None
submit.prior_score = lambda: pl.col("prior")
submit.inverse_models = lambda specs: {None: Path("inverse.pt")}
submit.dedupe_tautomers = lambda short, score, workers: short
submit.generate = lambda masses, ppm, workers: None
submit.merge_generated = lambda pool, gen, x, workers: pool.with_columns(generated=pl.lit(False))
submit.stage1_evidence = lambda pool, *a, **k: (pool.select("qid", "ik14"), None)
submit.aligned = lambda pool, evidence: pool
submit.predict = lambda ranker, table: table["g" if Path(ranker).name == "ranker_g" else "s1"].to_numpy()
submit.reference_smiles = lambda *a: None
submit.guided = lambda *a: None
submit.merge_guided = lambda pool, *a: pool.with_columns(guided=pl.lit(False))
submit.rerank = lambda pool, *a: pool.with_columns(score=pl.col("s2"))
for name in ("ranker", "ranker_g", "ranker_s2"):
    (work / name).mkdir(parents=True, exist_ok=True)
    (work / name / "fold0.txt").touch()
(work / "forward.pt").touch()
(work / "sample.csv").write_text("molecule_id,smiles\\nm0,CCO\\nm1,CCO\\nm2,CCO\\n")
sys.argv = ["submit", "--mode", "ranker", "--test", str(work), "--sample", str(work / "sample.csv"),
            "--out", str(work / "submission.csv"), "--ranker", str(work / "ranker"),
            "--ranker-guided", str(work / "ranker_g"), "--ranker-s2", str(work / "ranker_s2"),
            "--forward", str(work / "forward.pt"), "--omni", str(work / "none"), "--critic", str(work / "none"),
            "--readout", str(work / "none"), "--combined", str(work / "none"), "--workers", "1"]
submit.main()
"""


@pytest.mark.parametrize(("fault", "fell", "heads"), [
    ("", [], ("a", "d")),
    ("stage2", ["stage2"], ("c", "f")),
    ("guided", ["guided"], ("a", "d")),
    ("guided,stage2", ["guided", "stage2"], ("b", "e")),
])
def test_a_stage_that_raises_leaves_the_level_before_it_and_each_level_is_written_as_made(tree, tmp_path, fault, fell,
                                                                                          heads):
    ledger = tmp_path / "ledger.jsonl"
    done = subprocess.run([PY, "-c", textwrap.dedent(LEVELS), str(tmp_path)], cwd=tree, capture_output=True, text=True,
                          env={"PYTHONPATH": str(tree / "src"), "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "2",
                               "CASMI_LEDGER": str(ledger), "CASMI_FAULT": fault})
    assert done.returncode == 0, done.stderr
    rows = [line.split(",") for line in (tmp_path / "submission.csv").read_text().splitlines()[1:]]
    assert [(m, s.split(";")[0]) for m, s in rows] == [("m0", heads[0]), ("m1", heads[1]), ("m2", "CCO")]
    events = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert [e["stage"] for e in events if e["event"] == "fell_back"] == fell
    assert [e["stage"] for e in events if e["event"] == "reached"] == [
        s for s in ("prior", "stage1", "guided", "stage2") if s not in fell]
    for stage in fell:
        assert f"FALLBACK: {stage} raised RuntimeError: {stage}: injected fault" in done.stdout


def test_a_stage_that_kills_its_process_leaves_the_last_level_written(tree, tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    done = subprocess.run([PY, "-c", textwrap.dedent(LEVELS), str(tmp_path)], cwd=tree, capture_output=True, text=True,
                          env={"PYTHONPATH": str(tree / "src"), "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "2",
                               "CASMI_LEDGER": str(ledger), "CASMI_FAULT": "kill-stage2"})
    assert done.returncode == -9
    assert [json.loads(line)["stage"] for line in ledger.read_text().splitlines()] == ["prior", "stage1", "guided"]
    assert (tmp_path / "submission.csv").read_text().splitlines()[1].startswith("m0,c;")


def test_a_probe_mode_raises_where_the_release_falls_back(tree, tmp_path):
    body = textwrap.dedent(LEVELS).replace('"--mode", "ranker"', '"--mode", "novel-first"').replace(
        "submit.main()", "submit.known = lambda: pl.lit(True)\nsubmit.main()")
    done = subprocess.run([PY, "-c", body, str(tmp_path)], cwd=tree, capture_output=True, text=True,
                          env={"PYTHONPATH": str(tree / "src"), "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "2",
                               "CASMI_FAULT": "stage2"})
    assert done.returncode != 0 and "stage2: injected fault" in done.stderr
