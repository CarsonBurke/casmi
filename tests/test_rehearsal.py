"""Release/phase integrity and complete-population orchestration without neural execution."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import rehearsal, submit


def signed_release(tmp_path, monkeypatch):
    root = tmp_path / "release"
    package = root / "src/casmi"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "rehearsal.py").write_text("# frozen fixture\n")
    source = SimpleNamespace(__file__=str(package / "__init__.py"))
    monkeypatch.setattr(rehearsal, "casmi", source)
    monkeypatch.setattr(rehearsal, "__file__", str(package / "rehearsal.py"))
    monkeypatch.setattr(rehearsal, "sys", SimpleNamespace(modules={"casmi": source}))
    files = {str(path.relative_to(root)): rehearsal.file_digest(path) for path in package.glob("*.py")}
    (root / "casmi-release.json").write_text(json.dumps({"format": "casmi.release.v1", "files": files}))
    return root


@pytest.mark.parametrize("defect", ["payload", "unsigned_source", "extra_model", "escaping_path", "active_source"])
def test_release_admission_rejects_changed_or_unstaged_code(tmp_path, monkeypatch, defect):
    root = signed_release(tmp_path, monkeypatch)
    assert rehearsal.release_binding(root)["root"] == str(root)
    if defect == "payload":
        (root / "src/casmi/rehearsal.py").write_text("changed")
    elif defect == "unsigned_source":
        (root / "src/casmi/injected.py").write_text("changed")
    elif defect == "extra_model":
        (root / "data/models").mkdir(parents=True)
        (root / "data/models/inverse_extra.pt").write_bytes(b"unbound extra inverse producer")
    elif defect == "escaping_path":
        manifest = json.loads((root / "casmi-release.json").read_text())
        manifest["files"]["../escape"] = {}
        (root / "casmi-release.json").write_text(json.dumps(manifest))
    else:
        monkeypatch.setattr(rehearsal, "__file__", str(tmp_path / "live.py"))
    with pytest.raises(ValueError):
        rehearsal.release_binding(root)


def test_runtime_clone_allows_only_known_derived_cache_growth(tmp_path, monkeypatch):
    root = signed_release(tmp_path, monkeypatch)
    expected = rehearsal.release_binding(root)
    cache = root / "data/cache/rdkit-fixture"
    cache.mkdir(parents=True)
    (cache / "part.parquet").write_bytes(b"derived cache fixture")
    bytecode = root / "src/casmi/__pycache__"
    bytecode.mkdir()
    (bytecode / "module.pyc").write_bytes(b"bytecode fixture")
    assert rehearsal.release_binding(root) == expected


def test_gpu_runtime_configures_allocator_before_any_cuda_probe(monkeypatch):
    import torch

    calls = []
    monkeypatch.setattr("casmi.cuda_graph.use_expandable_segments", lambda: calls.append("allocator"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: calls.append("probe") or True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture GPU")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))
    assert rehearsal.runtime_binding(gpu=True)["cuda"]["device"] == "fixture GPU"
    assert calls == ["allocator", "probe"]


def test_completed_phase_rejects_changed_bytes_inventory_or_binding(tmp_path):
    phase = tmp_path / "guided-evidence"
    phase.mkdir()
    (phase / "evidence.parquet").write_bytes(b"original fixture")
    binding = {"phase": "guided-evidence", "parent": "original"}
    receipt = {"binding": binding, "outputs": rehearsal._files({"evidence.parquet": phase / "evidence.parquet"})}
    (phase / "complete.json").write_text(json.dumps(receipt))
    assert rehearsal.completed_phase(phase, binding) == receipt
    with pytest.raises(ValueError, match="dependencies changed"):
        rehearsal.completed_phase(phase, {**binding, "parent": "other"})
    (phase / "unexpected").write_text("extra")
    with pytest.raises(ValueError, match="inventory changed"):
        rehearsal.completed_phase(phase, binding)
    (phase / "unexpected").unlink()
    (phase / "evidence.parquet").write_bytes(b"modified fixture")
    with pytest.raises(ValueError, match="bytes changed"):
        rehearsal.completed_phase(phase, binding)


QUERIES, SPECTRA = 400, 1213  # the visible test population


def population(tmp_path):
    n = QUERIES
    queries = pl.DataFrame({"qid": np.arange(n), "molecule_id": [f"m{i}" for i in range(n)],
                            "spectra": [list(range(i, SPECTRA, n)) for i in range(n)]})
    sample = tmp_path / "sample.csv"
    queries.select("molecule_id").reverse().write_csv(sample)
    return queries, sample


def test_population_and_final_csv_require_complete_identity_and_25_answers(tmp_path):
    queries, sample = population(tmp_path)
    rehearsal.validate_population(queries, sample, SPECTRA)
    with pytest.raises(ValueError, match="all 400 test queries"):
        rehearsal.validate_population(queries.head(399), sample, SPECTRA)
    # A held-out population is the sample's, of any size, but still the sample's exactly.
    with pytest.raises(ValueError, match="each of the 400 sample molecules"):
        rehearsal.validate_population(queries.head(399), sample, SPECTRA, held_out=True)
    small = tmp_path / "small.csv"
    queries.head(2).select("molecule_id").write_csv(small)
    rehearsal.validate_population(queries.head(2).with_columns(spectra=pl.Series([[0, 1], [2]])), small, 3,
                                  held_out=True)
    with pytest.raises(ValueError, match="all 400 test queries"):
        rehearsal.validate_population(queries.head(2).with_columns(spectra=pl.Series([[0, 1], [2]])), small, 3)
    with pytest.raises(ValueError, match="population qid"):
        rehearsal.validate_population(queries.with_columns(qid=pl.lit(0)), sample, SPECTRA)
    answers = queries.select("qid").with_columns(smiles=pl.lit(["C" * i for i in range(1, 26)]))
    output = tmp_path / "submission.csv"
    submit.write_submission(answers, queries, sample, output)
    rehearsal.validate_submission(output, sample)
    submit.write_submission(answers.with_columns(smiles=pl.lit(["CC"])), queries, sample, output)
    with pytest.raises(ValueError, match="exactly 25"):
        rehearsal.validate_submission(output, sample)


@pytest.mark.parametrize("defect", ["global_duplicate", "missing_spectrum"])
def test_population_requires_disjoint_complete_acquisitions(tmp_path, defect):
    queries, sample = population(tmp_path)
    broken = queries.to_dict(as_series=False)
    if defect == "global_duplicate":
        broken["spectra"][0][0] = broken["spectra"][1][0]
    else:
        broken["spectra"][0].pop()
    with pytest.raises(ValueError, match="every stored spectrum exactly once"):
        rehearsal.validate_population(pl.DataFrame(broken, schema=queries.schema), sample, SPECTRA)


def coordinator(tmp_path, monkeypatch):
    job = rehearsal.Rehearsal.__new__(rehearsal.Rehearsal)
    job.queries, sample = population(tmp_path)
    job.root, job.out = tmp_path / "release", tmp_path / "run"
    job.root.mkdir()
    job.args = SimpleNamespace(sample=sample, ppm=10.0, workers=1, top=500, unseen_lib="unknown",
                               max_rows=1000, max_pairs=5000)
    job.models = job.root / "data/models"
    job.inverse = {None: Path("inverse.pt")}
    job.guided_k, job.guided_refs = 20, 5
    job.readout = job.envprior = None
    job.backend, job.exclusions = "poe", None
    job.qstore = SimpleNamespace(meta=pl.DataFrame({"adduct": ["x"], "precursor_mz": [30.0]}))
    job.release, job.config, job.runtime = {"frozen": "release"}, {"workers": 1}, {"fixture": "runtime"}
    job.inputs = {"paths": {"sample": str(sample)}, "files": rehearsal._files({"sample": sample})}
    monkeypatch.setattr(rehearsal, "release_binding", lambda root, **kwargs: job.release)
    monkeypatch.setattr(rehearsal, "runtime_binding", lambda **kwargs: job.runtime)
    monkeypatch.setattr(rehearsal, "begin_execution", lambda **kwargs: dict(job.runtime))
    monkeypatch.setattr(rehearsal, "finish_execution", lambda runtime, *args, **kwargs: {**runtime, "wall_seconds": 0.0})
    return job


def test_phase_failure_never_publishes_and_exact_completed_phase_is_reused(tmp_path, monkeypatch):
    job = coordinator(tmp_path, monkeypatch)

    def interrupted(phase, out):
        (out / "pool.parquet").write_bytes(b"partial")
        raise RuntimeError("interrupted before completion")

    monkeypatch.setattr(job, "execute", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        job.run("prepare")
    assert not (job.out / "prepare").exists()
    assert not list(job.out.glob(".prepare.*"))

    def complete(phase, out):
        for name in rehearsal.OUTPUTS[phase]:
            (out / name).write_bytes(b"completed fixture")

    monkeypatch.setattr(job, "execute", complete)
    job.run("prepare")
    monkeypatch.setattr(job, "execute", lambda *args: pytest.fail("recomputed an immutable completed phase"))
    job.run("prepare")
    job.config["workers"] = 2
    with pytest.raises(ValueError, match="dependencies changed"):
        job.run("prepare")


def test_input_mutation_during_phase_aborts_publication(tmp_path, monkeypatch):
    job = coordinator(tmp_path, monkeypatch)

    def mutate(phase, out):
        for name in rehearsal.OUTPUTS[phase]:
            (out / name).write_bytes(b"complete but stale output")
        job.args.sample.write_text("changed input")

    monkeypatch.setattr(job, "execute", mutate)
    with pytest.raises(ValueError, match="test inputs changed"):
        job.run("prepare")
    assert not (job.out / "prepare").exists()


def test_shard_plan_bounds_rows_and_pairs_without_dropping_or_reordering_rows():
    keys = pl.DataFrame({"qid": [0] * 7 + [1] * 4, "ik14": [f"key{i}" for i in range(11)]})
    queries = pl.DataFrame({"qid": [0, 1], "spectra": [[0, 1, 2], [3]]})
    plan = rehearsal.plan_shards(keys, queries, max_rows=4, max_pairs=7)
    assert plan["rows"] == 11 and plan["spectrum_pairs"] == 25
    restored = []
    for index, shard in enumerate(plan["shards"]):
        assert shard["index"] == index and shard["rows"] <= 4 and shard["spectrum_pairs"] <= 7
        part = keys.slice(shard["start"], shard["rows"])
        assert rehearsal.keys_digest(part) == shard["keys_sha256"]
        restored.append(part)
    assert pl.concat(restored).equals(keys)
    assert plan["shards"][0]["stop"] < 7  # A large query spans shards.
    assert rehearsal.plan_shards(keys.head(0), queries, 4, 7)["shards"] == []
    with pytest.raises(ValueError, match="one candidate exceeds"):
        rehearsal.plan_shards(keys, queries, 4, 2)


def test_gpu_execution_statistics_reset_and_synchronize_without_neural_work(monkeypatch):
    import torch

    calls = []
    monkeypatch.setattr(rehearsal, "runtime_binding", lambda **kwargs: {"cuda": "fixture"})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: calls.append("reset"))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 123)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 456)
    monkeypatch.setattr(rehearsal.time, "monotonic", lambda: 20.)
    runtime = rehearsal.begin_execution(gpu=True)
    result = rehearsal.finish_execution(runtime, 10., gpu=True)
    assert calls == ["sync", "reset", "sync"]
    assert result == {"cuda": "fixture", "wall_seconds": 10., "max_memory_allocated_bytes": 123,
                      "max_memory_reserved_bytes": 456}


@pytest.mark.parametrize("defect", [None, "helper", "other_payload", "prepare_ast", "config", "outputs"])
def test_prepare_adoption_requires_exact_legacy_source_and_preserves_proof(tmp_path, monkeypatch, defect):
    verify_release = rehearsal.release_binding
    source = Path(rehearsal.__file__).read_text()
    job = coordinator(tmp_path, monkeypatch)
    job.config = {"ppm": 10., "workers": 1, "max_rows": 1000, "max_pairs": 5000}
    old_root, old_run = tmp_path / "old-release", tmp_path / "old-run"
    old_source = source.replace("Analog search runs once", "Analog search executes once")
    old_hash = hashlib.sha256(old_source.encode()).hexdigest()
    assert rehearsal.LEGACY_PREPARE_SOURCE == "6007a692d4ca4950c2e7d6afa55cb2b9e922e5869c74b88a9a52327e9e531501"
    monkeypatch.setattr(rehearsal, "LEGACY_PREPARE_SOURCE", old_hash)
    if defect == "prepare_ast":
        source = source.replace("retrieved.with_columns(is_true=pl.lit(False))", "retrieved.with_columns(is_true=pl.lit(True))")
    for root, code in ((job.root, source), (old_root, old_source)):
        package = root / "src/casmi"
        package.mkdir(parents=True)
        (package / "rehearsal.py").write_text(code)
        (package / "__init__.py").write_text("")
        payload = root / "model.fixture"
        payload.write_bytes(b"same complete model" if defect != "other_payload" or root == old_root else b"other model")
        files = {str(path.relative_to(root)): rehearsal.file_digest(path) for path in root.rglob("*") if path.is_file()}
        (root / "casmi-release.json").write_text(json.dumps({"format": "casmi.release.v1", "files": files}))
    monkeypatch.setattr(rehearsal, "release_binding", lambda root, **kwargs: verify_release(root, active=False))
    job.release = rehearsal.release_binding(job.root)
    original_dir = old_run / "prepare"
    original_dir.mkdir(parents=True)
    for name in rehearsal.OUTPUTS["prepare"]:
        (original_dir / name).write_bytes(f"original {name}".encode())
    original_binding = {**job.binding("prepare"), "format": "casmi.submission-rehearsal.v1",
                        "release": rehearsal.release_binding(old_root),
                        "config": {"ppm": 11. if defect == "config" else 10., "workers": 1}}
    original = {"binding": original_binding, "execution_runtime": {"old": True},
                "outputs": rehearsal._files({name: original_dir / name for name in rehearsal.OUTPUTS["prepare"]})}
    (original_dir / "complete.json").write_text(json.dumps(original))
    if defect == "helper":
        monkeypatch.setattr(rehearsal, "LEGACY_PREPARE_SOURCE", "0" * 64)
    elif defect == "outputs":
        (original_dir / "pool.parquet").write_bytes(b"tampered")
    if defect:
        with pytest.raises(ValueError):
            job.adopt_prepare(old_root, old_run)
        assert not (job.out / "prepare").exists()
    else:
        job.adopt_prepare(old_root, old_run)
        imported = rehearsal.completed_phase(job.out / "prepare", job.binding("prepare"))
        assert imported["adoption"]["original_receipt"] == original
        assert imported["adoption"]["operation"].endswith("generation was not rerun")
        assert imported["outputs"] == original["outputs"]
        assert (job.out / "prepare/pool.parquet").stat().st_ino != (original_dir / "pool.parquet").stat().st_ino


@pytest.mark.parametrize(("invalid_final", "withheld", "backend"),
                         [(False, False, "poe"), (True, False, "poe"), (False, True, "poe"), (False, False, "lightgbm")])
def test_full_phase_chain_scores_only_guided_additions_and_uses_real_rerank(tmp_path, monkeypatch, invalid_final,
                                                                           withheld, backend):
    from casmi.chem import metric_key
    from casmi.exclusions import SCHEMA, Exclusions
    from casmi.generate import guided

    job = coordinator(tmp_path, monkeypatch)
    job.backend = backend
    if withheld:
        # Held-out population: query 3 is a C3 simulation (its structure absent from every database), query 5 a
        # C1 one (its own measurement withheld from the library); fold 2 and 0 held them out of training.
        job.exclusions = Exclusions.from_table(pl.DataFrame(
            {"molecule_id": ["m3", "m5"], "withheld_spectra": [[], [11, 12]], "withheld_mols": [[8], []],
             "absent": [[{"key": metric_key("CCO"), "smiles": "CCO", "formula": "C2H6O"}], []], "fold": [2, 0]},
            schema=SCHEMA), job.queries)

    def check_folds(qid: pl.Series, folds) -> None:
        """Every learned member scores the Kaggle path; a held-out query gets only the one that held it out."""
        if not withheld:
            assert folds is None
        else:
            assert folds.tolist() == [{3: 2, 5: 0}.get(q, -1) for q in qid.to_list()]

    def predict(path, rows, folds, *, num_threads=None):  # `rank.predict`'s signature
        check_folds(rows["qid"], folds)
        return rows["inv_mean"].to_numpy()
    keys = [(q, i) for q in range(400) for i in range(26)]
    pool = pl.DataFrame({"qid": [q for q, _ in keys], "ik14": [f"key{i:02}" for _, i in keys],
                         "smiles": ["C" * (i + 1) for _, i in keys], "formula": ["C2H6"] * len(keys),
                         "mono": [30.0] * len(keys), "query_mass": [30.0] * len(keys)})
    pool = pool.with_columns(**{name: pl.lit(False) for name in
                               ("in_pubchem", "in_coconut", "in_lotus", "in_library", "is_true", "generated")},
                             **{name: pl.lit(0) for name in ("pc_n_cids", "pc_literature", "pc_patents", "pc_synonyms", "n_routes")})
    calls, reference = [], pl.DataFrame({"qid": [0], "mol_id": [1], "sim": [.5]})
    monkeypatch.setattr(submit, "reference_store", lambda: [0])
    monkeypatch.setattr(submit, "build_index", lambda *args: object())
    def search(queries, *args, **kwargs):
        assert queries.height == 400
        if withheld:
            assert queries.filter(pl.col("qid").is_in([3, 5])).select("exclude_mols", "exclude_spectra").rows() == [
                ([8], []), ([], [11, 12])]
        else:
            assert queries.columns == ["qid", "spectra"]
        return reference
    monkeypatch.setattr(submit, "search_analogs", search)
    monkeypatch.setattr(submit, "query_masses", lambda *args: job.queries.select("qid").with_columns(query_mass=pl.lit(30.0)))
    monkeypatch.setattr(submit, "library_structures", lambda: None)
    seed_truth = None if job.exclusions is None else job.exclusions.seed_truth(pl.UInt32)

    def retrieve(*args, exclusions):
        assert exclusions is job.exclusions
        return pool

    def generate(*args, c3_truth):
        assert c3_truth is None if seed_truth is None else c3_truth.equals(seed_truth)

    monkeypatch.setattr(submit, "build_candidates", retrieve)
    monkeypatch.setattr(submit, "generate", generate)
    monkeypatch.setattr(submit, "merge_generated", lambda *args: pool)

    def evidence(rows, queries, store, inverse, unseen, work, workers, done, analogs=None, exclusions=None):
        assert exclusions is job.exclusions
        assert queries.columns == ["qid", "molecule_id", "spectra"]
        assert queries.equals(job.queries.filter(pl.col("qid").is_in(rows["qid"].unique().implode())))
        assert rows.height <= job.args.max_rows
        assert sum(len(ids) for q, ids in queries.select("qid", "spectra").iter_rows()
                   for _ in range(rows.filter(pl.col("qid") == q).height)) <= job.args.max_pairs
        calls.append((rows.height, analogs))
        return rows.select("qid", "ik14").with_columns(inv_mean=pl.when(pl.col("ik14") == "new").then(2.).otherwise(1.)), reference

    monkeypatch.setattr(submit, "stage1_evidence", evidence)
    monkeypatch.setattr(submit, "predict", predict)

    def additions(masses, refs, k, ppm, workers, c3_truth):
        assert c3_truth is None if seed_truth is None else c3_truth.equals(seed_truth)
        assert masses.height == 400 and refs.height == 400 * 5 and k == 20
        return job.queries.select("qid").with_columns(
            ik14=pl.lit("new"), smiles=pl.lit("N"), formula=pl.lit("NH3"), mono=pl.lit(17.0),
            edit_name=pl.lit("attach:test"), seed_sim=pl.lit(.7), seed_literature=pl.lit(3), n_routes=pl.lit(1))

    monkeypatch.setattr(guided, "guided", additions)

    class PoE:
        required_columns = ["qid", "ik14", "inv_mean", "fwd_ll"]

        def validate_candidates(self, rows, *, pending_columns=()):
            assert set(self.required_columns) <= set(rows.columns) | set(pending_columns)

        def score_candidates(self, rows, fold=None):
            check_folds(rows["qid"], None if not withheld else np.full(rows.height, -1 if fold is None else fold))
            return rows.select("qid", "ik14", pl.col("inv_mean").alias("poe_score")).reverse()

    job.poe = PoE() if backend == "poe" else None
    if backend == "poe":
        job.poe.required_columns.extend(["fwd_readout", "env_np"])
    job.readout, job.envprior = Path("readout.pt"), Path("envprior.npz")
    producers = []

    from casmi.envprior import EnvCounts

    monkeypatch.setattr(EnvCounts, "load", lambda path: object())
    monkeypatch.setattr("casmi.envprior.env_scores", lambda rows, *args:
                        rows.select("qid", "ik14").with_columns(env_np=pl.lit(.3)))

    def forward(model, rows, spectra, store, workers):
        assert len(spectra) == 400 and rows.height == 400 * 27
        return rows.select("qid", "ik14").with_columns(fwd_ll=pl.lit(-1.), fwd_explained=pl.lit(.8)).reverse()

    def exported(model, rows, spectra, store, workers, *, peaks):
        assert peaks == job.out / "work/finalize/forward_peaks"
        producers.append("forward")
        return forward(model, rows, spectra, store, workers)

    def readout(model, peaks, fwd, *, held_out: np.ndarray | None):
        assert model == job.readout
        check_folds(fwd["qid"], held_out)
        producers.append("readout")
        return fwd.select("qid", "ik14").with_columns(fwd_readout=pl.lit(.5))

    monkeypatch.setattr("casmi.forward.predict.forward_scores_with_peaks", exported)
    monkeypatch.setattr("casmi.forward.readout.readout_scores", readout)
    monkeypatch.setattr(submit, "dedupe_tautomers", lambda rows, *args: rows)
    if invalid_final:
        top_answers = submit.top_answers
        monkeypatch.setattr(submit, "top_answers", lambda *args: top_answers(*args).with_columns(pl.col("smiles").list.head(1)))
    for phase in rehearsal.PHASES:
        if phase.endswith("-evidence-shard"):
            stage = phase.removesuffix("-evidence-shard")
            # An incomplete shard set never admits the aggregate.
            with pytest.raises(ValueError, match="absent or incomplete"):
                job.run(f"{stage}-evidence")
            if stage == "base":
                def interrupted(*args, **kwargs):
                    raise RuntimeError("interrupted raw scorer")
                with monkeypatch.context() as patch:
                    patch.setattr(submit, "stage1_evidence", interrupted)
                    with pytest.raises(RuntimeError, match="interrupted raw scorer"):
                        job.run_shard(stage, 0)
                assert not job.shard_path(stage, 0).exists()
            for shard in job.plan(stage)["shards"]:
                job.run_shard(stage, shard["index"])
            before = len(calls)
            job.run_shard(stage, 0)
            assert len(calls) == before
            continue
        if phase == "finalize" and invalid_final:
            with pytest.raises(ValueError, match="exactly 25"):
                job.run(phase)
            assert not (job.out / "finalize").exists()
            return
        job.run(phase)
    assert sum(count for count, _ in calls) == 400 * 27
    assert all(analogs.equals(reference) for _, analogs in calls)
    assert producers == ["forward", "readout"]
    frozen = job.read("guided-evidence", "evidence")
    assert frozen.filter(pl.col("ik14") != "new")["inv_mean"].unique().to_list() == [1.0]
    assert frozen.filter(pl.col("ik14") == "new")["inv_mean"].unique().to_list() == [2.0]
    rehearsal.validate_submission(job.out / "finalize/submission.csv", job.args.sample)
    # Parent bytes, rather than merely their filenames, constrain later phases.
    (job.out / "base-evidence/evidence.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="bytes changed"):
        job.run("finalize")


def test_held_out_rehearsal_never_adopts_a_prepare(tmp_path, monkeypatch):
    job = coordinator(tmp_path, monkeypatch)
    job.exclusions = object()
    with pytest.raises(ValueError, match="runs its own prepare"):
        job.adopt_prepare(tmp_path / "old_release", tmp_path / "old_run")
    assert not (job.out / "prepare").exists()
