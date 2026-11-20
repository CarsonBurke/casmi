import json
import subprocess
import sys

import numpy as np
import polars as pl
import pytest

from casmi.denovo.tokens import Vocab
from scripts.hardneg import c2


@pytest.fixture
def chemistry_modules(tmp_path, monkeypatch):
    """Small chemistry fixtures also run in a checkout without the local Kaggle archive."""
    if (c2.RELEASE / "src").exists():
        return
    from casmi import chem
    from casmi.denovo import chemistry, tokens
    from casmi.receipt import file_digest

    root = tmp_path / "chemical_fixture"
    (root / "src").mkdir(parents=True)
    (root / "src/casmi").symlink_to(c2.Path(chem.__file__).parent, target_is_directory=True)
    monkeypatch.setattr(c2, "RELEASE", root)
    monkeypatch.setattr(
        c2,
        "release_files",
        lambda: {
            f"src/{m.__name__.replace('.', '/')}.py": file_digest(c2.Path(m.__file__))
            for m in (chem, chemistry, tokens)
        },
    )


def test_blind_selection_uses_registry_ordered_scans_and_preserves_zeros():
    registry = pl.DataFrame(
        {
            "bag_id": ["a", "b"],
            "formula": ["CH4", "C2H6O"],
            "spectra": [[20], [31, 29]],
            "truth_key": ["A", "B"],
        }
    )
    selected = pl.DataFrame({"bag_id": ["b", "a"], "spectra": [[77], [999]], "truth_key": ["X", "Y"]})
    table = c2.cohort(registry, selected)
    assert table.columns == ["qid", "bag_id", "spectra", "formula"]
    assert table.rows() == [(0, "b", [31, 29], "C2H6O"), (1, "a", [20], "CH4")]
    with pytest.raises(ValueError, match="outside the registered TRAIN"):
        c2.cohort(registry, selected.with_columns(bag_id=pl.Series(["b", "outside"])))
    with pytest.raises(ValueError, match="distinct"):
        c2.cohort(registry, pl.concat([selected, selected.head(1)]))


def fixture_sequences():
    vocab = Vocab.build({"C", "O", "("})
    rows = ["CCO", "CCO", "OCC", "COC", "CCCC", "C(", "COC"]
    ids = np.full((len(rows), 10), vocab.pad, dtype=np.uint8)
    for pos, smiles in enumerate(rows):
        seq = vocab.encode(smiles)
        ids[pos, : len(seq)] = seq
    scores = np.array([-1.2, -2.8, -3.3, -3.0, -0.5, -0.2, -0.01], dtype=np.float32)
    done = np.array([True] * 6 + [False])
    return vocab, ids, scores, done


def native_projection():
    vocab, ids, scores, done = fixture_sequences()
    raw = c2.spellings(ids, scores, done, vocab)
    unique = sorted({s for s, _ in raw})
    chem = dict(zip(unique, c2.chemistry_chunk(unique), strict=True))
    return c2.native_places(raw, chem, json.dumps([["C", 2], ["H", 6], ["O", 1]]))


@pytest.mark.usefixtures("chemistry_modules")
def test_generation_projection_keeps_physical_drawing_and_native_probability():
    ranked = native_projection()
    assert [s for _, s in ranked] == ["CCO", "COC"]
    assert ranked[0][0] == pytest.approx(np.logaddexp(-2.8, -3.3))
    assert ranked[1][0] == pytest.approx(-3.0)
    vocab, ids, scores, done = fixture_sequences()
    ids[0] = vocab.pad
    with pytest.raises(ValueError, match="missing EOS"):
        c2.spellings(ids, scores, done, vocab)


@pytest.mark.usefixtures("chemistry_modules")
def test_native_charge_acceptance_is_distinct_from_the_drawn_formula():
    from casmi.generate.pipeline import _identities

    raw = [("C[NH+]C", -2.5), ("CNC", -3.0)]
    chemistry = dict(zip((s for s, _ in raw), c2.chemistry_chunk([s for s, _ in raw]), strict=True))
    ranked = c2.native_places(raw, chemistry, json.dumps([["C", 2], ["H", 7], ["N", 1]]))
    assert [s for _, s in ranked] == ["C[NH+]C", "CNC"]
    assert [formula for _, formula, _ in _identities([s for _, s in ranked])] == ["C2H7N+", "C2H7N"]


@pytest.mark.skipif(not (c2.RELEASE / "src").is_dir(), reason="production release fixture is local")
def test_matches_sealed_release_structure_order(tmp_path, monkeypatch):
    vocab, ids, scores, done = fixture_sequences()
    draws = tmp_path / "fixture.npz"
    np.savez(draws, ids=ids, scores=scores, done=done)
    code = """
import json, numpy as np, sys
from casmi.aligned.reach import _init, structures
_init(tuple(json.loads(sys.argv[2])))
with np.load(sys.argv[1]) as d:
    print(json.dumps(structures(d['ids'], d['scores'], d['done'], 'C2H6O')[0]))
"""
    monkeypatch.setenv("PYTHONPATH", str(c2.RELEASE / "src"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    native = subprocess.check_output(
        [sys.executable, "-c", code, str(draws), json.dumps(vocab.tokens)], cwd=tmp_path, text=True
    )
    assert json.loads(native) == [list(x) for x in native_projection()]


def test_finish_does_not_drop_emitted_truths_or_empty_attempts(tmp_path, monkeypatch):
    from argparse import Namespace

    from casmi import cache, chem, hardneg
    from casmi.denovo import chemistry, tokens
    from casmi.eval import candidates
    from casmi.generate import pipeline
    from casmi.receipt import file_digest, write
    from scripts.hardneg.c2_publish import publish

    # The model paths here are a CPU fixture of the native draw output, the ledger and output files are real.
    registry = tmp_path / "registry"
    b = hardneg.with_bag_ids(
        pl.DataFrame(
            dict(
                mol_id=[4, 5],
                truth_key=["ETHANOL", "METHANE"],
                truth_smiles=["CCO", "C"],
                formula=["H6C2O", "CH4"],
                lib=["lab", "lab"],
                spectra=[[3, 6], [2]],
            )
        )
    )
    hardneg.publish_round(
        registry,
        0,
        b,
        pl.DataFrame(schema=hardneg.NEGATIVE_SCHEMA),
        excluded_keys=[],
        excluded_spectra=[],
        inputs={"sources": "fixture"},
    )
    out = tmp_path / "draws_result"
    (out / "draws").mkdir(parents=True)
    release = tmp_path / "release"
    (release / "run").mkdir(parents=True)
    (release / "run/best.pt").write_bytes(b"checkpoint")
    (release / "src").mkdir()
    (release / "src/casmi").symlink_to(c2.Path(chem.__file__).parent, target_is_directory=True)
    monkeypatch.setattr(c2, "RELEASE", release)
    monkeypatch.setattr(c2, "DATA", tmp_path)
    hashes = {
        f"src/{m.__name__.replace('.', '/')}.py": file_digest(c2.Path(m.__file__))
        for m in (chem, chemistry, tokens)
    }
    monkeypatch.setattr(c2, "release_files", lambda: hashes)
    attempts = c2.cohort(b, b)
    attempts.write_parquet(out / "attempted.parquet")
    write(
        out / "prepare.json",
        dict(
            driver=file_digest(c2.Path(c2.__file__)),
            registry=str(registry),
            based_on=0,
            attempted=file_digest(out / "attempted.parquet"),
            cohort=file_digest(out / "attempted.parquet"),
            checkpoint=file_digest(release / "run/best.pt"),
            physical_registry="fixture",
            cohort_role="fit",
            cohort_receipt="fixture",
            split_binding="split",
            bag_binding="bags",
            producer=c2.PRODUCER,
            release="fixture",
            hypothesis="true formula",
            draws=7,
        ),
    )
    vocab, ids, scores, done = fixture_sequences()
    np.savez(out / "draws/0.npz", ids=ids, scores=scores, done=done)
    write(
        out / "launch.json",
        dict(
            native_driver=file_digest(c2.Path(c2.__file__)),
            prepare=file_digest(out / "prepare.json"),
            release="fixture",
        ),
    )
    write(
        out / "native.json",
        dict(
            prepare=file_digest(out / "prepare.json"),
            status=["decoded", "unsupported_formula"],
            files={"0": file_digest(out / "draws/0.npz")},
            vocab=vocab.tokens,
        ),
    )
    # Isolate fixture chemistry in the temporary directory, retaining the actual global cache API.
    monkeypatch.setattr(cache, "CACHE", tmp_path / "chem_cache")
    monkeypatch.setattr(cache, "_imap", lambda fn, items, workers, chunk, desc: [fn(items)])
    monkeypatch.setattr(pipeline, "IDENTITY_CACHE", tmp_path / "identity_cache")
    monkeypatch.setattr(
        candidates,
        "metric_keys",
        lambda ss, n: pl.DataFrame(
            {"smiles": ss, "key": [{"COC": "ETHER", "CCO": "ETHANOL"}[s] for s in ss]},
            schema={"smiles": pl.String, "key": pl.String},
        ),
    )
    report = c2.finish(Namespace(out=out, workers=1))
    assert report["decoded"] == 1 and report["attempted"] == 2
    assert pl.read_parquet(out / "emitted.parquet")["metric_key"].to_list() == ["ETHANOL", "ETHER"]
    emitted = pl.read_parquet(out / "emitted.parquet")
    assert emitted["candidate_formula"].unique().to_list() == ["C2H6O"]
    assert emitted["native_hypothesis_formula"].unique().to_list() == ["H6C2O"]
    denominator = pl.read_parquet(out / "denominator.parquet")
    assert denominator["status"].to_list() == ["decoded", "unsupported_formula"]
    assert denominator["keyed"].to_list() == [2, 0]
    assert json.loads((out / "binding.json").read_text())["observations"] == file_digest(
        out / "observations.parquet"
    )
    # Individual chemistry blocks cover exactly the same blind roster and can survive job retries.
    monkeypatch.setattr(c2, "CHEMISTRY_BAGS", 1)
    c2.register(Namespace(out=out, workers=1, block=1))
    with pytest.raises(FileNotFoundError):
        c2.finish(Namespace(out=out, workers=1))
    c2.register(Namespace(out=out, workers=1, block=0))
    c2.register(Namespace(out=out, workers=1, block=0))
    split_report = c2.finish(Namespace(out=out, workers=1))
    assert pl.read_parquet(out / "emitted.parquet").equals(emitted)
    assert split_report["proposals"] == report["proposals"]
    write(out / "finish.json", split_report)
    result = publish(out, 1)
    assert result == {"iteration": 1, "bags": 2, "all_emitted": 2, "target_aliases": 1, "observations": 1}
    receipt = hardneg.verify_round(registry, 1)
    assert receipt["inputs"]["producer_artifact"] == file_digest(out / "producer.json")
    assert receipt["inputs"]["producer_manifest"]["zero_keyed_bags"] == 1
    assert publish(out, 1) == result
    with (out / "denominator.parquet").open("ab") as f:
        f.write(b"modified")
    with pytest.raises(ValueError, match="changed C2 producer input"):
        publish(out, 1)


def test_launch_fixes_allocator_before_native_python_and_reuses_committed_draws(tmp_path, monkeypatch):
    from argparse import Namespace

    from casmi.receipt import file_digest, write

    driver = file_digest(c2.Path(c2.__file__))
    write(tmp_path / "prepare.json", {"driver": driver})
    monkeypatch.setattr(c2, "DATA", tmp_path)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    calls = []

    def native(cmd, *, env, check):
        assert check and cmd[-3] == "native"
        assert env["PYTORCH_CUDA_ALLOC_CONF"] == env["PYTORCH_ALLOC_CONF"] == "expandable_segments:False"
        assert env["TORCHINDUCTOR_COMPILE_THREADS"] == "2"
        assert c2.Path(env["PYTHONPATH"]) == c2.RELEASE / "src"
        calls.append(cmd)
        (tmp_path / "draws").mkdir()
        (tmp_path / "draws/0.npz").write_bytes(b"native trajectory")
        write(
            tmp_path / "native.json",
            {
                "prepare": file_digest(tmp_path / "prepare.json"),
                "files": {"0": file_digest(tmp_path / "draws/0.npz")},
            },
        )

    monkeypatch.setattr(c2.subprocess, "run", native)
    c2.decode(Namespace(out=tmp_path))
    c2.decode(Namespace(out=tmp_path))
    assert len(calls) == 1
    assert c2.load_json(tmp_path / "launch.json")["native_driver"] == driver
    (tmp_path / "draws/0.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="changed C2 producer input"):
        c2.decode(Namespace(out=tmp_path))


def test_single_native_stream_splits_into_disjoint_archives_without_duplicate_draws(tmp_path, monkeypatch):
    from casmi.receipt import file_digest, write
    from scripts.hardneg import c2_group

    common = dict(
        driver={"sha256": "fixture"},
        release="fixture",
        checkpoint="fixture",
        producer="fixture",
        draws=512,
        split_binding="sealed-split",
        physical_registry="sealed-spectrum-rows",
    )
    children = [tmp_path / "fit", tmp_path / "control"]
    for i, (d, role) in enumerate(zip(children, ("fit", "control"), strict=True)):
        d.mkdir()
        pl.DataFrame(
            {"qid": [0], "bag_id": [role], "spectra": [[i]], "formula": ["CH4" if i == 0 else "C2H6"]}
        ).write_parquet(d / "attempted.parquet")
        write(
            d / "prepare.json",
            common | {"internal_role": role, "attempted": file_digest(d / "attempted.parquet")},
        )

    def decoded(args):
        out = args.out
        (out / "draws").mkdir(exist_ok=True)
        for i in range(2):
            (out / "draws" / f"{i}.npz").write_bytes(str(i).encode())
        write(
            out / "launch.json",
            dict(
                prepare=file_digest(out / "prepare.json"), release="fixture", native_driver=common["driver"]
            ),
        )
        write(
            out / "native.json",
            dict(
                prepare=file_digest(out / "prepare.json"),
                status=["decoded", "decoded"],
                vocab=["C"],
                evidence={},
                native_decode_s=17.0,
                scope={},
                files={str(i): file_digest(out / "draws" / f"{i}.npz") for i in range(2)},
            ),
        )

    monkeypatch.setattr(c2, "decode", decoded)
    out = tmp_path / "joint"
    c2_group.run(out, *children)
    c2_group.run(out, *children)
    for i, d in enumerate(children):
        assert (d / "draws/0.npz").samefile(out / "draws" / f"{i}.npz")
        assert c2.load_json(d / "native.json")["joint"]["offset"] == i
        assert c2.load_json(d / "launch.json")["prepare"] == file_digest(d / "prepare.json")
