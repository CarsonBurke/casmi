import json
import subprocess
import sys

import numpy as np
import polars as pl
import pytest

from casmi.denovo.tokens import Vocab
from scripts.hardneg import c2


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


def test_generation_projection_keeps_physical_drawing_and_native_probability():
    ranked = native_projection()
    assert [s for _, s in ranked] == ["CCO", "COC"]
    assert ranked[0][0] == pytest.approx(np.logaddexp(-2.8, -3.3))
    assert ranked[1][0] == pytest.approx(-3.0)
    vocab, ids, scores, done = fixture_sequences()
    ids[0] = vocab.pad
    with pytest.raises(ValueError, match="missing EOS"):
        c2.spellings(ids, scores, done, vocab)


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

    from casmi import cache, hardneg
    from casmi.denovo import chemistry, tokens
    from casmi.eval import candidates
    from casmi.generate import pipeline
    from casmi.receipt import file_digest, write

    # The model paths here are a CPU fixture of the native draw output, the ledger and output files are real.
    registry = tmp_path / "registry"
    b = hardneg.with_bag_ids(
        pl.DataFrame(
            dict(
                mol_id=[4, 5],
                truth_key=["ETHANOL", "METHANE"],
                truth_smiles=["CCO", "C"],
                formula=["C2H6O", "CH4"],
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
    monkeypatch.setattr(c2, "RELEASE", release)
    hashes = {
        f"src/{m.__name__.replace('.', '/')}.py": file_digest(c2.Path(m.__file__))
        for m in (chemistry, tokens)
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
        ),
    )
    vocab, ids, scores, done = fixture_sequences()
    np.savez(out / "draws/0.npz", ids=ids, scores=scores, done=done)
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
    monkeypatch.setattr(pipeline, "IDENTITY_CACHE", tmp_path / "identity_cache")
    monkeypatch.setattr(
        candidates,
        "metric_keys",
        lambda ss, n: pl.DataFrame(
            {"smiles": ss, "key": [{"COC": "ETHER", "CCO": "ETHANOL"}[s] for s in ss]}
        ),
    )
    report = c2.finish(Namespace(out=out, workers=1))
    assert report["decoded"] == 1 and report["attempted"] == 2
    assert pl.read_parquet(out / "emitted.parquet")["metric_key"].to_list() == ["ETHANOL", "ETHER"]
    denominator = pl.read_parquet(out / "denominator.parquet")
    assert denominator["status"].to_list() == ["decoded", "unsupported_formula"]
    assert denominator["keyed"].to_list() == [2, 0]
    assert json.loads((out / "binding.json").read_text())["observations"] == file_digest(
        out / "observations.parquet"
    )
