"""Entirely synthetic. No trained weights, corpus, acquisition files or evaluation IDs."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch

from casmi.aligned.analog_retrieval import N_BINS
from casmi.chem import (
    ELEMENT_MASSES,
    PROTON,
    _morgan_chunk,
    formula_mass,
    formula_vector,
    metric_key,
    parse_formula,
)
from casmi.v33 import live_writer as w


def _formula(text):
    return formula_vector(parse_formula(text))


def _pmz(text):
    return formula_mass(parse_formula(text)) + PROTON


def _row(uid="new query", sid=123, formula="C4H10"):
    return dict(
        molecule_id=uid,
        spectrum_id=sid,
        precursor_mz=_pmz(formula),
        adduct="[M+H]+",
        instrument_type="instrument",
        collision_energy_ev=[None, 10, 30],
        ms2_mzs=[39.0, 44.0, 51.0],
        ms2_normalized_intensities=[1.0, 0.25, 0.0625],
    )


def _pin(root, spec):
    with (root / "manifest.json").open("wb") as f:
        data = json.dumps(spec, sort_keys=True).encode()
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def _spec(root):
    return json.loads((root / "manifest.json").read_bytes())


def _resign(root, name):
    spec = _spec(root)
    spec["files"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    return _pin(root, spec)


@pytest.fixture
def bundle(tmp_path):
    # One compact anonymous donor. The oxygenated query can generate isomers.
    vocab = w.Vocab.build({"C", "O"})
    names = ["[M+H]+"]
    cfg = w.WriterConfig(
        vocab=len(vocab.tokens),
        adducts=1,
        d=16,
        heads=2,
        enc_layers=1,
        dec_layers=2,
        ffn_mult=1,
        max_len=128,
        spectra=2,
        peaks=8,
        d_alt=4,
        mass_bands=4,
        lossless=True,
        context=4,
        context_layers=1,
        context_v2=True,
        formula_head=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = w.Writer(cfg, vocab)
    with torch.no_grad():
        model.token.weight.mul_(0.1)
    model.set_adduct_lines(w.adduct_lines(w.AdductVocab(names)))
    torch.save(dict(model.state_dict()), tmp_path / "weights.pt")
    counts = np.stack([_formula(s) for s in ("C2H6O", "C4H10", "C4H10", "C5H12")])
    masses = counts @ ELEMENT_MASSES
    cc_off = np.array([0, 1, 1, 1, 1], np.int64)
    mz = np.array([39.0], np.float32)
    one = np.array([1.0], np.float32)
    off = np.zeros(4 * N_BINS + 1, np.int64)
    off[3901:] = 1
    arrays = dict(
        cc_off=cc_off,
        cc_mz=mz,
        cc_w=one,
        lib_off=cc_off,
        lib_mz=mz,
        lib_qw=one,
        lib_ent=one,
        f_off=off,
        f_mol=np.array([0], np.int32),
        f_mz=mz,
        f_val=np.sqrt(mz),
        f_norm=np.array([np.sqrt(39.0), 0.0, 0.0, 0.0], np.float32),
        l_off=np.zeros_like(off),
        l_mol=np.array([], np.int32),
        l_mz=mz[:0],
        l_val=one[:0],
        l_norm=np.zeros(4, np.float32),
        m_mass=masses[1:2],
        m_group=np.array([0], np.uint64),
        m_formula=counts[1:2],
        sp_off=np.array([0, 6]),
        sp_tok=vocab.encode("CCCC").astype(np.uint8),
        formula_mass=masses,
        formula_counts=counts,
    )
    for k, arr in arrays.items():
        np.save(tmp_path / f"{k}.npy", arr, allow_pickle=False)
    spec = dict(
        format=w._FORMAT,
        custody=w._CUSTODY,
        audit_sha256=hashlib.sha256(b"fixture").hexdigest(),
        config=asdict(cfg),
        tokens=vocab.tokens,
        adducts=names,
        files={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in tmp_path.iterdir()},
    )
    return tmp_path, _pin(tmp_path, spec)


def test_real_cpu_issue_without_repository_scripts(bundle, monkeypatch):
    # Re-import the entry point to cover both top-level and deferred imports.
    import casmi.v33

    monkeypatch.delattr(casmi.v33, "live_writer")
    monkeypatch.delitem(sys.modules, w.__name__)
    for name in ("scripts", "scripts.aligned", "scripts.aligned.build_analog_store_v4_clean"):
        monkeypatch.setitem(sys.modules, name, None)
    package = importlib.import_module(w.__name__)
    root, pin = bundle
    writer = package.LiveWriter(root, manifest_sha256=pin, device="cpu")
    a, b = _row(), _row(89, "x", "C5H12")
    calls = []
    hook = writer.model.formula_head.register_forward_hook(lambda m, x, y: calls.append(y.shape))
    out = writer.stream(iter((a, b)))
    uid, first = next(out)
    assert not torch.is_inference_mode_enabled()
    assert uid == a["molecule_id"] and [p.smiles for p in first] == ["CCCC"]
    assert first[0].key == metric_key("CCCC")
    assert first[0].fp == _morgan_chunk(["CCCC"])[0].tobytes()
    assert first[0].formula == "C4H10" and first[0].mass == pytest.approx(a["precursor_mz"] - PROTON)
    [(other, second)] = list(out)
    assert other == 89 and [p.smiles for p in second] == ["CCCCC"]
    assert calls and writer.workspace is None
    hook.remove()
    renamed = dict(a, molecule_id="陌生", spectrum_id="random")
    assert list(writer.stream([b, renamed])) == [(89, second), ("陌生", first)]
    assert list(writer.stream([renamed])) == [("陌生", first)]


def test_physical_order_and_caps(bundle):
    root, pin = bundle
    writer = w.LiveWriter(root, manifest_sha256=pin, device="cpu")
    rows = [_row("z", 8), _row("z", 3, "C5H12"), _row("z", 9)]
    [(uid, scans)] = w._groups(rows, writer.adducts, 2)
    assert uid == "z" and len(scans) == 2
    src = w._acquire(scans, writer.adducts, writer.vocab, writer.cfg.peaks)
    np.testing.assert_array_equal(src.s_pmz, [_pmz("C4H10"), _pmz("C5H12")])
    np.testing.assert_array_equal(src.s_ce[:, :2], [[10.0, 30.0], [10.0, 30.0]])
    np.testing.assert_allclose(src.p_w, [1.0, 0.5, 0.25] * 2)
    donors = w._donors(src, writer.bank)
    assert donors[0].tolist() == [0]
    with torch.inference_mode():
        _, ctx, measured = writer._evidence(src, donors)
        assert measured.item() == pytest.approx(src.s_pmz.mean() - PROTON)
        assert ctx["c_tok"].shape[-1] == w.context_len(128)
        assert ctx["c_tok"][0, 0].count_nonzero() == 6
        assert ctx["c_feat"][0, 0, 0] > 0


def test_same_samples_across_query_offsets_and_new_identifiers(bundle, monkeypatch):
    root, pin = bundle
    writer = w.LiveWriter(root, manifest_sha256=pin, device="cpu")
    digests = []
    resolve = w._resolve

    def record(vocab, draws, formulas):
        digests.append([hashlib.sha256(x.tobytes()).digest() for block in draws for x in block])
        return resolve(vocab, draws, formulas)

    monkeypatch.setattr(w, "_resolve", record)
    a = _row("arbitrary", "a", "C2H6O")
    b = dict(a, molecule_id="different", spectrum_id="b")
    first, _, second = writer.stream([a, _row(), b])
    [alone] = writer.stream([a])
    assert {p.smiles for p in first[1]} == {"CCO", "COC"}
    assert first[1] == second[1] == alone[1]
    assert digests[0] == digests[2] == digests[3] != digests[1]


@pytest.mark.parametrize(
    "patch",
    [
        {"truth_key": "X"},
        {"formula": "C4H10"},
        {"owner_id": 1},
        {"qid": 1},
        {"clean_lib": [True]},
        {"adduct": "unknown"},
        {"precursor_mz": np.nan},
        {"ms2_mzs": [1]},
        {"collision_energy_ev": [1] * 7},
        {"ms2_normalized_intensities": [0, 0, 0]},
        {"spectrum_id": ""},
        {"ms2_mzs": [1, np.inf, 3]},
    ],
)
def test_rejects_labels_filters_and_bad_scans_even_past_cap(patch):
    with pytest.raises(ValueError):
        list(w._groups([_row(), _row(sid=2) | patch], w.AdductVocab(["[M+H]+"]), 1))


def test_no_split_id_or_duplicate_scan():
    names = w.AdductVocab(["[M+H]+"])
    with pytest.raises(ValueError, match="split"):
        list(w._groups([_row(), _row("other", 2), _row(sid=3)], names, 2))
    with pytest.raises(ValueError, match="duplicate"):
        list(w._groups([_row(), _row("other")], names, 2))


def test_manifest_and_payload_pins(bundle):
    root, pin = bundle
    for name in ("queries.parquet", "offers.parquet", "clean_lib.npy", "train_nb.npy", "best.pt"):
        (root / name).touch()
        with pytest.raises(ValueError, match="contents"):
            w._verify(root, pin)
        (root / name).unlink()
    spec = _spec(root)
    repin = _pin(root, spec | {"molecule_id": ["prior"]})
    with pytest.raises(ValueError, match="manifest"):
        w._verify(root, pin)
    with pytest.raises(ValueError, match="projection"):
        w._verify(root, repin)
    repin = _pin(root, spec | {"format": "blind-v5-projection-v1"})
    with pytest.raises(ValueError, match="projection"):
        w._verify(root, repin)
    repin = _pin(root, spec | {"custody": spec["custody"] | {"references": "owner-specific"}})
    with pytest.raises(ValueError, match="projection"):
        w._verify(root, repin)
    _pin(root, spec)
    (root / "sp_tok.npy").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed sp_tok"):
        w._verify(root, pin)


def test_cannot_use_training_checkpoint_or_masked_bank(bundle):
    root, _ = bundle
    weights = (root / "weights.pt").read_bytes()
    torch.save({"model": {}, "holdout": ["x"]}, root / "weights.pt")
    with pytest.raises(ValueError, match="only V5 tensors"):
        w.LiveWriter(root, manifest_sha256=_resign(root, "weights.pt"), device="cpu")
    (root / "weights.pt").write_bytes(weights)
    _resign(root, "weights.pt")
    np.save(root / "sp_off.npy", np.array([0, 0]))
    np.save(root / "sp_tok.npy", np.array([], np.uint8))
    _resign(root, "sp_off.npy")
    with pytest.raises(ValueError, match="masked donor"):
        w.LiveWriter(root, manifest_sha256=_resign(root, "sp_tok.npy"), device="cpu")


def test_calibration_and_retrieval_must_match(bundle):
    root, _ = bundle
    spec = _spec(root)
    pin = _pin(root, spec | {"adducts": ["[M+Na]+"]})
    with pytest.raises(ValueError, match="calibration"):
        w.LiveWriter(root, manifest_sha256=pin, device="cpu")
    _pin(root, spec)
    np.save(root / "f_mol.npy", np.array([1], np.int32))
    with pytest.raises(ValueError, match="posting"):
        w.LiveWriter(root, manifest_sha256=_resign(root, "f_mol.npy"), device="cpu")


def test_formula_windows_lower_tie_and_nearest_cap():
    mass = np.array([90.0, 110.0])
    assert w._window(mass, 100.0).tolist() == [0]
    assert not len(w._window(mass, np.nan))
    assert w._window(mass, 1e4).tolist() == [1]
    dense = np.linspace(99.999, 100.001, 1001)
    picked = w._window(dense, 100.0)
    assert len(picked) == 512 and picked[0] == 500


def test_native_stable_prefix_deduplicates_only_valid_completed_draws():
    vocab = w.Vocab.build({"C", "O", "="})
    routes = [_formula(s) for s in ("C2H6O", "C2H6O", "C3H8")]
    draws = []
    for n in w._DRAWS:
        draws.append((np.zeros((n, 8), np.uint8), np.full(n, -np.inf), np.zeros(n, bool)))
    assert w._resolve(vocab, draws, routes) == ()

    def place(route, i, literal, score, done=True):
        ids = vocab.encode(literal)
        draws[route][0][i, : len(ids)] = ids
        draws[route][1][i] = score
        draws[route][2][i] = done

    place(0, 0, "CCC", 100)
    place(0, 1, "COC", 90, done=False)
    place(0, 2, "COC", np.nan)
    place(0, 3, "CCO", 3)
    place(0, 4, "OCC", 3)
    place(1, 0, "COC", 3)
    place(2, 0, "CCC", 1)
    assert [p.key for p in w._resolve(vocab, draws, routes)] == list(map(metric_key, ["CCO", "COC", "CCC"]))
    with pytest.raises(ValueError, match="draw shape"):
        w._resolve(vocab, draws[::-1], routes)


def test_native_cap_on_a_longer_list_of_distinct_isomers():
    vocab = w.Vocab.build({"C", "(", ")"})
    formulas = [_formula("C36H74")] * 3
    draws = [(np.zeros((n, 40), np.uint8), np.zeros(n), np.zeros(n, bool)) for n in w._DRAWS]
    literals = ["C" * j + "(C)" + "C" * (35 - j) for j in range(2, 19)]
    for i, s in enumerate(literals):
        draws[0][0][i] = vocab.encode(s)
        draws[0][2][i] = True
    assert [p.key for p in w._resolve(vocab, draws, formulas)] == list(map(metric_key, literals[:16]))
