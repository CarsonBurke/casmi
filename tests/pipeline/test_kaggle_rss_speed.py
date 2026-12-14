from __future__ import annotations

import ast
import importlib.util
import io
import sys
import tokenize
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.core.chem import metric_key
from casmi.core.spectra import AdductVocab
from casmi.models.isophys import analog as iso_analog
from casmi.models.isophys import score as iso_score
from casmi.models.writer.decode import WriterCandidateProvider, make_analog_seed
from casmi.models.writer.model import AnalogWriter, WriterConfig
from casmi.models.writer.vocab import Vocab
from casmi.pipeline.crossfit import analog_engine, c1_gate, c3_online, inference
from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_synth_train_parquet(path: Path) -> None:
    df = pl.DataFrame(
        {
            "inchikey14": [
                "LFQSCWFLJHTTHZ",
                "LFQSCWFLJHTTHZ",
                "XLYOFNOQVPJJNP",
                "OKKJLVBELUTLKV",
                "OKKJLVBELUTLKV",
            ],
            "normalized_smiles": [
                "CCO",
                "CCO",
                "O",
                "CO",
                "CO",
            ],
            "molecular_formula": [
                "C2H6O",
                "C2H6O",
                "H2O",
                "CH4O",
                "CH4O",
            ],
            "adduct": [
                "[M+H]+",
                "[M+H]+",
                "[M-H]-",
                "[M+H]+",
                "[M-H]-",
            ],
            "ionization_mode": [
                "positive",
                "positive",
                "negative",
                "positive",
                "negative",
            ],
            "instrument_type": ["QTOF", "Orbitrap", "QTOF", "QTOF", "QTOF"],
            "precursor_mz": [47.04914, 47.04914, 17.00329, 33.03349, 31.01894],
            "collision_energy_ev": [20.0, 40.0, 20.0, 20.0, 20.0],
            "num_peaks": [3, 3, 2, 3, 2],
            "ms2_mzs": [
                [19.018, 29.038, 45.033],
                [19.018, 29.038, 45.033],
                [12.0, 16.0],
                [15.023, 29.002, 31.018],
                [15.023, 29.002],
            ],
            "ms2_normalized_intensities": [
                [0.2, 0.5, 1.0],
                [0.3, 0.6, 1.0],
                [0.4, 1.0],
                [0.2, 0.5, 1.0],
                [0.5, 1.0],
            ],
        }
    )
    df.write_parquet(path)


def test_analog_index_release_coo_and_lazy_rebuild(tmp_path: Path) -> None:
    train_p = tmp_path / "train.parquet"
    _write_synth_train_parquet(train_p)
    idx = analog_engine.AnalogIndex(train_p, device="cpu", use_own_map=False)
    for pol in (1, -1):
        assert idx.by_pol[pol].coo_frag is not None
        assert idx.by_pol[pol].coo_nl is not None

    q_df = pl.DataFrame(
        {
            "molecule_id": ["q_pos", "q_neg"],
            "adduct": ["[M+H]+", "[M-H]-"],
            "ionization_mode": ["positive", "negative"],
            "precursor_mz": [47.04914, 31.01894],
            "ms2_mzs": [[19.018, 29.038, 45.033], [15.023, 29.002]],
            "ms2_normalized_intensities": [[0.2, 0.5, 1.0], [0.5, 1.0]],
        }
    )
    before = idx.search_batch(q_df, np.zeros(0, dtype=np.int64), hidden_electron_shift=False)
    assert len(before) > 0

    idx.release_coo()
    for pol in (1, -1):
        assert idx.by_pol[pol].coo_frag is None
        assert idx.by_pol[pol].coo_nl is None
        assert len(idx.by_pol[pol].mz) > 0
        assert len(idx.by_pol[pol].inten) > 0

    after = idx.search_batch(q_df, np.zeros(0, dtype=np.int64), hidden_electron_shift=False)
    for pol in (1, -1):
        assert idx.by_pol[pol].coo_frag is not None
        assert idx.by_pol[pol].coo_nl is not None
    assert after == before


def test_c1_library_index_string_interning(tmp_path: Path) -> None:
    train_p = tmp_path / "train.parquet"
    _write_synth_train_parquet(train_p)

    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()
    pl.DataFrame(
        {
            "mol_id": [10, 10, 11],
            "adduct": ["[M+H]+", "[M+H]+", "[M-H]-"],
            "precursor_mz": [47.04914, 47.04914, 31.01894],
            "mode": ["positive", "positive", "negative"],
            "high_res": [True, True, True],
            "mz": [[29.038, 45.033], [29.038, 45.033], [15.023, 29.002]],
            "intensity": [[0.5, 1.0], [0.5, 1.0], [0.5, 1.0]],
        }
    ).write_parquet(ext_dir / "spectra.parquet")
    pl.DataFrame(
        {
            "mol_id": [10, 11],
            "key": ["LFQSCWFLJHTTHZ", "OKKJLVBELUTLKV"],
            "smiles": ["CCO", "CO"],
            "mass": [46.04186, 32.02621],
            "train_ik14s": [["ALTKEY00000001"], ["ALTKEY00000001"]],
        }
    ).write_parquet(ext_dir / "structures.parquet")

    extra_p = tmp_path / "extra_ms2.parquet"
    pl.DataFrame(
        {
            "normalized_smiles": ["CCO", "CCO"],
            "metric_key": ["LFQSCWFLJHTTHZ", "LFQSCWFLJHTTHZ"],
            "inchikey14": ["ALTKEY00000002", "ALTKEY00000002"],
            "precursor_mz": [47.04914, 47.04914],
            "mass": [46.04186, 46.04186],
            "adduct": ["[M+H]+", "[M+H]+"],
            "ionization_mode": ["positive", "positive"],
            "ms2_mzs": [[29.038, 45.033], [29.038, 45.033]],
            "ms2_normalized_intensities": [[0.5, 1.0], [0.5, 1.0]],
        }
    ).write_parquet(extra_p)

    lib = c1_gate.LibraryIndex(train_p, ext_lib_dir=ext_dir, extra_ms2_parquets=[extra_p])
    assert lib.n == 10
    assert lib.ik14[0] is lib.ik14[1]
    assert lib.ik14[0] is lib.ik14[5]
    assert lib.ik14[5] is lib.key[5]
    assert lib.ik14[0] is lib.ik14[8]
    assert lib.smiles[0] is lib.smiles[1]
    assert lib.smiles[0] is lib.smiles[5]
    assert lib.smiles[0] is lib.smiles[8]
    assert lib.adduct[0] is lib.adduct[1]
    assert lib.adduct[0] is lib.adduct[5]
    assert lib.adduct[0] is lib.adduct[8]
    for s in (*lib.ik14, *lib.key, *lib.smiles, *lib.adduct):
        assert s is sys.intern(s)
    assert lib.alt_ik14s[5][0] is lib.alt_ik14s[7][0]
    assert lib.alt_ik14s[8][0] is lib.alt_ik14s[9][0]

    hits = lib.indices_for_keys({"LFQSCWFLJHTTHZ"})
    assert hits.tolist() == [0, 1, 5, 6, 8, 9]
    assert lib.row_matches_keys(5, {"ALTKEY00000001"})
    assert lib.row_matches_keys(8, {"ALTKEY00000002"})


def _eager_writer_analog_lookup_ref(analog_index: object, writer_adduct_vocab: AdductVocab):
    from casmi.models.writer import annotate as writer_ann

    by_pol = getattr(analog_index, "by_pol", None)
    ad_carrier = writer_ann.adduct_carrier_table(writer_adduct_vocab.names)
    ad_index = writer_adduct_vocab.index
    ref_smiles: dict[str, str] = getattr(analog_index, "ref_smiles", {})
    best_by_key_pol: dict[tuple[str, bool], tuple[int, dict]] = {}
    best_any: dict[str, tuple[int, dict]] = {}
    for pol, pidx in by_pol.items():
        for j in range(len(pidx.keys)):
            rk = str(pidx.keys[j])
            ik = str(pidx.ik14s[j])
            smi = ref_smiles.get(rk) or ref_smiles.get(ik, "")
            if not smi:
                continue
            a, b = int(pidx.off[j]), int(pidx.off[j + 1])
            n_pk = b - a
            if n_pk <= 0:
                continue
            add_raw = str(pidx.adducts[j] or "")
            add_norm = inference.normalize_adduct_alias(add_raw) or add_raw
            if add_norm in ad_index:
                add = add_norm
                carrier = int(ad_carrier[ad_index[add_norm]])
            elif add_raw in ad_index:
                add = add_raw
                carrier = int(ad_carrier[ad_index[add_raw]])
            else:
                add = add_norm
                carrier = int(writer_ann.carrier_of_adduct(add_norm)) if add_norm else -1
            is_neg = inference._is_neg_pol(pol, add)
            prev_pol = best_by_key_pol.get((rk, is_neg))
            prev_any = best_any.get(rk)
            need_pol = prev_pol is None or n_pk > prev_pol[0]
            need_any = prev_any is None or n_pk > prev_any[0]
            need_ik_pol = bool(ik and ik != rk and (ik, is_neg) not in best_by_key_pol)
            need_ik_any = bool(ik and ik != rk and ik not in best_any)
            if need_pol or need_any or need_ik_pol or need_ik_any:
                mz_a = np.asarray(pidx.mz[a:b], dtype=np.float32)
                in_a = np.asarray(pidx.inten[a:b], dtype=np.float32)
                mx = float(in_a.max()) if len(in_a) else 0.0
                w_a = np.sqrt(np.maximum(in_a, 0.0) / max(mx, 1e-12)).astype(np.float32)
                rec = {"smiles": smi, "mz": mz_a, "w": w_a, "adduct": add, "carrier": carrier, "is_neg": is_neg}
                if need_pol:
                    best_by_key_pol[(rk, is_neg)] = (n_pk, rec)
                if need_ik_pol:
                    best_by_key_pol[(ik, is_neg)] = (n_pk, rec)
                if need_any:
                    best_any[rk] = (n_pk, rec)
                if need_ik_any:
                    best_any[ik] = (n_pk, rec)
    lookup_pol = {k: v[1] for k, v in best_by_key_pol.items()}
    lookup_any = {k: v[1] for k, v in best_any.items()}

    def _lookup(key_or_smi: str, is_neg: bool | None = None) -> dict | None:
        if is_neg is not None:
            got = lookup_pol.get((key_or_smi, bool(is_neg)))
            if got is None:
                got = lookup_pol.get((key_or_smi, not bool(is_neg)))
            return dict(got) if got is not None else None
        got = lookup_any.get(key_or_smi)
        return dict(got) if got is not None else None

    return _lookup


def test_lazy_writer_analog_lookup_parity_and_copy_safety() -> None:
    pidx_pos = SimpleNamespace(
        keys=np.asarray(["K1", "K1", "K2", "K_EMPTY", "K_NOSMI"], dtype=object),
        ik14s=np.asarray(["IK1", "IK1_ALT", "K2", "K_EMPTY", "K_NOSMI"], dtype=object),
        adducts=np.asarray(["[M+H]+", "[M+Na]+", "[M+H]+", "[M+H]+", "[M+H]+"], dtype=object),
        off=np.asarray([0, 2, 5, 7, 7, 9], dtype=np.int64),
        mz=np.asarray([50.0, 60.0, 51.0, 61.0, 71.0, 80.0, 90.0, 100.0, 110.0], dtype=np.float32),
        inten=np.asarray([0.25, 1.0, 0.1, 0.4, 0.9, 0.5, 1.0, 0.5, 1.0], dtype=np.float32),
    )
    pidx_neg = SimpleNamespace(
        keys=np.asarray(["K1", "K3"], dtype=object),
        ik14s=np.asarray(["IK1_NEG", "K3"], dtype=object),
        adducts=np.asarray(["[M-H]-", "[M+Cl]-"], dtype=object),
        off=np.asarray([0, 4, 6], dtype=np.int64),
        mz=np.asarray([40.0, 45.0, 55.0, 65.0, 70.0, 85.0], dtype=np.float32),
        inten=np.asarray([0.1, 0.2, 0.5, 1.0, 0.25, 1.0], dtype=np.float32),
    )
    an_idx = SimpleNamespace(
        by_pol={1: pidx_pos, -1: pidx_neg},
        ref_smiles={"K1": "CCO", "K2": "CCC", "K3": "CC(=O)O", "K_EMPTY": "CO"},
    )
    ad_vocab = AdductVocab(["[M+H]+", "[M-H]-", "[M+Na]+"])

    lazy_fn = inference._build_writer_analog_lookup(an_idx, ad_vocab)
    eager_fn = _eager_writer_analog_lookup_ref(an_idx, ad_vocab)
    assert lazy_fn is not None

    closure_dicts = [c.cell_contents for c in (lazy_fn.__closure__ or ()) if isinstance(c.cell_contents, dict)]
    for d in closure_dicts:
        for v in d.values():
            assert not isinstance(v, dict)

    for key in ("K1", "IK1", "IK1_ALT", "IK1_NEG", "K2", "K3", "K_EMPTY", "K_NOSMI", "MISSING"):
        for is_neg in (None, False, True):
            got = lazy_fn(key, is_neg)
            ref = eager_fn(key, is_neg)
            if ref is None:
                assert got is None
            else:
                assert got is not None
                assert set(got.keys()) == set(ref.keys())
                assert got["smiles"] == ref["smiles"]
                assert got["adduct"] == ref["adduct"]
                assert got["carrier"] == ref["carrier"]
                assert got["is_neg"] == ref["is_neg"]
                assert np.array_equal(got["mz"], ref["mz"])
                assert np.array_equal(got["w"], ref["w"])

    first = lazy_fn("K1", False)
    assert first is not None
    orig_mz0 = float(first["mz"][0])
    orig_w0 = float(first["w"][0])
    first["mz"][0] = -999.0
    first["w"][0] = -999.0
    first["smiles"] = "MUTATED"
    second = lazy_fn("K1", False)
    assert second is not None
    assert float(second["mz"][0]) == orig_mz0
    assert float(second["w"][0]) == orig_w0
    assert second["smiles"] == "CCO"
    assert float(pidx_pos.mz[2]) == orig_mz0


def test_writer_cuda_graph_fallback_wrapper() -> None:
    calls: list[bool] = []
    cleared = [0]

    class _FakeProvider:
        def __init__(self) -> None:
            self.use_cuda_graph = True

        def clear_workspaces(self) -> None:
            cleared[0] += 1

    prov = _FakeProvider()

    def _flaky_extra(bag_ctx: dict, seeds_ctx: dict) -> list[dict]:
        del bag_ctx, seeds_ctx
        calls.append(prov.use_cuda_graph)
        if prov.use_cuda_graph:
            raise RuntimeError("operation not permitted when stream is capturing")
        assert sys.exc_info()[1] is None
        return [{"smiles": "CCO", "route": "c3_writer"}]

    _flaky_extra.clear_workspaces = prov.clear_workspaces
    wrapped = inference._wrap_writer_cuda_graph_fallback(_flaky_extra, prov, torch.device("cpu"))
    assert hasattr(wrapped, "clear_workspaces")

    res = wrapped({}, {})
    assert res == [{"smiles": "CCO", "route": "c3_writer"}]
    assert calls == [True, False]
    assert prov.use_cuda_graph is False
    assert cleared[0] == 1

    def _non_graph_fail(bag_ctx: dict, seeds_ctx: dict) -> list[dict]:
        del bag_ctx, seeds_ctx
        raise RuntimeError("unrelated numeric failure")

    prov2 = _FakeProvider()
    wrapped2 = inference._wrap_writer_cuda_graph_fallback(_non_graph_fail, prov2, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="unrelated numeric failure"):
        wrapped2({}, {})
    assert prov2.use_cuda_graph is True


@pytest.mark.gpu
def test_writer_cuda_graph_gpu_stage_and_fp_cond_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda")
    vocab = Vocab(("<pad>", "<bos>", "<eos>", "C", "O", "N", "(", ")", "1", "="))
    ad = AdductVocab(["[M+H]+", "[M-H]-"])
    cfg = WriterConfig(
        vocab=len(vocab),
        pad=vocab.pad,
        adducts=len(ad),
        d=64,
        heads=4,
        enc_layers=2,
        dec_layers=2,
        ffn_mult=2,
        max_len=24,
        spectra=2,
        peaks=16,
        alts=2,
        d_alt=16,
        mass_bands=8,
        context=2,
        context_v2=True,
        fp_cond=True,
        fp_bits=64,
        fp_tokens=4,
    )
    torch.manual_seed(0)
    model = AnalogWriter(cfg, vocab).to(dev).eval()
    scans = [{"adduct": "[M+H]+", "precursor_mz": 75.044, "ce": [20.0], "mz": [45.033, 57.033], "intensity": [0.5, 1.0]}]
    seed = make_analog_seed("CCO", np.array([45.033], np.float32), np.array([1.0], np.float32), sim=0.8, carrier=0)
    assert seed is not None
    fp = np.linspace(0.1, 0.9, 64, dtype=np.float32)

    p_eager = WriterCandidateProvider(
        model, vocab, ad, preset="fp_balanced", total_draws=32, width=8, use_compile=False, use_cuda_graph=False, seed=42
    )
    p_graph = WriterCandidateProvider(
        model, vocab, ad, preset="fp_balanced", total_draws=32, width=8, use_compile=False, use_cuda_graph=True, seed=42
    )
    try:
        out_e1 = p_eager.generate_for_query(scans, ["C3H8O", "C2H6O"], spectral_analogs=[seed], query_fp_probs=fp)
        out_g1 = p_graph.generate_for_query(scans, ["C3H8O", "C2H6O"], spectral_analogs=[seed], query_fp_probs=fp)
        assert out_g1 == out_e1

        p_graph.clear_workspaces()
        model.to("cpu")
        torch.cuda.empty_cache()
        model.to(dev)

        out_g2 = p_graph.generate_for_query(scans, ["C3H8O"], spectral_analogs=[seed], query_fp_probs=fp)
        out_e2 = p_eager.generate_for_query(scans, ["C3H8O"], spectral_analogs=[seed], query_fp_probs=fp)
        assert out_g2 == out_e2

        out_g3 = p_graph.generate_for_query(scans, ["C3H8O", "C2H6O"], spectral_analogs=[], query_fp_probs=fp)
        out_e3 = p_eager.generate_for_query(scans, ["C3H8O", "C2H6O"], spectral_analogs=[], query_fp_probs=fp)
        assert out_g3 == out_e3
    finally:
        p_eager.clear_workspaces()
        p_graph.clear_workspaces()


def test_isophys_cand_keys_map_passthrough_and_gpu_tables_reuse(monkeypatch) -> None:
    gpu_calls = [0]
    fake_tbls = {"ref_mz": torch.zeros((1, 1), dtype=torch.float32)}

    class _FakeAnalogIdx:
        def to_gpu_tables(self, device: torch.device) -> dict[str, torch.Tensor]:
            del device
            gpu_calls[0] += 1
            return fake_tbls

    fake_idx = _FakeAnalogIdx()

    def _fake_retrieve(analog_index, uniq, pol, k, device, cand_fps=None):
        del analog_index, pol, device, cand_fps
        n = len(uniq)
        return np.zeros((n, k), dtype=np.int32), np.zeros((n, k), dtype=np.float32)

    monkeypatch.setattr(iso_score, "retrieve_analogs_for_smiles", _fake_retrieve)

    smis = ["CCO", "CCC", "CC(=O)O"]
    cand_map = {s: str(metric_key(s)) for s in smis}

    ref_lookup, _ = iso_score._prepare_eval_analog_lookup(fake_idx, [smis], torch.device("cpu"))
    assert ref_lookup is not None
    assert gpu_calls[0] == 1

    resolve_calls: list[list[str]] = []
    orig_resolve = iso_score._resolve_analog_mks

    def _spy_resolve(uniq: list[str]) -> list[str]:
        resolve_calls.append(list(uniq))
        return orig_resolve(uniq)

    monkeypatch.setattr(iso_score, "_resolve_analog_mks", _spy_resolve)

    fast_lookup, fast_tbls = iso_score._prepare_eval_analog_lookup(
        fake_idx,
        [smis],
        torch.device("cpu"),
        cand_keys_map=cand_map,
        analog_gpu_tables=fake_tbls,
    )
    assert fast_lookup is not None
    assert resolve_calls == []
    assert gpu_calls[0] == 1
    assert fast_tbls is fake_tbls
    for s in smis:
        assert fast_lookup[s][4] == ref_lookup[s][4]
        assert fast_lookup[s][4] == int(iso_analog.hash_ik14_bytes(cand_map[s].encode("ascii")))

    partial_map = {"CCO": cand_map["CCO"], "CCC": ""}
    part_lookup, _ = iso_score._prepare_eval_analog_lookup(
        fake_idx,
        [smis],
        torch.device("cpu"),
        cand_keys_map=partial_map,
        analog_gpu_tables=fake_tbls,
    )
    assert part_lookup is not None
    assert resolve_calls == [["CCC", "CC(=O)O"]]
    for s in smis:
        assert part_lookup[s][4] == ref_lookup[s][4]


def test_c3_online_resolver_reuse_batch_size_and_stage_gpu_cleanup(monkeypatch) -> None:
    gpu_uploads = [0]
    seen_resolvers: list[object] = []
    seen_tbls: list[object] = []
    seen_key_maps: list[dict[str, str] | None] = []

    class _FakeIsoAn:
        def to_gpu_tables(self, device: torch.device) -> dict[str, torch.Tensor]:
            del device
            gpu_uploads[0] += 1
            return {"tag": torch.tensor([gpu_uploads[0]])}

    class _FakeIsoModel:
        def __init__(self) -> None:
            self.cfg = SimpleNamespace(bilat_analog=True, pre_denoise_abc_iso=False)
            self.moved: list[str] = []

        def to(self, dev):
            self.moved.append(str(dev))
            return self

    class _FakeResolver:
        def __init__(self, *, heavy_3cut: bool = True, workers: int | None = None, use_cache: bool = True, max_mem: int = 8192):
            del heavy_3cut, workers, use_cache, max_mem
            self._mem = {"cached_smi": "rec"}

    def _fake_score_raw(
        model,
        bag_raw_scans_list,
        cand_smiles_list,
        device,
        *,
        resolver=None,
        use_cache=False,
        workers=None,
        pair_budget=800_000,
        use_bilateral=True,
        tta_ppm_grid=(0.0,),
        tta_ce_grid=(0.0,),
        deadline_margin_s=120.0,
        analog_index=None,
        excl_ik14_hashes=None,
        per_bag_excl_ik14_hashes=None,
        cand_keys_map=None,
        analog_gpu_tables=None,
    ):
        del (
            model,
            bag_raw_scans_list,
            device,
            use_cache,
            workers,
            pair_budget,
            use_bilateral,
            tta_ppm_grid,
            tta_ce_grid,
            deadline_margin_s,
            analog_index,
            excl_ik14_hashes,
            per_bag_excl_ik14_hashes,
        )
        seen_resolvers.append(resolver)
        seen_tbls.append(analog_gpu_tables)
        seen_key_maps.append(cand_keys_map)
        out = []
        for sl in cand_smiles_list:
            k = len(sl)
            out.append(
                {
                    "score": np.full(k, 1.5, dtype=np.float32),
                    "ll_gen": np.full(k, 0.5, dtype=np.float32),
                    "valid": np.ones(k, dtype=np.bool_),
                }
            )
        return out

    fake_iso_mod = SimpleNamespace(
        SmilesRecordResolver=_FakeResolver,
        score_raw_bags_candidates=_fake_score_raw,
        score_raw_bags_candidates_ensemble=_fake_score_raw,
    )
    orig_import = c3_online.importlib.import_module

    def _patched_import(name: str, *args, **kwargs):
        if name == "casmi.models.isophys.score":
            return fake_iso_mod
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(c3_online.importlib, "import_module", _patched_import)

    assets = SimpleNamespace(
        device=torch.device("cpu"),
        isophys_model=_FakeIsoModel(),
        isophys_analog_index=_FakeIsoAn(),
        bag_model=None,
        analog_index=None,
        cat=None,
        store_smi=None,
    )
    eng_default = c3_online.OnlineC3Engine(assets, use_pubchem=False, use_coco=False)
    assert eng_default.batch_size == 256

    def _extra_fn(bag_ctx: dict, seeds_ctx: dict) -> list[dict]:
        del bag_ctx, seeds_ctx
        return [{"smiles": "CCO", "route": "c3_writer"}]

    eng = c3_online.OnlineC3Engine(
        assets,
        use_pubchem=False,
        use_coco=False,
        batch_size=2,
        workers=1,
        extra_candidates_fn=_extra_fn,
    )
    mids = ["m0", "m1", "m2", "m3"]
    q_scans = {m: [{"adduct": "[M+H]+", "precursor_mz": 47.049, "mz": [29.038], "intensity": [1.0]}] for m in mids}
    q_mass = {m: 46.04186 for m in mids}
    top_smis = {m: ["CCC"] for m in mids}
    cat_smi_to_key = {"CCC": str(metric_key("CCC"))}

    out_nostage, _ = eng.generate_and_score(
        mids,
        q_scans,
        q_mass,
        cat_top_smis_by_mid=top_smis,
        cat_smi_to_key=cat_smi_to_key,
        stage_gpu=False,
        strict=True,
    )
    assert len(out_nostage) == 4
    assert len(seen_resolvers) == 2
    assert seen_resolvers[0] is seen_resolvers[1]
    assert seen_resolvers[0]._mem == {}
    assert gpu_uploads[0] == 1
    assert seen_tbls[0] is seen_tbls[1] and seen_tbls[0] is not None
    assert seen_key_maps[0] is not None
    assert "CCO" in seen_key_maps[0]
    assert seen_key_maps[0]["CCC"] == cat_smi_to_key["CCC"]

    gpu_uploads[0] = 0
    seen_resolvers.clear()
    seen_tbls.clear()
    seen_key_maps.clear()

    out_stage, _ = eng.generate_and_score(
        mids,
        q_scans,
        q_mass,
        cat_top_smis_by_mid=top_smis,
        cat_smi_to_key=cat_smi_to_key,
        stage_gpu=True,
        strict=True,
    )
    assert len(out_stage) == 4
    assert len(seen_resolvers) == 2
    assert seen_resolvers[0] is seen_resolvers[1]
    assert seen_resolvers[0]._mem == {}
    assert gpu_uploads[0] == 0
    assert seen_tbls == [None, None]


def test_submit_per_shard_triton_and_inductor_cache_dirs(tmp_path: Path) -> None:
    submit = _load_module("casmi_submit_mod", REPO_ROOT / "kaggle/submit.py")
    work = tmp_path / "work"
    base_env = {"PATH": "/usr/bin"}

    env0 = submit._apply_shard_env(base_env, n_shards=2, work_dir=work, shard_idx=0)
    env1 = submit._apply_shard_env(base_env, n_shards=2, work_dir=work, shard_idx=1)
    env_smoke = submit._apply_shard_env(base_env, n_shards=1, work_dir=work, shard_idx=None)
    env_none = submit._apply_shard_env(base_env, n_shards=2)

    assert env0["TRITON_CACHE_DIR"] == str(work / "triton_cache_0")
    assert env1["TRITON_CACHE_DIR"] == str(work / "triton_cache_1")
    assert env_smoke["TRITON_CACHE_DIR"] == str(work / "triton_cache_smoke")
    assert env0["TORCHINDUCTOR_CACHE_DIR"] == str(work / "inductor_cache_0")
    assert env1["TORCHINDUCTOR_CACHE_DIR"] == str(work / "inductor_cache_1")
    assert env_smoke["TORCHINDUCTOR_CACHE_DIR"] == str(work / "inductor_cache_smoke")
    assert env0["TRITON_CACHE_DIR"] != env1["TRITON_CACHE_DIR"]
    assert env0["TORCHINDUCTOR_CACHE_DIR"] != env1["TORCHINDUCTOR_CACHE_DIR"]
    assert (work / "triton_cache_0").is_dir()
    assert (work / "triton_cache_1").is_dir()
    assert (work / "triton_cache_smoke").is_dir()
    assert (work / "inductor_cache_0").is_dir()
    assert (work / "inductor_cache_1").is_dir()
    assert (work / "inductor_cache_smoke").is_dir()
    assert "TRITON_CACHE_DIR" not in env_none
    assert "TORCHINDUCTOR_CACHE_DIR" not in env_none

    submit._clean_stale_shards(work)
    for dname in (
        "numba_cache_0",
        "numba_cache_1",
        "numba_cache_smoke",
        "triton_cache_0",
        "triton_cache_1",
        "triton_cache_smoke",
        "inductor_cache_0",
        "inductor_cache_1",
        "inductor_cache_smoke",
    ):
        assert not (work / dname).exists()


def test_stage_release_strip_preserves_writer_use_synth(tmp_path: Path) -> None:
    stage = _load_module("casmi_stage_release_mod", REPO_ROOT / "scripts/kaggle/stage_release.py")

    w_true_src = tmp_path / "w_true.pt"
    w_true_dst = tmp_path / "w_true_strip.pt"
    torch.save(
        {
            "schema": "c3_writer_v2",
            "model": {"w": torch.tensor([1.0])},
            "ema_model": {"w": torch.tensor([2.0])},
            "opts": [{"step": 1}],
            "recipe": {"use_synth": True, "lr": 1e-4, "epochs": 10},
        },
        w_true_src,
    )
    stage._strip_checkpoint_file(w_true_src, w_true_dst, "writer", REPO_ROOT)
    got_true = torch.load(w_true_dst, map_location="cpu", weights_only=False)
    assert torch.equal(got_true["model"]["w"], torch.tensor([2.0]))
    assert got_true["recipe"] == {"use_synth": True}
    assert "ema_model" not in got_true and "opts" not in got_true

    w_false_src = tmp_path / "w_false.pt"
    w_false_dst = tmp_path / "w_false_strip.pt"
    torch.save(
        {
            "schema": "c3_writer_v1",
            "model": {"w": torch.tensor([1.0])},
            "recipe": {"use_synth": 0, "lr": 3e-4},
        },
        w_false_src,
    )
    stage._strip_checkpoint_file(w_false_src, w_false_dst, "writer", REPO_ROOT)
    got_false = torch.load(w_false_dst, map_location="cpu", weights_only=False)
    assert got_false["recipe"] == {"use_synth": False}

    w_nosynth_src = tmp_path / "w_nosynth.pt"
    w_nosynth_dst = tmp_path / "w_nosynth_strip.pt"
    torch.save(
        {
            "schema": "c3_writer_v1",
            "model": {"w": torch.tensor([1.0])},
            "recipe": {"lr": 3e-4},
        },
        w_nosynth_src,
    )
    stage._strip_checkpoint_file(w_nosynth_src, w_nosynth_dst, "writer", REPO_ROOT)
    got_nosynth = torch.load(w_nosynth_dst, map_location="cpu", weights_only=False)
    assert "recipe" not in got_nosynth

    iso_src = tmp_path / "iso.pt"
    iso_dst = tmp_path / "iso_strip.pt"
    torch.save(
        {
            "model": {"w": torch.tensor([1.0])},
            "ema": {"w": torch.tensor([3.0])},
            "recipe": {"use_synth": True},
        },
        iso_src,
    )
    stage._strip_checkpoint_file(iso_src, iso_dst, "iso", REPO_ROOT)
    got_iso = torch.load(iso_dst, map_location="cpu", weights_only=False)
    assert "recipe" not in got_iso


def test_predict_dataframe_transient_release_flag(tmp_path: Path) -> None:
    train_p = tmp_path / "train.parquet"
    _write_synth_train_parquet(train_p)
    an_idx = analog_engine.AnalogIndex(train_p, device="cpu", use_own_map=False)

    class _EmptyCat:
        n = 0
        x = 0
        ident = np.zeros(0, dtype=np.int64)
        ext_ok = np.zeros(0, dtype=np.bool_)

        def window(self, mass, ppm):
            del mass, ppm
            z = np.zeros(1, dtype=np.int64)
            return z, z, z, z

    class _FakeCFModel(torch.nn.Module):
        def query(self, spectra, scans_t, mass_t, dom_t):
            del spectra, scans_t, mass_t, dom_t
            return torch.zeros((1, 4)), None, None

    q_df = pl.DataFrame(
        {
            "molecule_id": ["q1"],
            "adduct": ["[M+H]+"],
            "ionization_mode": ["positive"],
            "instrument_type": ["QTOF"],
            "precursor_mz": [47.04914],
            "collision_energy_ev": [20.0],
            "ms2_mzs": [[19.018, 29.038, 45.033]],
            "ms2_normalized_intensities": [[0.2, 0.5, 1.0]],
        }
    )
    cfg = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=False,
        use_c1_gate=False,
        use_analog=True,
        use_c3=False,
        c3_mode="off",
        hidden_electron_shift="false",
    )
    assets = inference.InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=_EmptyCat(),
        store_smi=None,
        ext_smi=[],
        crossfit_model=_FakeCFModel(),
        adduct_vocab={"[M+H]+": 0},
        analog_index=an_idx,
    )

    inference.predict_dataframe(q_df, assets, cfg, mask=inference.ReferenceMask(), strict=True)
    assert an_idx.by_pol[1].coo_frag is not None
    assert an_idx.by_pol[-1].coo_frag is not None

    inference.predict_dataframe(q_df, assets, cfg, mask=None, release_transient_assets=False, strict=True)
    assert an_idx.by_pol[1].coo_frag is not None

    inference.predict_dataframe(q_df, assets, cfg, mask=None, strict=True)
    assert an_idx.by_pol[1].coo_frag is None
    assert an_idx.by_pol[-1].coo_frag is None


def test_edited_files_zero_comments_zero_docstrings_and_no_metrickeys() -> None:
    edited = (
        "src/casmi/pipeline/crossfit/inference.py",
        "src/casmi/pipeline/crossfit/c1_gate.py",
        "src/casmi/pipeline/crossfit/analog_engine.py",
        "src/casmi/pipeline/crossfit/c3_online.py",
        "src/casmi/models/isophys/score.py",
        "src/casmi/models/writer/grammar.py",
        "kaggle/submit.py",
        "scripts/kaggle/stage_release.py",
        "tests/pipeline/test_kaggle_rss_speed.py",
    )
    serving_files = {
        "src/casmi/pipeline/crossfit/inference.py",
        "src/casmi/pipeline/crossfit/c1_gate.py",
        "src/casmi/pipeline/crossfit/analog_engine.py",
        "src/casmi/pipeline/crossfit/c3_online.py",
        "src/casmi/models/isophys/score.py",
        "src/casmi/models/writer/grammar.py",
        "kaggle/submit.py",
        "scripts/kaggle/stage_release.py",
    }
    for rel in edited:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        comments = [t for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type == tokenize.COMMENT]
        assert comments == [], f"comments found in {rel}: {comments[:3]}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node, clean=False) is None, f"docstring found in {rel}:{node.lineno}"
        if rel in serving_files:
            assert "MetricKeys(" not in src, f"MetricKeys() call found in serving file {rel}"
