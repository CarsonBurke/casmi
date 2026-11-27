"""Strictly NON-ORACLE 4-stage evaluation of `CoreDecorator` (`analog_v5_edit`) on `z_np` (n=204) & `np500` (n=500).

Clean CPU/GPU separation (ZERO RDKit inside GPU leases -> >=85% GPU busy, <2m total GPU!):
  - `--stage prep`    (CPU, ~15s): extract strictly non-oracle top-8 cores per query from `16+16` donors (`clean_lib`
                      top-16 + non-truth DB top-16, asserting 0 truth keys), precompute `core_graph_arrays`, save
                      `<panel>_cores.npz`.
  - `--stage decode`  (GPU, ~60-90s, 8G VRAM): batched resident-bf16 `CoreDecorator.sample_batch` (`q_batch=32`,
                      `64` draws/core = 512 draws/query), save `<panel>_draws.npz`.
  - `--stage canon`   (CPU, ~20s): deduplicate identical `(core_smi, edit_bytes)` BEFORE RDKit, reconstruct via
                      `apply_edit_program`, enforce exact formula (including H!) & connected graph, compute
                      `metric_key`, save `<panel>_cands.parquet` & print exact reach + miss-rescue counts!
  - `--stage rescore` (GPU, ~25s, 5G VRAM): core-size-agnostic canonical rescoring via `analog_v4_24k` (`slot_kind=0`,
                      `rescorer.read`), merge with DB decoys & `c3_portfolio_v4_24k`, report exact standalone & union
                      reach + canonical C3 MRR@25 (canon & PMI).

For a sealed Hop-2 core pack, pass --query-roster to evidence (CPU), decode (GPU), then canon (CPU).
These stages use the core pack's formula prompts and measured scan roster and emit unlabelled candidates.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt  # noqa: E402
from casmi.aligned.analog_store import AnalogStore, adduct_carrier_table  # noqa: E402
from casmi.aligned.core_edit import (  # noqa: E402
    MAX_CORE_ATOMS,
    DecVocab,
    apply_edit_program,
    core_graph_arrays,
    extract_non_oracle_cores,
    extract_two_tier_cores,
    mol_element_counts,
)
from casmi.aligned.decorator import CoreDecorator, DecoratorConfig  # noqa: E402
from casmi.aligned.pack import PEAKS, PEAKS_LOSSLESS, WriterPack  # noqa: E402
from casmi.aligned.score import CANDS, Candidates  # noqa: E402
from casmi.aligned.wdata import fill_analog_slots, hypothesis_rows  # noqa: E402
from casmi.aligned.writer import (  # noqa: E402
    N_ELEMENTS,
    Writer,
    c_feat_dim,
    config_of,
    context_len,
    evidence_fields,
)
from casmi.chem import ELEMENT_MASSES, ELEMENTS, hill, metric_key  # noqa: E402
from casmi.compile_cache import grant  # noqa: E402
from casmi.denovo.tokens import Vocab  # noqa: E402
from casmi.device import cuda_autocast, inference_autocast_dtype  # noqa: E402
from casmi.omni.startup import file_identity  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from scripts.aligned.stage1_guided_decode import (  # noqa: E402
    NP500_SPECTRA,
    _external_acquired,
    _load_analog_list,
    _load_clean_z,
    _load_np500,
)

DEFAULT_PACK = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_ANALOG = ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean"
DEFAULT_CKPT = ROOT / "data/tmp/writer_analog_20261124/runs/core_decorator_v1/best.pt"
DEFAULT_RESCORER = ROOT / "data/tmp/writer_analog_20261124/runs/analog_v4_24k/best.pt"
DEFAULT_OUT = ROOT / "data/tmp/writer_analog_20261124/eval/core_decorator_v1"

PANEL_CFG = {
    "z_np": {
        "analog_panel": "clean_z",
        "db_parquet": ROOT / "data/tmp/writer_analog_20261124/eval/analog_v4_24k/analog_mixed/clean_z.parquet",
        "e2e_parquet": None,
        "cands": CANDS["holdout"],
        "baseline_port": ROOT / "data/tmp/writer_analog_20261124/c3_portfolio_v4_24k/portfolio/clean_z_w0p00_canon.parquet",
    },
    "np500": {
        "analog_panel": "np500",
        "db_parquet": ROOT / "data/tmp/writer_analog_20261124/eval/analog_v4_24k/analog_mixed/np500_db.parquet",
        "e2e_parquet": ROOT / "data/tmp/gemini_20261125/e2e_v5/np500-table-k64.parquet",
        "cands": ROOT / "data/tmp/writer_lossless_20261123/cands/np500_db",
        "baseline_port": ROOT / "data/tmp/writer_analog_20261124/c3_portfolio_v4_24k/portfolio/np500_w0p00_canon.parquet",
    },
    "w1_pa": {
        "analog_panel": "eval",
        "db_parquet": ROOT / "data/tmp/lead_ideas_20261126/frontier_w1_rows.parquet",
        "e2e_parquet": None,
        "cands": CANDS["w1_all"],
        "baseline_port": ROOT / "data/tmp/writer_analog_20261124/w1_c3_rescue_v4_24k/blind_top3_top48.parquet",
    },
}


def _mol_smiles(pack: WriterPack, mol_idx: int) -> str:
    sp = int(pack.m_sp[mol_idx])
    a, b = int(pack.sp_off[sp]), int(pack.sp_off[sp + 1])
    toks = pack.vocab.tokens
    return "".join(toks[int(t)] for t in pack.sp_tok[a + 1 : b - 1])


def _load_w1_pa(pack: WriterPack, max_spectra: int = 9):
    """Load all 531 W1 strict parent-absent misses with strictly BLIND top-1 formula (zero truth-formula peeking!)."""
    from casmi.e2s.evaluate import SPLIT_QUERIES
    from casmi.inverse.annotate import formula_counts
    from casmi.queries import read_queries
    from scripts.aligned.w1_c3_rescue import DEFAULT_EB_W1, DEFAULT_FR_W1, _select_w1_cohort

    cohort_df, _ = _select_w1_cohort(DEFAULT_EB_W1, DEFAULT_FR_W1, n_ctrl=0, seed=0)
    pa = cohort_df.filter(pl.col("cohort") == "parent_absent").sort("qid")
    qids = pa["qid"].to_numpy().astype(np.int64)
    # Strictly BLIND top-1 formula from K128 full_analog_mixed (fallback CH4 if empty)
    f_strs = [str(f) if f else "CH4" for f in pa["blind_f1"].to_list()]
    formulas = formula_counts(f_strs).astype(np.int16)

    ev = pack.queries.filter(set="eval")
    mol_id_map = dict(read_queries(SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
    by_mol_sp = {int(m): np.asarray(rows, np.int64)[:max_spectra] for m, rows in ev.select("mol_id", "spectra").iter_rows()}
    by_mol_pq = {int(m): int(pq) for m, pq in ev.select("mol_id", "qid").iter_rows()}
    spectra = [by_mol_sp[int(mol_id_map[int(q)])] for q in qids.tolist()]
    pack_qids = np.array([by_mol_pq[int(mol_id_map[int(q)])] for q in qids.tolist()], dtype=np.int64)
    meta = pa.select("qid", pl.col("truth_key").alias("key")).with_columns(pack_qid=pl.Series(pack_qids))
    return pack, qids, formulas, spectra, meta


def _load_panel(panel: str, pack: WriterPack, max_spectra: int = 9):
    if panel == "z_np":
        qids, formulas, spectra, meta = _load_clean_z(pack, max_spectra)
        keep = (meta["pool"] == "z_np").to_numpy()
        qids = qids[keep]
        formulas = formulas[keep]
        spectra = [s for s, k in zip(spectra, keep.tolist(), strict=True) if k]
        meta = meta.filter(pl.col("pool") == "z_np")
        return pack, qids, formulas, spectra, meta
    if panel == "w1_pa":
        return _load_w1_pa(pack, max_spectra)
    return _load_np500(pack.vocab, PEAKS_LOSSLESS, max_spectra)


def _worker_prep_cores(task: tuple[list[tuple[int, list[tuple[int, str]], np.ndarray]], int, float, bool, bool]):
    items, max_cores, min_frac, deep_strip, two_tier = task
    out = []
    for qi, donors, f_q in items:
        if two_tier:
            cores = extract_two_tier_cores(donors, f_q, max_cores=max_cores, close_frac=0.40, deep_frac=min_frac)
        else:
            cores = extract_non_oracle_cores(donors, f_q, max_cores=max_cores, min_frac=min_frac, deep_strip=deep_strip)
        for csmi, cmol, votes, best_r in cores:
            g = core_graph_arrays(cmol, MAX_CORE_ATOMS)
            out.append((qi, csmi, g["atom_z"], g["atom_feat"], g["adj"], g["core_formula"], votes, best_r))
    return out


def stage_prep(args: argparse.Namespace) -> None:
    pack = WriterPack(args.pack)
    an_store = AnalogStore(args.analog_store)
    m_keys = pack.molecules["key"].to_list()
    toks = pack.vocab.tokens
    ctx = mp.get_context("forkserver")

    for panel in args.panels:
        t0 = time.monotonic()
        pcfg = PANEL_CFG[panel]
        _, qids, formulas, _, meta = _load_panel(panel, pack)
        truth_keys = meta["key"].to_list()
        an_qids = meta["pack_qid"].to_numpy() if "pack_qid" in meta.columns else qids
        an_list = _load_analog_list(an_store.path, pcfg["analog_panel"], "mixed", an_qids)
        assert an_list is not None

        if panel == "w1_pa":
            db_df = (
                pl.read_parquet(pcfg["db_parquet"], columns=["qid", "ik14", "is_true", "full_analog_mixed"])
                .filter(~pl.col("is_true") & pl.col("qid").is_in(qids.tolist()))
            )
            scol = "full_analog_mixed"
        else:
            db_df = pl.read_parquet(pcfg["db_parquet"], columns=["qid", "ik14", "is_true", "writer_canon"]).filter(~pl.col("is_true"))
            if pcfg["e2e_parquet"] is not None and pcfg["e2e_parquet"].exists():
                e2e = pl.read_parquet(pcfg["e2e_parquet"], columns=["qid", "ik14", "score"])
                db_df = db_df.join(e2e, on=["qid", "ik14"], how="inner")
                scol = "score"
            else:
                scol = "writer_canon"
        top_db = (
            db_df.filter(pl.col(scol).is_not_null())
            .sort(["qid", scol], descending=[False, True], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(16)
        )
        db_by_q: dict[int, list[str]] = {}
        for qid, ik in top_db.select("qid", "ik14").iter_rows():
            db_by_q.setdefault(int(qid), []).append(str(ik))

        cands = Candidates(pcfg["cands"])
        uniq_iks = sorted({ik for iks in db_by_q.values() for ik in iks})
        cand_rows = cands.rows(pl.Series("ik14", uniq_iks))
        ik_to_smi: dict[str, str] = {}
        for ik, cr in zip(uniq_iks, cand_rows.tolist(), strict=True):
            if cr < 0:
                continue
            sp = int(cands.sp[cr])
            if sp >= int(cands.sp[cr + 1]):
                continue
            a, b = int(cands.off[sp]), int(cands.off[sp + 1])
            ik_to_smi[ik] = "".join(toks[int(t)] for t in cands.tok[a + 1 : b - 1])

        work = []
        for qi, (qid, tk) in enumerate(zip(qids.tolist(), truth_keys, strict=True)):
            tk14 = str(tk)[:14]
            donors: list[tuple[int, str]] = []
            nb_m, _ = an_list[qi]
            for r_i, m in enumerate(nb_m.tolist()[:16]):
                if m >= 0 and str(m_keys[m])[:14] != tk14:
                    donors.append((r_i, _mol_smiles(pack, int(m))))
            for r_i, ik in enumerate(db_by_q.get(int(qid), [])[:16]):
                assert ik[:14] != tk14, f"LEAK: truth {tk14} in DB donors for qid={qid}"
                smi = ik_to_smi.get(ik)
                if smi:
                    donors.append((r_i, smi))
            work.append((qi, donors, formulas[qi]))

        chunks = [
            (work[i:: args.workers], args.max_cores, args.min_frac, args.deep_strip, args.two_tier)
            for i in range(args.workers)
        ]
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for part in ex.map(_worker_prep_cores, chunks):
                rows.extend(part)
        rows.sort(key=lambda r: (r[0], -r[6], r[7]))
        M = len(rows)
        pair_qi = np.array([r[0] for r in rows], dtype=np.int32)
        core_smis = np.array([r[1] for r in rows], dtype=object)
        atom_z = np.stack([r[2] for r in rows], 0)
        atom_feat = np.stack([r[3] for r in rows], 0)
        adj = np.stack([r[4] for r in rows], 0)
        core_formula = np.stack([r[5] for r in rows], 0)
        np.savez(
            args.out / f"{panel}_cores.npz",
            qids=qids,
            formulas=formulas,
            truth_keys=np.array([str(k)[:14] for k in truth_keys], dtype=object),
            pair_qi=pair_qi,
            core_smis=core_smis,
            atom_z=atom_z,
            atom_feat=atom_feat,
            adj=adj,
            core_formula=core_formula,
        )
        q_cov = len(set(pair_qi.tolist()))
        print(f"[prep {panel}] {q_cov}/{len(qids)} queries covered | {M} query-core pairs in {time.monotonic()-t0:.1f}s", flush=True)


CONTEXT_KEYS = ("c_tok", "c_formula", "c_feat", "p_analog")
CORE_FIELDS = {"qids", "formulas", "pair_qi", "core_smis", "atom_z", "atom_feat", "adj", "core_formula"}


def _verified_cores(out: Path, panel: str) -> dict[str, np.ndarray]:
    manifest = json.loads((out / "pack.json").read_text())
    path = out / f"{panel}_cores.npz"
    if (manifest["config"]["format"] != "c3-core-search-pack-v1"
            or manifest["outputs"].get(path.name) != receipt.file_digest(path)):
        raise ValueError(f"{panel}: cores differ from the sealed Gate 0 pack")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != CORE_FIELDS:
            raise ValueError(f"{panel}: invalid blind core pack fields")
        cores = {name: archive[name] for name in CORE_FIELDS}
    qids, formulas, pair = (cores[name] for name in ("qids", "formulas", "pair_qi"))
    if (qids.ndim != 1 or qids.dtype != np.int64 or len(qids) == 0
            or np.any(qids[1:] <= qids[:-1])
            or formulas.shape != (len(qids), N_ELEMENTS) or formulas.dtype != np.int16
            or np.any((formulas < 0) | (formulas > np.iinfo(np.uint8).max))
            or pair.ndim != 1 or not np.issubdtype(pair.dtype, np.integer)
            or np.any((pair < 0) | (pair >= len(qids))) or np.any(pair[1:] < pair[:-1])
            or not np.all(formulas[pair].any(axis=1))
            or cores["core_smis"].shape != pair.shape or cores["core_smis"].dtype.kind != "U"
            or cores["atom_z"].shape != (len(pair), MAX_CORE_ATOMS)
            or cores["atom_feat"].shape != (len(pair), MAX_CORE_ATOMS, 5)
            or cores["adj"].shape != (len(pair), MAX_CORE_ATOMS, MAX_CORE_ATOMS)
            or cores["core_formula"].shape != (len(pair), N_ELEMENTS)):
        raise ValueError(f"{panel}: formula prompts and core graph rows are misaligned")
    return cores


def _roster_scans(path: Path, panel: str, qids: np.ndarray) -> list[np.ndarray]:
    source_panel = PANEL_CFG[panel]["analog_panel"]
    rows = pl.read_parquet(path, columns=["panel", "qid", "spectra"]).filter(
        pl.col("panel").is_in([panel, source_panel])
    )
    if (not rows.schema["qid"].is_integer() or not isinstance(rows.schema["spectra"], pl.List)
            or not rows.schema["spectra"].inner.is_integer()
            or rows["qid"].null_count() or not np.array_equal(rows["qid"].to_numpy(), qids)):
        raise ValueError(f"{panel}: measured scan roster differs from the formula-prompt order")
    scan_rows = rows["spectra"].to_list()
    if any(not scans or None in scans or len(set(scans)) != len(scans) for scans in scan_rows):
        raise ValueError(f"{panel}: missing or duplicate acquisition rows")
    return [np.asarray(scans, dtype=np.int64) for scans in scan_rows]


def _blind_vocab(path: Path) -> Vocab:
    return Vocab(tuple(json.loads((path / "vocab.json").read_text())["tokens"]))


def _query_evidence(pack, acquired, wcfg, an_store, panel, qids, formulas, spectra, selected):
    an_list = _load_analog_list(an_store.path, PANEL_CFG[panel]["analog_panel"], "mixed", qids)
    if an_list is None:
        raise ValueError(f"{panel}: missing guarded analog list")
    la = context_len(wcfg.max_len)
    m_sp, sp_off, sp_tok, m_f = np.asarray(pack.m_sp), np.asarray(pack.sp_off), pack.sp_tok, np.asarray(pack.m_formula)
    v = hypothesis_rows(acquired, wcfg, [spectra[int(qi)] for qi in selected], formulas[selected])
    n = len(selected)
    v.update(
        c_tok=np.full((n, wcfg.context, la), wcfg.pad, dtype=np.uint8),
        c_formula=np.zeros((n, wcfg.context, N_ELEMENTS), dtype=np.int16),
        c_feat=np.zeros((n, wcfg.context, c_feat_dim(wcfg)), dtype=np.float32),
        p_analog=np.zeros((n, wcfg.peaks, wcfg.context, 4), dtype=np.float32),
        c_idx=np.zeros(n, dtype=np.int64),
    )
    for i, qi in enumerate(selected):
        nb_m, nb_s = an_list[qi]
        q_mass = float(formulas[qi].astype(np.float64) @ ELEMENT_MASSES)
        fill_analog_slots(v, i, i, q_mass, nb_m, nb_s, m_sp, sp_off, sp_tok, m_f, an_store, slot_kind=0.0)
    return {name: v[name] for name in (*evidence_fields(wcfg), *CONTEXT_KEYS)}


def _bind_file(manifest: dict, role: str, path: Path) -> None:
    if manifest.get("inputs", {}).get(role) != receipt.file_digest(path):
        raise ValueError(f"{path}: differs from sealed {role}")


def _assert_writer_fit(ckpt: dict, vocab: Vocab, guard_path: Path) -> None:
    guard = json.loads(guard_path.read_text())
    if (tuple(ckpt["vocab"]) != vocab.tokens
            or not guard["cohort_sha256"] or ckpt["cohort_sha256"] != guard["cohort_sha256"]):
        raise ValueError("the decoder checkpoint differs from the guarded writer vocabulary or fit cohort")


def stage_evidence(args: argparse.Namespace) -> None:
    fields = ("m_sp", "sp_off", "sp_tok", "m_formula")
    context = [args.pack / f"{name}.npy" for name in fields]
    context += [args.analog_store / f"{name}.npy" for name in
                ("adduct_carrier", "clean_lib", "cc_off", "cc_mz", "cc_w", "m_mass", "m_e180", "m_canon_len")]
    context_files = {str(path): file_identity(path) for path in context}
    pack = SimpleNamespace(vocab=_blind_vocab(args.pack),
                           **{name: np.load(args.pack / f"{name}.npy", mmap_mode="r") for name in fields})
    an_store = AnalogStore(args.analog_store)
    guard_path = args.pack / "fit_guard.json"
    guard = json.loads(guard_path.read_text())
    if (an_store.meta["pack_cohort_sha256"] != guard["cohort_sha256"]
            or an_store.meta["audit"]["eval_analogs_embargo_hits"] != 0):
        raise ValueError("the analog context belongs to a different writer fit guard")
    ckpt = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=True)
    _assert_writer_fit(ckpt, pack.vocab, guard_path)
    wcfg = config_of(ckpt["writer_config"])
    del ckpt
    cap = PEAKS_LOSSLESS if wcfg.lossless else PEAKS

    for panel in args.panels:
        cores = _verified_cores(args.out, panel)
        qids, formulas, pair = (cores[k] for k in ("qids", "formulas", "pair_qi"))
        raw = _roster_scans(args.query_roster, panel, qids)
        source = NP500_SPECTRA if panel == "np500" else ROOT / "data/corpus/spectra_store"
        raw_inputs = {name: file_identity(source / name) for name in
                      ("meta.parquet", "adducts.txt", "ce.npy", "peak_off.npy", "mz.npy", "intensity.npy")}
        store = SpectrumStore(source)
        if (len(store.adducts) != wcfg.adducts
                or not np.array_equal(adduct_carrier_table(store.adducts.names), an_store.adduct_carrier)):
            raise ValueError(f"{panel}: acquisition adduct order differs from guarded writer context")
        if any(len(s) > wcfg.spectra or np.any((s < 0) | (s >= len(store))) for s in raw):
            raise ValueError(f"{panel}: acquisition roster exceeds checkpoint shape or store bounds")
        acquired, scans = _external_acquired(store, raw, pack.vocab, peaks=cap)
        if any(len(used) != len(requested) for used, requested in zip(scans, raw, strict=True)):
            raise ValueError(f"{panel}: measured roster contains an unsupported adduct")
        selected = np.unique(pair)
        ev = _query_evidence(pack, acquired, wcfg, an_store, panel, qids, formulas, scans, selected)
        if (any(file_identity(source / name) != stamp for name, stamp in raw_inputs.items())
                or any(file_identity(Path(name)) != stamp for name, stamp in context_files.items())):
            raise ValueError("a measured spectrum or analog context changed during evidence packing")
        path = args.out / f"{panel}_evidence.npz"
        np.savez(path, **ev, qids=qids[selected], formulas=formulas[selected])
        inputs = {
            "query_roster": args.query_roster, "pack": args.out / "pack.json", "checkpoint": args.ckpt,
            "writer_vocab": args.pack / "vocab.json",
            "analog_list": an_store.path / "eval_analogs" / f"{PANEL_CFG[panel]['analog_panel']}.parquet",
            "analog_meta": an_store.path / "meta.json", "writer_fit_guard": guard_path,
            "acquisition_adducts": source / "adducts.txt",
        }
        manifest = receipt.receipt(inputs, {"format": "c3-hop2-evidence-v1", "panel": panel,
                                            "source_store": source, "queries": len(selected),
                                            "raw_files": raw_inputs, "context_files": context_files})
        receipt.write(path.with_suffix(".json"), manifest | {"output": receipt.file_digest(path)})
        print(f"[evidence {panel}] {len(selected)}/{len(qids)} formula prompts, {len(pair)} cores", flush=True)


def _staged_evidence(args, panel, qids, formulas, selected, need_keys):
    path = args.out / f"{panel}_evidence.npz"
    manifest = json.loads(path.with_suffix(".json").read_text())
    if (manifest["config"]["format"] != "c3-hop2-evidence-v1" or manifest["config"]["panel"] != panel
            or manifest["output"] != receipt.file_digest(path)):
        raise ValueError(f"{panel}: staged evidence fails its receipt")
    _bind_file(manifest, "query_roster", args.query_roster)
    _bind_file(manifest, "pack", args.out / "pack.json")
    _bind_file(manifest, "checkpoint", args.ckpt)
    _bind_file(manifest, "writer_vocab", args.pack / "vocab.json")
    _bind_file(manifest, "writer_fit_guard", args.pack / "fit_guard.json")
    with np.load(path, allow_pickle=False) as ev:
        if (set(ev.files) != {"qids", "formulas", *need_keys}
                or not np.array_equal(ev["qids"], qids[selected])
                or not np.array_equal(ev["formulas"], formulas[selected])):
            raise ValueError(f"{panel}: staged evidence does not match the selected formula prompts")
        values = {name: ev[name] for name in need_keys}
    if any(value.shape[0] != len(selected) for value in values.values()):
        raise ValueError(f"{panel}: staged evidence has inconsistent query counts")
    return values


def stage_decode(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.query_roster and device.type != "cuda":
        raise ValueError("Hop-2 decode requires a GPU")
    dtype = inference_autocast_dtype(device, fp32=False)
    pack = None if args.query_roster else WriterPack(args.pack)
    vocab = _blind_vocab(args.pack) if args.query_roster else pack.vocab
    an_store = None if args.query_roster else AnalogStore(args.analog_store)

    ckpt = torch.load(args.ckpt, map_location="cpu", mmap=bool(args.query_roster), weights_only=bool(args.query_roster))
    if args.query_roster:
        _assert_writer_fit(ckpt, vocab, args.pack / "fit_guard.json")
    wcfg = config_of(ckpt["writer_config"])
    dcfg = DecoratorConfig(**ckpt["dec_config"])
    writer = Writer(wcfg, vocab)
    model = CoreDecorator(writer, vocab, dcfg)
    model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    model.to(device).eval()

    need_keys = (*evidence_fields(wcfg), *CONTEXT_KEYS)

    for panel in args.panels:
        t0 = time.monotonic()
        if args.query_roster:
            cz = _verified_cores(args.out, panel)
        else:
            with np.load(args.out / f"{panel}_cores.npz", allow_pickle=True) as archive:
                cz = {name: archive[name] for name in ("pair_qi", "atom_z", "atom_feat", "adj", "core_formula")}
        pair_qi, atom_z, atom_feat, adj, core_formula = (
            cz[name] for name in ("pair_qi", "atom_z", "atom_feat", "adj", "core_formula")
        )
        selected, evidence_row = np.unique(pair_qi, return_inverse=True)
        if args.query_roster:
            qids, formulas = cz["qids"], cz["formulas"]
            evidence = _staged_evidence(args, panel, qids, formulas, selected, need_keys)
        else:
            acquired, qids, formulas, spectra, meta = _load_panel(panel, pack, wcfg.spectra)
            an_qids = meta["pack_qid"].to_numpy() if "pack_qid" in meta.columns else qids
            evidence = _query_evidence(pack, acquired, wcfg, an_store, panel, an_qids, formulas, spectra, selected)

        M = len(pair_qi)
        L = dcfg.max_edit_len
        D = args.draws_per_core
        ids_out = np.zeros((M, D, L), dtype=np.uint8)
        done_out = np.zeros((M, D), dtype=bool)
        for s0 in range(0, M, args.q_batch):
            s1 = min(M, s0 + args.q_batch)
            qis = pair_qi[s0:s1].tolist()
            f_t = torch.as_tensor(formulas[qis], device=device)
            cf_t = torch.as_tensor(core_formula[s0:s1], device=device)
            az_t = torch.as_tensor(atom_z[s0:s1], device=device)
            af_t = torch.as_tensor(atom_feat[s0:s1], device=device)
            adj_t = torch.as_tensor(adj[s0:s1], device=device)
            ev_t = {name: torch.as_tensor(value[evidence_row[s0:s1]], device=device)
                    for name, value in evidence.items()}
            with cuda_autocast(device, dtype):
                ids_b, _, done_b = model.sample_batch(
                    f_t, ev_t, cf_t, az_t, af_t, adj_t,
                    draws=D, temperature=args.temperature, seed=100 + s0,
                )
            ids_out[s0:s1] = ids_b
            done_out[s0:s1] = done_b

        path = args.out / f"{panel}_draws.npz"
        np.savez(path, ids=ids_out, done=done_out)
        if args.query_roster:
            inputs = {"pack": args.out / "pack.json", "query_roster": args.query_roster,
                      "evidence": args.out / f"{panel}_evidence.json", "writer_vocab": args.pack / "vocab.json"}
            manifest = receipt.receipt(inputs, {"format": "c3-hop2-draws-v1", "panel": panel,
                                                "draws_per_core": D, "q_batch": args.q_batch,
                                                "temperature": args.temperature, "max_edit_len": L})
            receipt.write(path.with_suffix(".json"), manifest | {"output": receipt.file_digest(path)})
        vram = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        print(
            f"[decode {panel}] {M} pairs x {D} draws = {M*D:,} draws in {time.monotonic()-t0:.1f}s | "
            f"done={done_out.sum() / max(1, done_out.size):.4f} vram={vram:.2f}G",
            flush=True,
        )


def _worker_canon_queries(
    task: tuple[list[tuple[int, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]], tuple[str, ...]],
):
    """Deduplicate `(core_smi, edit_bytes)` BEFORE calling RDKit -> 5-15x faster!"""
    q_items, vocab_toks = task
    dvoc = DecVocab(Vocab(vocab_toks), MAX_CORE_ATOMS)
    out_rows = []
    n_tot = n_valid = n_uniq_prog = 0
    for qid, f_q, pair_draws in q_items:
        bucket: dict[str, tuple[str, int, set[str]]] = {}
        for csmi, ids_p, done_p in pair_draws:
            cmol = Chem.MolFromSmiles(csmi)
            if cmol is None:
                continue
            # Count identical completed token sequences FIRST!
            prog_counts: dict[bytes, int] = {}
            for d_i in range(len(done_p)):
                n_tot += 1
                if not done_p[d_i]:
                    continue
                seq = ids_p[d_i]
                eos_idx = np.where(seq == dvoc.eos)[0]
                if len(eos_idx) == 0:
                    continue
                key = seq[: int(eos_idx[0]) + 1].tobytes()
                prog_counts[key] = prog_counts.get(key, 0) + 1
            n_uniq_prog += len(prog_counts)
            for pbytes, cnt in prog_counts.items():
                items = dvoc.decode_program(np.frombuffer(pbytes, dtype=np.uint8))
                if not items:
                    continue
                recon = apply_edit_program(cmol, items)
                if recon is None:
                    continue
                if (not np.array_equal(mol_element_counts(recon), f_q)
                        or any(atom.GetSymbol() not in ELEMENTS for atom in recon.GetAtoms())):
                    continue
                smi = Chem.MolToSmiles(recon, isomericSmiles=False, canonical=True)
                if "." in smi:
                    continue
                mk = metric_key(smi)
                if not mk:
                    continue
                n_valid += cnt
                mk14 = mk[:14]
                first, support, core_support = bucket.get(mk14, (smi, 0, set()))
                core_support.add(csmi)
                bucket[mk14] = (first, support + cnt, core_support)
        for mk14, (smi, cnt, cores) in bucket.items():
            out_rows.append((qid, mk14, smi, cnt, len(cores)))
    return out_rows, n_tot, n_valid, n_uniq_prog


def stage_canon(args: argparse.Namespace) -> None:
    vocab = _blind_vocab(args.pack) if args.query_roster else WriterPack(args.pack).vocab
    ctx = mp.get_context("forkserver")
    workers = min(args.workers, grant())

    for panel in args.panels:
        t0 = time.monotonic()
        draw_path = args.out / f"{panel}_draws.npz"
        if args.query_roster:
            cz = _verified_cores(args.out, panel)
            _roster_scans(args.query_roster, panel, cz["qids"])
            draw_receipt = draw_path.with_suffix(".json")
            manifest = json.loads(draw_receipt.read_text())
            if (manifest["config"]["format"] != "c3-hop2-draws-v1" or manifest["config"]["panel"] != panel
                    or manifest["output"] != receipt.file_digest(draw_path)):
                raise ValueError(f"{panel}: draws fail their receipt")
            _bind_file(manifest, "pack", args.out / "pack.json")
            _bind_file(manifest, "query_roster", args.query_roster)
            _bind_file(manifest, "writer_vocab", args.pack / "vocab.json")
            _bind_file(manifest, "evidence", args.out / f"{panel}_evidence.json")
        else:
            with np.load(args.out / f"{panel}_cores.npz", allow_pickle=True) as archive:
                cz = {name: archive[name] for name in ("qids", "formulas", "truth_keys", "pair_qi", "core_smis")}
        qids, formulas, pair_qi, core_smis = (cz[name] for name in ("qids", "formulas", "pair_qi", "core_smis"))
        with np.load(draw_path, allow_pickle=False) as dz:
            ids, done = dz["ids"], dz["done"]
        if args.query_roster:
            shape = (len(pair_qi), manifest["config"]["draws_per_core"], manifest["config"]["max_edit_len"])
            if ids.shape != shape or done.shape != shape[:2] or ids.dtype != np.uint8 or done.dtype != bool:
                raise ValueError(f"{panel}: draw array shape or dtype differs from sealed cores")

        by_qi: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {}
        for idx, qi in enumerate(pair_qi):
            by_qi.setdefault(int(qi), []).append((str(core_smis[idx]), ids[idx], done[idx]))

        q_items = [(int(qids[qi]), formulas[qi], pairs) for qi, pairs in by_qi.items()]
        chunks = [(q_items[i::workers], vocab.tokens) for i in range(workers)]

        rows = []
        n_tot = n_valid = n_uniq_prog = 0
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for r, nt, nv, nu in ex.map(_worker_canon_queries, chunks):
                rows.extend(r)
                n_tot += nt
                n_valid += nv
                n_uniq_prog += nu

        schema = {"qid": pl.Int64, "ik14": pl.String, "smiles": pl.String, "draws": pl.Int64, "core_count": pl.Int64}
        df = pl.DataFrame(rows, schema=schema, orient="row")
        candidate_path = args.out / f"{panel}_cands.parquet"
        info = {
            "panel": panel, "n_q": len(qids), "queries_with_cores": len(by_qi), "total_draws": n_tot,
            "unique_edit_programs": n_uniq_prog, "valid_exact_formula_draws": n_valid,
            "valid_rate": round(n_valid / max(1, n_tot), 4), "unique_valid_mols": len(df),
        }
        if args.query_roster:
            f_by_q = {int(qids[qi]): hill(dict(zip(ELEMENTS, map(int, formulas[qi]), strict=True))) for qi in by_qi}
            df = df.with_columns(formula=pl.col("qid").replace_strict(f_by_q, return_dtype=pl.String))
            df = df.sort("qid", "draws", "core_count", "ik14", descending=[False, True, True, False])
            df.write_parquet(candidate_path)
            inputs = {"pack": args.out / "pack.json", "query_roster": args.query_roster, "draws": draw_receipt}
            manifest = receipt.receipt(inputs, {"format": "c3-hop2-candidates-v1", "panel": panel})
            receipt.write(candidate_path.with_suffix(".json"), manifest | {"output": receipt.file_digest(candidate_path)})
            info["seconds"] = round(time.monotonic() - t0, 2)
            receipt.write(args.out / f"{panel}_canon_summary.json", info)
            print(f"[canon {panel}] {json.dumps(info)}", flush=True)
            continue

        truth_keys = cz["truth_keys"].tolist()
        truth_by_q = {int(q): str(tk)[:14] for q, tk in zip(qids.tolist(), truth_keys, strict=True)}
        df = df.drop("core_count").with_columns(is_true=pl.col("ik14") == pl.col("qid").replace_strict(truth_by_q))
        df.write_parquet(candidate_path)
        e_hits = set(df.filter("is_true")["qid"].to_list())
        b_path = PANEL_CFG[panel]["baseline_port"]
        b_hits: set[int] = set()
        if b_path is not None and b_path.exists():
            b_df = pl.read_parquet(b_path).with_columns(qid=pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(qids.tolist()))
            b_hits = set(b_df.filter(pl.col("ik14") == pl.col("qid").replace_strict(truth_by_q))["qid"].to_list())
        rescued = e_hits - b_hits
        union_hits = b_hits | e_hits
        info.update({
            "core_edit_hits": len(e_hits),
            "core_edit_reach": round(len(e_hits) / len(qids), 4),
            "baseline_v4_24k_hits": len(b_hits),
            "rescued_from_v4_misses": len(rescued),
            "union_hits": len(union_hits),
            "union_reach": round(len(union_hits) / len(qids), 4),
            "seconds": round(time.monotonic() - t0, 2),
        })
        (args.out / f"{panel}_canon_summary.json").write_text(json.dumps(info, indent=2) + "\n")
        print(f"[canon {panel}] {json.dumps(info)}", flush=True)


def stage_rescore(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = inference_autocast_dtype(device, fp32=False)
    pack = WriterPack(args.pack)
    an_store = AnalogStore(args.analog_store)

    rc = torch.load(args.rescorer, map_location="cpu", weights_only=False)
    wcfg = config_of(rc["config"])
    rescorer = Writer(wcfg, pack.vocab)
    rescorer.load_state_dict(rc["model"], strict=True)
    rescorer.to(device).eval()

    ev_keys = evidence_fields(wcfg)
    la = context_len(wcfg.max_len)
    el_mass = np.asarray(ELEMENT_MASSES, np.float64)
    m_sp, sp_off, sp_tok, m_f = np.asarray(pack.m_sp), np.asarray(pack.sp_off), pack.sp_tok, np.asarray(pack.m_formula)

    all_res = {}
    for panel in args.panels:
        t0 = time.monotonic()
        pcfg = PANEL_CFG[panel]
        source_pack, qids, formulas, spectra, meta = _load_panel(panel, pack, wcfg.spectra)
        truth_keys = meta["key"].to_list()
        truth_by_q = {int(q): str(tk)[:14] for q, tk in zip(qids.tolist(), truth_keys, strict=True)}
        an_list = _load_analog_list(an_store.path, pcfg["analog_panel"], "mixed", qids)
        assert an_list is not None

        df_cands = pl.read_parquet(args.out / f"{panel}_cands.parquet").with_columns(qid=pl.col("qid").cast(pl.Int64))
        by_q: dict[int, list[tuple[str, str, int, bool]]] = {}
        for qid, ik14, smi, draws, is_t in df_cands.iter_rows():
            by_q.setdefault(int(qid), []).append((str(ik14), str(smi), int(draws), bool(is_t)))

        scored_rows = []
        for qi, qid in enumerate(qids.tolist()):
            items = by_q.get(int(qid), [])
            if not items:
                continue
            enc_list = []
            for ik14, smi, draws, is_t in items:
                enc = pack.vocab.encode(smi)
                if enc is not None and len(enc) <= wcfg.max_len:
                    enc_list.append((ik14, smi, draws, is_t, enc))
            if not enc_list:
                continue

            rows = hypothesis_rows(source_pack, wcfg, [spectra[qi]], formulas[qi : qi + 1])
            ctx = {
                "c_tok": np.full((1, wcfg.context, la), wcfg.pad, dtype=np.uint8),
                "c_formula": np.zeros((1, wcfg.context, N_ELEMENTS), dtype=np.int16),
                "c_feat": np.zeros((1, wcfg.context, c_feat_dim(wcfg)), dtype=np.float32),
                "p_analog": np.zeros((1, wcfg.peaks, wcfg.context, 4), dtype=np.float32),
                "c_idx": np.zeros(1, dtype=np.int64),
            }
            v = {**rows, **ctx}
            nb_m, nb_s = an_list[qi]
            q_mass = float(formulas[qi].astype(np.float64) @ el_mass)
            fill_analog_slots(v, 0, 0, q_mass, nb_m, nb_s, m_sp, sp_off, sp_tok, m_f, an_store, slot_kind=0.0)

            f_t = torch.as_tensor(formulas[qi : qi + 1], device=device)
            ev_t = {k: torch.as_tensor(v[k], device=device) for k in ev_keys}
            c_tok_t = torch.as_tensor(v["c_tok"], device=device)
            c_f_t = torch.as_tensor(v["c_formula"], device=device)
            c_feat_t = torch.as_tensor(v["c_feat"], device=device)
            p_an_t = torch.as_tensor(v["p_analog"], device=device)
            c_pres_t = (c_tok_t != wcfg.pad).any(-1)

            with torch.inference_mode(), cuda_autocast(device, dtype):
                mem_c, mask_c = rescorer.encode(f_t, **ev_t, p_analog=p_an_t, c_present=c_pres_t)
                ctx_m, ctx_mk = rescorer.encode_context(f_t, mem_c[:, 1 + wcfg.spectra :], c_tok_t, c_f_t, c_feat_t, p_an_t, p_w=ev_t["p_w"])
                mem_p, mask_p = rescorer.encode_formula(f_t)
                for s0 in range(0, len(enc_list), 128):
                    chunk = enc_list[s0 : s0 + 128]
                    B = len(chunk)
                    max_l = max(len(e) for *_, e in chunk)
                    toks_np = np.full((B, max_l), wcfg.pad, dtype=np.int64)
                    for j, (*_, e) in enumerate(chunk):
                        toks_np[j, : len(e)] = e
                    tok_t = torch.as_tensor(toks_np, device=device)
                    owner = torch.zeros(B, dtype=torch.long, device=device)
                    lp_c = -rescorer.read(tok_t, owner, f_t, mem_c, mask_c, ctx_m, ctx_mk)[:, 0]
                    lp_p = -rescorer.read(tok_t, owner, f_t, mem_p, mask_p)[:, 0]
                    for j, (ik14, smi, draws, is_t, _) in enumerate(chunk):
                        wc = float(lp_c[j].item())
                        wp = float(lp_p[j].item())
                        scored_rows.append((int(qid), ik14, smi, draws, is_t, wc, wp, wc - wp))

        df_edit = pl.DataFrame(
            scored_rows,
            schema=["qid", "ik14", "smiles", "draws", "is_true", "writer_canon", "writer_prior", "pmi"],
            orient="row",
        )
        df_edit.write_parquet(args.out / f"{panel}_core_edit.parquet")

        db_decoys = (
            pl.read_parquet(pcfg["db_parquet"], columns=["qid", "ik14", "is_true", "writer_canon", "writer_prior"])
            .filter(~pl.col("is_true"))
            .with_columns(qid=pl.col("qid").cast(pl.Int64), pmi=pl.col("writer_canon") - pl.col("writer_prior"))
            .filter(pl.col("qid").is_in(qids.tolist()))
        )

        def _c3(cand_df: pl.DataFrame, scol: str, n_q: int, db_decoys: pl.DataFrame) -> dict:
            comb = pl.concat([
                cand_df.select("qid", "ik14", "is_true", pl.col(scol).alias("s")),
                db_decoys.select("qid", "ik14", "is_true", pl.col(scol).alias("s")),
            ]).filter(pl.col("s").is_not_null())
            comb = comb.group_by(["qid", "ik14"]).agg(pl.col("is_true").any(), pl.col("s").max())
            ranked = comb.sort(["qid", "s"], descending=[False, True]).with_columns(
                rank=pl.int_range(1, pl.len() + 1).over("qid")
            )
            r1 = r25 = r100 = 0
            rr25 = 0.0
            for _, rk in ranked.filter("is_true").select("qid", "rank").iter_rows():
                if rk == 1:
                    r1 += 1
                if rk <= 25:
                    r25 += 1
                    rr25 += 1.0 / rk
                if rk <= 100:
                    r100 += 1
            r_any = cand_df.filter("is_true").select("qid").unique().height
            return {
                "n_q": n_q,
                "reach_any": r_any,
                "reach_rate": round(r_any / n_q, 4),
                "r1": round(r1 / n_q, 4),
                "r25": round(r25 / n_q, 4),
                "r100": round(r100 / n_q, 4),
                "c3_mrr25": round(rr25 / n_q, 4),
            }

        b_df = (
            pl.read_parquet(pcfg["baseline_port"])
            .with_columns(qid=pl.col("qid").cast(pl.Int64))
            .filter(pl.col("qid").is_in(qids.tolist()))
            .with_columns(
                is_true=(pl.col("ik14") == pl.col("qid").replace_strict(truth_by_q)),
                pmi=pl.col("writer_canon") - pl.col("writer_prior"),
            )
            .select("qid", "ik14", "is_true", "writer_canon", "pmi")
        )
        u_df = pl.concat([b_df, df_edit.select("qid", "ik14", "is_true", "writer_canon", "pmi")])
        b_hits = set(b_df.filter("is_true")["qid"].to_list())
        e_hits = set(df_edit.filter("is_true")["qid"].to_list())
        res = {
            "panel": panel,
            "unique_rescored": int(len(df_edit)),
            "standalone_canon": _c3(df_edit, "writer_canon", len(qids), db_decoys),
            "standalone_pmi": _c3(df_edit, "pmi", len(qids), db_decoys),
            "baseline_canon": _c3(b_df, "writer_canon", len(qids), db_decoys),
            "baseline_pmi": _c3(b_df, "pmi", len(qids), db_decoys),
            "union_canon": _c3(u_df, "writer_canon", len(qids), db_decoys),
            "union_pmi": _c3(u_df, "pmi", len(qids), db_decoys),
            "baseline_hits": len(b_hits),
            "edit_hits": len(e_hits),
            "rescued_from_baseline_misses": len(e_hits - b_hits),
            "union_hits": len(b_hits | e_hits),
            "seconds": round(time.monotonic() - t0, 2),
        }
        all_res[panel] = res
        (args.out / f"{panel}_summary.json").write_text(json.dumps(res, indent=2) + "\n")
        print(f"[rescore {panel}] {json.dumps(res, indent=2)}", flush=True)
    (args.out / "all_summary.json").write_text(json.dumps(all_res, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=["prep", "evidence", "decode", "canon", "rescore"])
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--rescorer", type=Path, default=DEFAULT_RESCORER)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--analog-store", type=Path, default=DEFAULT_ANALOG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--query-roster", type=Path, help="blind panel/qid/spectra roster for a sealed Hop-2 core pack")
    ap.add_argument("--panels", nargs="+", default=["z_np", "np500"], choices=["z_np", "np500", "w1_pa"])
    ap.add_argument("--max-cores", type=int, default=8)
    ap.add_argument("--min-frac", type=float, default=0.40)
    ap.add_argument("--deep-strip", action="store_true")
    ap.add_argument("--two-tier", action="store_true", help="4 close (min_frac=0.40) + 4 deep (min_frac=--min-frac, deep_strip=True) cores")
    ap.add_argument("--draws-per-core", type=int, default=64)
    ap.add_argument("--q-batch", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if (args.stage == "evidence" and not args.query_roster
            or args.query_roster and args.stage not in ("evidence", "decode", "canon")):
        ap.error("--query-roster is required for evidence and only accepted by evidence, decode, and canon")
    if not args.query_roster and (args.out / "pack.json").is_file():
        ap.error("a sealed Hop-2 pack requires --query-roster")
    if min(args.workers, args.draws_per_core, args.q_batch) < 1 or len(set(args.panels)) != len(args.panels):
        ap.error("workers, draws-per-core, and q-batch must be positive and panels unique")

    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "prep":
        stage_prep(args)
    elif args.stage == "evidence":
        stage_evidence(args)
    elif args.stage == "decode":
        stage_decode(args)
    elif args.stage == "canon":
        stage_canon(args)
    else:
        stage_rescore(args)


if __name__ == "__main__":
    main()
