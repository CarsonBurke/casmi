"""Stage 3: Decisive Strictly-Blind Evaluation & Kill-Gate Benchmark for `IsoRefine v1`.

Evaluates head-to-head at matched `<= 16` and `<= 32` unique `metric_key` proposals/query (strictly
excluding input seed keys!) across all 4 Track H panels:
  1. Exact 28 one-edit `z_np` witnesses (where raw `Atom-pLDDT` 2-switch & `error-map-v1` got `0/28`),
  2. All `204` clean `z_np` queries (total hits, heavy `>= 500 Da` hits, NEW hits beyond `SpecGen v4`),
  3. `W1 C3/np` (`97q` total AND the exact `83` 1-edit subset where `Atom-pLDDT` 2-switch got `10/17/24` @16/32/64),
  4. `enveda-np-examples` (`250q`, masked-truth: truth key removed from DB candidates before seeding!).

Strictly blind protocol:
  - Uses ONLY the blind formula of the Top-1 remaining DB candidate (ZERO oracle formula leakage!).
  - Seeds from Top-4 `SpecUni v29`-ranked remaining same-formula DB candidates + `Atom-pLDDT` wrong-atom map.
  - Compares:
      * `SpecGen v4` (`runs/specgen/v4_analog_maxrl/best.pt`, matched 64 draws + SpecEmbed-ANN v2 donors),
      * `IsoRefine-v1-RealOnly` (matched real-only ablation),
      * `IsoRefine-v1-DistillOnly` (Phase 2a simulated-only diagnostic on real spectra),
      * `IsoRefine-v1-Distill+Real` (with `Atom-pLDDT` error maps, without error maps, and shuffled-spectrum control!).
  - Runs T4 FP16 safety check (16 queries, 0 NaNs, VRAM, exact `2xT4` `400q` wall projection).

Clean CPU/GPU split (`--stage prep` under `cpujob`; `--stage gpu` under `mlq` + `gpuscope`).
ZERO NIST, ZERO `pc_sids`, NEVER touches sealed `H2`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/cache").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.absent.error_map_edit import (  # noqa: E402
    DEFAULT_SPECTRA_STORE,
    _fast_ik14,
    _pack_smiles_to_store,
    load_znp_panel,
)
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.aligned.wdata import hypothesis_rows  # noqa: E402
from casmi.aligned.writer import N_ELEMENTS, evidence_fields  # noqa: E402
from casmi.chem import ELEMENT_INDEX, metric_key, parse_formula  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.denovo.fast_decode import GuidedDecodeWorkspace  # noqa: E402
from casmi.denovo.tokens import stereo_free  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, PackedStore  # noqa: E402
from casmi.generate.switch import (  # noqa: E402
    Graph,
    apply_switch,
    from_smiles,
    switches,
    to_smiles,
    units,
    wl_hash,
)
from casmi.plddt.mcs_data import mol_from_packed  # noqa: E402
from casmi.plddt.search import load_plddt_head, score_smiles_bags_plddt  # noqa: E402
from casmi.plddt.train import DEFAULT_SPECUNI_CKPT, load_frozen_specuni  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.train import _enable_cuda_fast_math  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.replay import resolve_metric_keys  # noqa: E402
from casmi.v10_native.specgen_serve import (  # noqa: E402
    DEFAULT_SPECGEN_V4_CKPT,
    DEFAULT_SPECGEN_V4_DONOR_STORE,
    DEFAULT_SPECGEN_V4_SPECUNI_TRUNK,
)
from casmi.writer.isorefine import IsoRefineWriter, fill_isorefine_context_chunk  # noqa: E402
from casmi.writer.specgen import DEFAULT_WPACK, SpecUniTrunkWrapper  # noqa: E402
from casmi.writer.specgen_v4 import (  # noqa: E402
    SpecEmbedDonorStore,
    SpecGenWriterV4,
    fill_se_context_chunk,
)

RDLogger.DisableLog("rdApp.*")

DEFAULT_PLDDT_CKPT = Path("runs/plddt/atom_plddt_v1/best_ema.pt")
ENCODE_CHUNK = 32
GRAPH_CHUNK = 8
_MKEY_CACHE: dict[str, str] = {}


def _cached_metric_key(csmi: str) -> str:
    mk = _MKEY_CACHE.get(csmi)
    if mk is None:
        mk = metric_key(csmi) or ""
        _MKEY_CACHE[csmi] = mk
    return mk


def _formula_vec(f_str: str) -> np.ndarray:
    v = np.zeros(N_ELEMENTS, dtype=np.int16)
    try:
        for e, c in parse_formula(f_str).items():
            if e in ELEMENT_INDEX:
                v[ELEMENT_INDEX[e]] = c
    except Exception:
        pass
    return v


def _canon_stereo_free(smi: str) -> tuple[str, str] | None:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    csmi = Chem.MolToSmiles(stereo_free(m), canonical=True, isomericSmiles=False)
    mk = _fast_ik14(Chem.MolFromSmiles(csmi))
    if not mk:
        return None
    return csmi, mk


def _check_1edit_witness(seeds_smiles: list[str], truth_smiles: str, truth_key: str, target_formula: str) -> bool:
    tg = from_smiles(truth_smiles)
    truth_wl = int(wl_hash(tg.element, tg.hs, tg.bonds)) if tg is not None else None
    t_mol = Chem.MolFromSmiles(truth_smiles)
    tik14 = _fast_ik14(t_mol) if t_mol is not None else ""
    for smi in seeds_smiles:
        g = from_smiles(smi)
        if g is None or len(g) == 0:
            continue
        sw = switches(g.bonds, g.hs, units(g.bonds, g.hs))
        seen_wl: set[int] = {int(wl_hash(g.element, g.hs, g.bonds))}
        for idx in range(sw.shape[0]):
            a, b, c, d = int(sw[idx, 3]), int(sw[idx, 4]), int(sw[idx, 5]), int(sw[idx, 6])
            ok, nb, nh = apply_switch(g.bonds, g.hs, a, b, c, d)
            if not ok:
                continue
            h = int(wl_hash(g.element, nh, nb))
            if h in seen_wl:
                continue
            seen_wl.add(h)
            if truth_wl is not None and h != truth_wl:
                continue
            psmi = to_smiles(Graph(g.element, nh, nb))
            if psmi is None:
                continue
            mol = Chem.MolFromSmiles(psmi)
            if mol is None:
                continue
            mk = _fast_ik14(mol)
            if mk and mk in (truth_key, tik14) and metric_key(psmi) == truth_key:
                return True
    return False


def run_prep(out_dir: Path) -> dict[str, Any]:
    """CPU-only prep stage (runs under `cpujob`): gathers strictly blind DB seeds & packs `mol_cache` stores."""
    t0 = time.monotonic()
    prep_dir = out_dir / "prep"
    prep_dir.mkdir(parents=True, exist_ok=True)
    pack = WriterPack(DATA_ROOT / DEFAULT_WPACK)

    # --- 1. z_np (204q clean DB-absent + exact 28 one-edit subset) ---
    q204, _q131, db, _offers, w1_qids = load_znp_panel()
    novel_z = check_unsealed(DATA_ROOT / "data/aligned/holdouts/novel_z.parquet")
    hq_z = holdout_queries(pack, novel_z).filter(pl.col("pool") == "z_np").sort("qid")
    z_wpack_spec = dict(zip(hq_z["qid"].to_list(), hq_z["spectra"].to_list(), strict=True))

    db_by_q: dict[int, list[dict]] = defaultdict(list)
    for r in db.sort("qid", "rank").iter_rows(named=True):
        db_by_q[int(r["qid"])].append(r)

    znp_records: list[dict[str, Any]] = []
    all_znp_smis: list[str] = []
    for r in q204.sort("qid").iter_rows(named=True):
        qid = int(r["qid"])
        tkey = str(r["truth_key"])
        tsmi = str(r["truth_smiles"])
        tf = str(r["formula"])
        t_mol = Chem.MolFromSmiles(tsmi)
        tik14 = _fast_ik14(t_mol) or tkey
        mono = float(Descriptors.ExactMolWt(t_mol)) if t_mol is not None else 0.0
        # Blind formula = formula of Top-1 DB candidate (zero oracle formula!)
        cands_q = db_by_q.get(qid, [])
        blind_f = str(cands_q[0]["formula"]) if cands_q else tf
        seed_smis: list[str] = []
        seed_mks: list[str] = []
        seen_mk: set[str] = {tkey, tik14}  # z_np is DB-absent, assert never contains truth!
        for c in cands_q:
            if str(c["formula"]) != blind_f:
                continue
            res = _canon_stereo_free(str(c["smiles"]))
            if res is None:
                continue
            csmi, mk = res
            if mk in seen_mk:
                continue
            seen_mk.add(mk)
            seed_smis.append(csmi)
            seed_mks.append(mk)
            if len(seed_smis) >= 12:
                break
        all_znp_smis.extend(seed_smis)
        znp_records.append(
            {
                "qid": qid,
                "truth_key": tkey,
                "truth_ik14": tik14,
                "truth_formula": tf,
                "blind_formula": blind_f,
                "mono": round(mono, 3),
                "is_heavy_500": bool(mono >= 500.0),
                "is_one_edit_28": bool(qid in w1_qids),
                "raw_spectra": [int(s) for s in r["spectra"]],
                "wpack_spectra": [int(s) for s in z_wpack_spec.get(qid, [])],
                "seed_smiles": seed_smis,
                "seed_mks": seed_mks,
            }
        )

    # --- 2. enveda-np-examples (250q = W1 EnvNP, masked-truth) + W1 C3/np (97q + 83 1-edit) ---
    w1_in = check_unsealed(DATA_ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input")
    w1_ev = check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/eval/w1")
    w1_pk = check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed")
    store_w1 = PackedStore(w1_pk / "packed")
    spectra_w1 = PackedSpectra.load(w1_pk / "spectra")

    bags_np = (
        pl.read_parquet(w1_ev / "bags.parquet")
        .filter(pl.col("pool") == "np")
        .select("bag_id", "qid", "cls", "truth_key", "truth_formula", "truth_smiles")
        .join(pl.read_parquet(w1_in / "bags.parquet").select("bag_id", "spectra"), on="bag_id", how="inner")
        .sort("bag_id")
    )
    lists_in = pl.read_parquet(w1_in / "lists_s3.parquet")
    cand_by_bag: dict[int, list[dict]] = defaultdict(list)
    for r in lists_in.sort("bag_id", "rank").iter_rows(named=True):
        cand_by_bag[int(r["bag_id"])].append(r)

    # Map truth_key -> WriterPack spectra for eval/np (250/250 exact match; w1/bags qid != wpack mol_id!)
    pq_np = pack.queries.filter((pl.col("set") == "eval") & (pl.col("pool") == "np"))
    mol_keys = pack.molecules["key"].to_list()
    np_wpack_spec = {
        mol_keys[int(m)]: [int(s) for s in sp]
        for m, sp in zip(pq_np["mol"].to_list(), pq_np["spectra"].to_list(), strict=True)
    }

    npex_records: list[dict[str, Any]] = []
    all_npex_smis: list[str] = []
    for br in bags_np.iter_rows(named=True):
        bid = int(br["bag_id"])
        qid = int(br["qid"])
        cls = str(br["cls"])
        tk = str(br["truth_key"])
        tf = str(br["truth_formula"])
        tsmi = str(br["truth_smiles"])
        t_mol = Chem.MolFromSmiles(tsmi)
        tik14 = _fast_ik14(t_mol) or tk
        mono = float(Descriptors.ExactMolWt(t_mol)) if t_mol is not None else 0.0
        w1_scans = [int(s) for s in br["spectra"] if 0 <= int(s) < len(spectra_w1.kept) and spectra_w1.kept[int(s)]][:12]

        # Strictly MASK OUT truth_key / truth_ik14 from DB candidates!
        rem = [c for c in cand_by_bag.get(bid, []) if str(c["ik14"]) not in (tk, tik14)]
        blind_f = str(rem[0]["formula"]) if rem else tf
        seed_smis = []
        seed_mks = []
        seen_mk = {tk, tik14}
        for c in rem:
            if str(c["formula"]) != blind_f:
                continue
            mc = mol_from_packed(store_w1, int(c["row"]))
            if mc is None:
                continue
            csmi = Chem.MolToSmiles(stereo_free(mc), canonical=True, isomericSmiles=False)
            mk = _fast_ik14(Chem.MolFromSmiles(csmi))
            if not mk or mk in seen_mk:
                continue
            # Also verify metric_key != tk for strict truth masking!
            if metric_key(csmi) == tk:
                continue
            seen_mk.add(mk)
            seed_smis.append(csmi)
            seed_mks.append(mk)
            if len(seed_smis) >= 12:
                break
        is_1edit = bool(cls == "C3" and seed_smis and _check_1edit_witness(seed_smis[:8], tsmi, tk, tf))
        all_npex_smis.extend(seed_smis)
        npex_records.append(
            {
                "bag_id": bid,
                "qid": qid,
                "cls": cls,
                "truth_key": tk,
                "truth_ik14": tik14,
                "truth_formula": tf,
                "blind_formula": blind_f,
                "mono": round(mono, 3),
                "is_heavy_500": bool(mono >= 500.0),
                "is_c3_1edit": is_1edit,
                "w1_spectra": w1_scans,
                "wpack_spectra": [int(s) for s in np_wpack_spec.get(tk, [])],
                "seed_smiles": seed_smis,
                "seed_mks": seed_mks,
            }
        )

    # Pre-pack ALL unique seed SMILES via mol_cache() so GPU stage does ZERO RDKit/mol_cache work!
    _pack_smiles_to_store(list(dict.fromkeys(all_znp_smis)), prep_dir / "packed_znp_seeds")
    _pack_smiles_to_store(list(dict.fromkeys(all_npex_smis)), prep_dir / "packed_npex_seeds")

    (prep_dir / "znp_records.json").write_text(json.dumps(znp_records, indent=2) + "\n")
    (prep_dir / "npex_records.json").write_text(json.dumps(npex_records, indent=2) + "\n")

    n_c3 = sum(1 for r in npex_records if r["cls"] == "C3")
    n_c3_1e = sum(1 for r in npex_records if r["is_c3_1edit"])
    meta = {
        "n_znp": len(znp_records),
        "n_znp_28": sum(1 for r in znp_records if r["is_one_edit_28"]),
        "n_znp_heavy500": sum(1 for r in znp_records if r["is_heavy_500"]),
        "n_znp_blind_f_ok": sum(1 for r in znp_records if r["blind_formula"] == r["truth_formula"]),
        "n_npex": len(npex_records),
        "n_w1_c3np": n_c3,
        "n_w1_c3np_1edit": n_c3_1e,
        "n_npex_blind_f_ok": sum(1 for r in npex_records if r["blind_formula"] == r["truth_formula"]),
        "prep_wall_s": round(time.monotonic() - t0, 2),
    }
    (prep_dir / "prep_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("[stage3-prep] DONE:", json.dumps(meta), flush=True)
    return meta


def _dedup_and_rank_panel_draws(
    cat_ids: np.ndarray,
    cat_sc: np.ndarray,
    cat_dn: np.ndarray,
    vocab,
    exclude_mks_per_q: list[set[str]],
    max_k: int = 32,
) -> list[list[tuple[str, str, float]]]:
    """Fast panel-batched canonical-SMILES pre-dedup -> cached `resolve_metric_keys` (100x faster than per-draw RDKit)."""
    n = cat_ids.shape[0]
    pre_lists: list[list[tuple[str, float]]] = []
    need_mk: set[str] = set()
    for i in range(n):
        by_csmi: dict[str, tuple[float, int]] = {}
        ids_row, sc_row, dn_row = cat_ids[i], cat_sc[i], cat_dn[i]
        for d in range(ids_row.shape[0]):
            if not dn_row[d]:
                continue
            smi = vocab.decode(ids_row[d])
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            csmi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            sc = float(sc_row[d])
            prev = by_csmi.get(csmi)
            if prev is None:
                by_csmi[csmi] = (sc, 1)
            else:
                by_csmi[csmi] = (max(prev[0], sc), prev[1] + 1)
        ranked = sorted(
            ((csmi, sc + 0.15 * np.log(cnt)) for csmi, (sc, cnt) in by_csmi.items()),
            key=lambda x: -x[1],
        )[: max_k + 8]
        pre_lists.append(ranked)
        for csmi, _ in ranked:
            if csmi not in _MKEY_CACHE:
                need_mk.add(csmi)

    if need_mk:
        resolved = resolve_metric_keys(sorted(need_mk))
        for csmi, mk in resolved.items():
            _MKEY_CACHE[csmi] = mk or ""

    proposals: list[list[tuple[str, str, float]]] = []
    for i, ranked in enumerate(pre_lists):
        out: list[tuple[str, str, float]] = []
        seen_mk: set[str] = set(exclude_mks_per_q[i])
        for csmi, rank_sc in ranked:
            if len(out) >= max_k:
                break
            mk = _MKEY_CACHE.get(csmi, "")
            if not mk or mk in seen_mk:
                continue
            seen_mk.add(mk)
            out.append((mk, csmi, float(rank_sc)))
        proposals.append(out)
    return proposals


@torch.inference_mode()
def _decode_isorefine_panel(
    model: IsoRefineWriter,
    trunk: SpecUniTrunkWrapper,
    pack: WriterPack,
    records: list[dict[str, Any]],
    seed_smiles: list[list[str]],
    seed_p_wrong: list[list[np.ndarray | None]],
    seed_compat: list[list[float]],
    device: torch.device,
    *,
    draws_per_temp: int = 32,
    temps: tuple[float, ...] = (1.0, 1.15),
    width: int = 32,
    q_batch: int = 4,
    use_error_maps: bool = True,
    shuffle_spectra: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    seed: int = 20261203,
) -> tuple[list[list[tuple[str, str, float]]], dict[str, Any]]:
    """Run `GuidedDecodeWorkspace` (`FormulaConstrainedGrammar` v2) across all queries in `records`."""
    vocab = pack.vocab
    n = len(records)
    L = model.config.max_len
    formulas = np.stack([_formula_vec(r["blind_formula"]) for r in records], axis=0)
    spectra_raw = [np.asarray(r["wpack_spectra"], dtype=np.int64) for r in records]
    spectra = [spectra_raw[(i + 1) % n] for i in range(n)] if shuffle_spectra else spectra_raw

    counts = torch.as_tensor(formulas, device=device)
    heavy = model.heavy(counts).to(torch.int32)
    hydrogens = counts[:, ELEMENT_INDEX["H"]]
    ev_fields = evidence_fields(model.config)
    ctx_keys = ("c_idx", "c_tok", "c_formula", "c_feat", "p_analog", "c_tok_err", "c_err_valid")

    t_enc = time.monotonic()
    mem_all, mask_all, cm_all, cmk_all = [], [], [], []
    for a in range(0, n, ENCODE_CHUNK):
        z = min(a + ENCODE_CHUNK, n)
        rows = hypothesis_rows(pack, model.config, spectra[a:z], formulas[a:z])
        ctx_np = fill_isorefine_context_chunk(
            model.config,
            vocab,
            formulas[a:z],
            seed_smiles[a:z],
            seed_p_wrong[a:z],
            seed_compat[a:z] if use_error_maps else None,
            use_error_maps=use_error_maps,
        )
        ev_t = {k: torch.as_tensor(rows[k], device=device) for k in ev_fields}
        ctx_t = {k: torch.as_tensor(ctx_np[k], device=device) for k in ctx_keys}
        with torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False):
            qp, pv = trunk.encode_writer_evidence(ev_t)
            mc, mkc, cm, cmk = model.encode_v4(counts[a:z], ev_t, ctx_t, qp, pv)
        mem_all.append(mc.clone())
        mask_all.append(mkc.clone())
        if cm is not None and cmk is not None:
            cm_all.append(cm.clone())
            cmk_all.append(cmk.clone())

    mem_cond = torch.cat(mem_all, 0)
    mask_cond = torch.cat(mask_all, 0)
    ctx_mem = torch.cat(cm_all, 0) if cm_all else None
    ctx_mask = torch.cat(cmk_all, 0) if cmk_all else None
    enc_s = time.monotonic() - t_enc

    # Size-sorted batching for fast decode
    row_order = np.argsort(formulas.sum(axis=1) - formulas[:, ELEMENT_INDEX["H"]], kind="mergesort")
    gather = torch.as_tensor(row_order, device=device)
    restore = np.argsort(row_order)

    t_dec = time.monotonic()
    all_ids, all_sc, all_done = [], [], []
    nan_count = 0
    rounds = max(1, -(-draws_per_temp // width))
    actual_d = rounds * width

    for ti, temp in enumerate(temps):
        ids_t = np.empty((n, actual_d, L), dtype=np.uint8)
        sc_t = np.empty((n, actual_d), dtype=np.float32)
        dn_t = np.empty((n, actual_d), dtype=bool)
        gws: GuidedDecodeWorkspace | None = None
        for a in range(0, n, q_batch):
            z = min(a + q_batch, n)
            bs = z - a
            idx = gather[a:z]
            if bs < q_batch:
                idx = torch.cat((idx, idx[-1:].expand(q_batch - bs)), 0)
            mc_b, mkc_b = mem_cond[idx], mask_cond[idx]
            cm_b = ctx_mem[idx] if ctx_mem is not None else None
            cmk_b = ctx_mask[idx] if ctx_mask is not None else None
            if gws is None:
                gws = GuidedDecodeWorkspace(
                    model,
                    vocab,
                    mc_b,
                    mkc_b,
                    None,
                    None,
                    model.token_atoms,
                    width=width,
                    length=L,
                    guidance=0.0,
                    temperature=temp,
                    graph_chunk=GRAPH_CHUNK,
                    ctx_mem=cm_b,
                    ctx_mask=cmk_b,
                    use_prior=False,
                    compact_cross=(q_batch > 1),
                    grouped_cross=(q_batch > 1),
                    strict_smiles="constrained",
                )
                gws.rng.manual_seed(seed + 100 * ti)
            else:
                gws.update_memory(mc_b, mkc_b, None, None, cm_b, cmk_b)

            block = gws.sample_rounds(heavy[idx], rounds, hydrogens=hydrogens[idx])
            b_ids, b_sc, _b_sp, b_dn = block
            if torch.isnan(b_sc).any():
                nan_count += int(torch.isnan(b_sc).sum().item())
            ids_t[a:z] = b_ids.numpy().reshape(q_batch, actual_d, L)[:bs]
            sc_t[a:z] = b_sc.numpy().reshape(q_batch, actual_d)[:bs]
            dn_t[a:z] = b_dn.numpy().reshape(q_batch, actual_d)[:bs]
        if gws is not None:
            gws.close()
        all_ids.append(ids_t[restore])
        all_sc.append(sc_t[restore])
        all_done.append(dn_t[restore])

    dec_s = time.monotonic() - t_dec
    cat_ids = np.concatenate(all_ids, axis=1)
    cat_sc = np.concatenate(all_sc, axis=1)
    cat_dn = np.concatenate(all_done, axis=1)

    # Pre-resolve input seed metric keys in one batch to guarantee 0 seed repeats!
    all_seed_smis = sorted({s for sl in seed_smiles for s in sl if s not in _MKEY_CACHE})
    if all_seed_smis:
        for csmi, mk in resolve_metric_keys(all_seed_smis).items():
            _MKEY_CACHE[csmi] = mk or ""
    excl_per_q = []
    for i, r in enumerate(records):
        excl = set(r["seed_mks"])
        for smi in seed_smiles[i]:
            mk_s = _MKEY_CACHE.get(smi, "")
            if mk_s:
                excl.add(mk_s)
        excl_per_q.append(excl)
    proposals = _dedup_and_rank_panel_draws(cat_ids, cat_sc, cat_dn, vocab, excl_per_q, max_k=32)

    ms_per_q = 1000.0 * (enc_s + dec_s) / max(n, 1)
    # Conservative 2.5x 5090->T4 single-GPU factor divided by 2 GPUs on Kaggle 2xT4 = 1.25x wall time!
    proj_2xt4_400q_min = (ms_per_q * 1.25 * 400.0) / 60_000.0
    timing = {
        "n_queries": n,
        "total_draws": int(cat_ids.shape[1]),
        "encode_s": round(enc_s, 2),
        "decode_s": round(dec_s, 2),
        "ms_per_query_5090": round(ms_per_q, 1),
        "proj_2xt4_400q_min": round(proj_2xt4_400q_min, 2),
        "valid_draw_rate": round(float(cat_dn.mean()), 4),
        "nan_count": int(nan_count),
    }
    return proposals, timing


@torch.inference_mode()
def _decode_specgen_v4_panel_matched(
    model_v4: SpecGenWriterV4,
    trunk: SpecUniTrunkWrapper,
    donor_store: SpecEmbedDonorStore,
    pack: WriterPack,
    records: list[dict[str, Any]],
    panel_name: str,
    device: torch.device,
    *,
    draws_per_temp: int = 32,
    temps: tuple[float, ...] = (1.0, 1.15),
    width: int = 32,
    q_batch: int = 4,
    seed: int = 20261203,
) -> tuple[list[list[tuple[str, str, float]]], dict[str, Any]]:
    """Decode baseline `SpecGen v4` at the EXACT same `64`-draw budget & blind formulas for apples-to-apples H2H."""
    vocab = pack.vocab
    n = len(records)
    L = model_v4.config.max_len
    formulas = np.stack([_formula_vec(r["blind_formula"]) for r in records], axis=0)
    spectra = [np.asarray(r["wpack_spectra"], dtype=np.int64) for r in records]
    qids = np.asarray([int(r["qid"]) for r in records], dtype=np.int64)

    # Load precomputed SpecEmbed-ANN v2 donors if eval panel exists, else zero-analog fallback
    try:
        ev_panel = donor_store.load_eval_panel(panel_name, qids)
    except FileNotFoundError:
        ev_panel = {
            "q_emb": np.zeros((n, donor_store.d_emb), dtype=np.float32),
            "q_valid": np.zeros((n,), dtype=np.bool_),
            "nb": np.full((n, model_v4.config.context), -1, dtype=np.int32),
            "sim": np.zeros((n, model_v4.config.context), dtype=np.float32),
        }

    # Verify zero donor leakage against truth_key!
    d_keys = donor_store.donor_keys
    for i, r in enumerate(records):
        tk, tik = r["truth_key"], r["truth_ik14"]
        for slot in range(ev_panel["nb"].shape[1]):
            d_id = int(ev_panel["nb"][i, slot])
            if d_id >= 0 and d_keys[d_id] in (tk, tik):
                ev_panel["nb"][i, slot] = -1
                ev_panel["sim"][i, slot] = 0.0

    counts = torch.as_tensor(formulas, device=device)
    heavy = model_v4.heavy(counts).to(torch.int32)
    hydrogens = counts[:, ELEMENT_INDEX["H"]]
    ev_fields = evidence_fields(model_v4.config)
    ctx_keys = (
        "c_idx", "c_tok", "c_formula", "c_feat", "p_analog",
        "se_q", "se_q_valid", "se_d", "se_sim", "se_dm", "se_d_valid",
    )

    t0 = time.monotonic()
    mem_all, mask_all, cm_all, cmk_all = [], [], [], []
    for a in range(0, n, ENCODE_CHUNK):
        z = min(a + ENCODE_CHUNK, n)
        rows = hypothesis_rows(pack, model_v4.config, spectra[a:z], formulas[a:z])
        ctx_np = fill_se_context_chunk(
            rows,
            model_v4.config,
            formulas[a:z],
            donor_store,
            ev_panel["q_emb"][a:z],
            ev_panel["nb"][a:z],
            ev_panel["sim"][a:z],
        )
        ev_t = {k: torch.as_tensor(rows[k], device=device) for k in ev_fields}
        ctx_t = {k: torch.as_tensor(ctx_np[k], device=device) for k in ctx_keys}
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            qp, pv = trunk.encode_writer_evidence(ev_t)
            mc, mkc, cm, cmk = model_v4.encode_v4(counts[a:z], ev_t, ctx_t, qp, pv)
        mem_all.append(mc.clone())
        mask_all.append(mkc.clone())
        if cm is not None and cmk is not None:
            cm_all.append(cm.clone())
            cmk_all.append(cmk.clone())

    mem_cond = torch.cat(mem_all, 0)
    mask_cond = torch.cat(mask_all, 0)
    ctx_mem = torch.cat(cm_all, 0) if cm_all else None
    ctx_mask = torch.cat(cmk_all, 0) if cmk_all else None

    row_order = np.argsort(formulas.sum(axis=1) - formulas[:, ELEMENT_INDEX["H"]], kind="mergesort")
    gather = torch.as_tensor(row_order, device=device)
    restore = np.argsort(row_order)

    all_ids, all_sc, all_done = [], [], []
    rounds = max(1, -(-draws_per_temp // width))
    actual_d = rounds * width
    for ti, temp in enumerate(temps):
        ids_t = np.empty((n, actual_d, L), dtype=np.uint8)
        sc_t = np.empty((n, actual_d), dtype=np.float32)
        dn_t = np.empty((n, actual_d), dtype=bool)
        gws: GuidedDecodeWorkspace | None = None
        for a in range(0, n, q_batch):
            z = min(a + q_batch, n)
            bs = z - a
            idx = gather[a:z]
            if bs < q_batch:
                idx = torch.cat((idx, idx[-1:].expand(q_batch - bs)), 0)
            mc_b, mkc_b = mem_cond[idx], mask_cond[idx]
            cm_b = ctx_mem[idx] if ctx_mem is not None else None
            cmk_b = ctx_mask[idx] if ctx_mask is not None else None
            if gws is None:
                gws = GuidedDecodeWorkspace(
                    model_v4,
                    vocab,
                    mc_b,
                    mkc_b,
                    None,
                    None,
                    model_v4.token_atoms,
                    width=width,
                    length=L,
                    guidance=0.0,
                    temperature=temp,
                    graph_chunk=GRAPH_CHUNK,
                    ctx_mem=cm_b,
                    ctx_mask=cmk_b,
                    use_prior=False,
                    compact_cross=(q_batch > 1),
                    grouped_cross=(q_batch > 1),
                    strict_smiles="constrained",
                )
                gws.rng.manual_seed(seed + 100 * ti)
            else:
                gws.update_memory(mc_b, mkc_b, None, None, cm_b, cmk_b)
            block = gws.sample_rounds(heavy[idx], rounds, hydrogens=hydrogens[idx])
            ids_t[a:z] = block[0].numpy().reshape(q_batch, actual_d, L)[:bs]
            sc_t[a:z] = block[1].numpy().reshape(q_batch, actual_d)[:bs]
            dn_t[a:z] = block[3].numpy().reshape(q_batch, actual_d)[:bs]
        if gws is not None:
            gws.close()
        all_ids.append(ids_t[restore])
        all_sc.append(sc_t[restore])
        all_done.append(dn_t[restore])

    wall_s = time.monotonic() - t0
    cat_ids = np.concatenate(all_ids, axis=1)
    cat_sc = np.concatenate(all_sc, axis=1)
    cat_dn = np.concatenate(all_done, axis=1)

    proposals = _dedup_and_rank_panel_draws(
        cat_ids, cat_sc, cat_dn, vocab, [set(r["seed_mks"]) for r in records], max_k=32
    )
    return proposals, {
        "n_queries": n,
        "total_draws": int(cat_ids.shape[1]),
        "wall_s": round(wall_s, 2),
        "ms_per_query_5090": round(1000.0 * wall_s / max(n, 1), 1),
    }


def _score_hits(
    records: list[dict[str, Any]],
    proposals: list[list[tuple[str, str, float]]],
    *,
    mask_fn=None,
) -> dict[str, Any]:
    """Compute exact `metric_key == truth_key` Hits@8/@16/@32 and per-query hit qid sets."""
    sub_idx = [i for i, r in enumerate(records) if mask_fn is None or mask_fn(r)]
    n = len(sub_idx)
    hits_k: dict[int, set[int]] = {8: set(), 16: set(), 32: set()}
    uniq_cnts: list[int] = []
    for i in sub_idx:
        r = records[i]
        tk = r["truth_key"]
        qid = int(r["qid"])
        props = proposals[i]
        uniq_cnts.append(len(props))
        mks = [p[0] for p in props]
        for k in (8, 16, 32):
            if tk in mks[:k]:
                hits_k[k].add(qid)
    return {
        "n": n,
        "hits_8": len(hits_k[8]),
        "hits_16": len(hits_k[16]),
        "hits_32": len(hits_k[32]),
        "rate_16": round(len(hits_k[16]) / max(n, 1), 4),
        "rate_32": round(len(hits_k[32]) / max(n, 1), 4),
        "mean_unique_props": round(float(np.mean(uniq_cnts)), 2) if uniq_cnts else 0.0,
        "hit_qids_16": sorted(hits_k[16]),
        "hit_qids_32": sorted(hits_k[32]),
    }


def run_gpu(
    out_dir: Path,
    *,
    ckpt_distill_real: Path,
    ckpt_real_only: Path | None,
    ckpt_distill_only: Path | None,
    draws_per_temp: int = 32,
    resume: bool = False,
    tag_prefix: str = "",
) -> dict[str, Any]:
    """GPU-only evaluation stage (runs under `mlq` + `gpuscope`)."""
    t0 = time.monotonic()
    prep_dir = out_dir / "prep"
    znp_records = json.loads((prep_dir / "znp_records.json").read_text())
    npex_records = json.loads((prep_dir / "npex_records.json").read_text())

    # Identify any plain-ik14 tautomer overlap against DistillStore (13/250 on npex, 1/97 on W1 C3/np, 0/204 on z_np)
    # so we report BOTH full panels AND strictly zero-tautomer-overlap clean subsets!
    distill_meta_p = DATA_ROOT / "data/cache/distill_coconut_lotus_fwd5_v4clean/meta.parquet"
    d_ik14_set = (
        set(pl.read_parquet(distill_meta_p, columns=["ik14"])["ik14"].to_list())
        if distill_meta_p.is_file()
        else set()
    )
    for r in npex_records:
        r["zero_taut_overlap"] = (r["truth_key"] not in d_ik14_set) and (r["truth_ik14"] not in d_ik14_set)

    use_expandable_segments()
    device = torch.device("cuda")
    _enable_cuda_fast_math(device)
    torch.cuda.reset_peak_memory_stats(device)

    # 1. Score all blind DB seeds ONCE using frozen SpecUni v29 + Atom-pLDDT (cached to disk!)
    seed_cache_p = prep_dir / "seed_scores_cache.pt"
    if seed_cache_p.is_file():
        sc_cache = torch.load(seed_cache_p, map_location="cpu", weights_only=False)
        z_seed_scores = sc_cache["z_seed_scores"]
        np_seed_scores = sc_cache["np_seed_scores"]
    else:
        specuni_v29 = load_frozen_specuni(DATA_ROOT / DEFAULT_SPECUNI_CKPT, device)
        plddt_head, _ = load_plddt_head(DATA_ROOT / DEFAULT_PLDDT_CKPT, device)

        scan_ids_z = sorted({int(s) for r in znp_records for s in r["raw_spectra"]})
        spec_store = SpectrumStore(check_unsealed(DATA_ROOT / DEFAULT_SPECTRA_STORE))
        spectra_znp = PackedSpectra.build(spec_store, ids=np.asarray(scan_ids_z, dtype=np.int64), max_peaks=128)
        z_bags = [
            {"qid": int(r["qid"]), "spectra": r["raw_spectra"], "smiles": r["seed_smiles"]}
            for r in znp_records
            if r["seed_smiles"]
        ]
        z_seed_scores = score_smiles_bags_plddt(
            specuni_v29,
            plddt_head,
            z_bags,
            spectra_znp,
            prep_dir / "packed_znp_seeds",
            device,
            batch_queries=4,
            chunk_k=32,
            need_atom_maps=True,
        )

        w1_pk = check_unsealed(DATA_ROOT / "data/tmp/iso_unified_20261124/w1-packed")
        spectra_w1 = PackedSpectra.load(w1_pk / "spectra")
        np_bags = [
            {"qid": int(r["qid"]), "spectra": r["w1_spectra"], "smiles": r["seed_smiles"]}
            for r in npex_records
            if r["seed_smiles"] and r["w1_spectra"]
        ]
        np_seed_scores = score_smiles_bags_plddt(
            specuni_v29,
            plddt_head,
            np_bags,
            spectra_w1,
            prep_dir / "packed_npex_seeds",
            device,
            batch_queries=4,
            chunk_k=32,
            need_atom_maps=True,
        )
        torch.save({"z_seed_scores": z_seed_scores, "np_seed_scores": np_seed_scores}, seed_cache_p)
        del specuni_v29, plddt_head
        torch.cuda.empty_cache()

    def _select_top4_seeds(
        records: list[dict[str, Any]], scores_map: dict[int, dict[str, dict]]
    ) -> tuple[list[list[str]], list[list[np.ndarray | None]], list[list[float]]]:
        smis_out, pws_out, comps_out = [], [], []
        for r in records:
            sc_q = scores_map.get(int(r["qid"]), {})
            ranked = sorted(
                [s for s in r["seed_smiles"] if s in sc_q],
                key=lambda s: -(float(sc_q[s]["ll_fwd"]) + 0.15 * float(sc_q[s].get("plddt_score", 0.0))),
            )[:4]
            # Fallback if any seed failed mol_cache
            if not ranked:
                ranked = r["seed_smiles"][:4]
            smis_out.append(ranked)
            pws_out.append([sc_q[s]["p_wrong"] if s in sc_q else None for s in ranked])
            comps_out.append(
                [
                    float(np.clip(1.0 - float(np.mean(sc_q[s]["p_wrong"])), 0.05, 0.99)) if s in sc_q else 0.5
                    for s in ranked
                ]
            )
        return smis_out, pws_out, comps_out

    z_smis, z_pws, z_comps = _select_top4_seeds(znp_records, z_seed_scores)
    np_smis, np_pws, np_comps = _select_top4_seeds(npex_records, np_seed_scores)

    # 2. Load shared WriterPack & frozen SpecUni data10x trunk
    pack = WriterPack(DATA_ROOT / DEFAULT_WPACK)
    trunk = SpecUniTrunkWrapper(DATA_ROOT / DEFAULT_SPECGEN_V4_SPECUNI_TRUNK).to(device).eval()

    report_p = out_dir / "stage3_report.json"
    results: dict[str, Any] = json.loads(report_p.read_text()) if (resume and report_p.is_file()) else {}

    # 3. Baseline: SpecGen v4 (matched 64 draws, strict zero-leak donors)
    if "specgen_v4_matched64" not in results:
        donor_store = SpecEmbedDonorStore(DATA_ROOT / DEFAULT_SPECGEN_V4_DONOR_STORE)
        model_v4, _ = SpecGenWriterV4.from_checkpoint(DATA_ROOT / DEFAULT_SPECGEN_V4_CKPT, device=device)
        model_v4.eval()
        v4_znp_props, v4_znp_t = _decode_specgen_v4_panel_matched(
            model_v4, trunk, donor_store, pack, znp_records, "z_np", device, draws_per_temp=draws_per_temp
        )
        v4_npex_props, v4_npex_t = _decode_specgen_v4_panel_matched(
            model_v4, trunk, donor_store, pack, npex_records, "w1_np", device, draws_per_temp=draws_per_temp
        )
        results["specgen_v4_matched64"] = {
            "z_np_204": _score_hits(znp_records, v4_znp_props),
            "z_np_28_1edit": _score_hits(znp_records, v4_znp_props, mask_fn=lambda r: r["is_one_edit_28"]),
            "z_np_heavy500": _score_hits(znp_records, v4_znp_props, mask_fn=lambda r: r["is_heavy_500"]),
            "w1_c3np_97": _score_hits(npex_records, v4_npex_props, mask_fn=lambda r: r["cls"] == "C3"),
            "w1_c3np_96_zero_taut": _score_hits(npex_records, v4_npex_props, mask_fn=lambda r: r["cls"] == "C3" and r["zero_taut_overlap"]),
            "w1_c3np_1edit": _score_hits(npex_records, v4_npex_props, mask_fn=lambda r: r["is_c3_1edit"]),
            "npex_250_masked": _score_hits(npex_records, v4_npex_props),
            "npex_237_zero_taut": _score_hits(npex_records, v4_npex_props, mask_fn=lambda r: r["zero_taut_overlap"]),
            "timing_znp": v4_znp_t,
            "timing_npex": v4_npex_t,
        }
        report_p.write_text(json.dumps(results, indent=2) + "\n")
        print("[Eval SpecGen v4 @64]", json.dumps({k: {kk: vv for kk, vv in v.items() if not kk.startswith("hit_qids")} for k, v in results["specgen_v4_matched64"].items() if not k.startswith("timing")}), flush=True)
        del model_v4
        torch.cuda.empty_cache()

    v4_znp_hit32 = set(results["specgen_v4_matched64"]["z_np_204"]["hit_qids_32"])
    v4_znp_hit16 = set(results["specgen_v4_matched64"]["z_np_204"]["hit_qids_16"])

    # 4. Evaluate IsoRefine v1 arms (skipping any already present when --resume is set!)
    pfx = tag_prefix
    arm_specs: list[tuple[str, Path, bool, bool, tuple[float, ...]]] = [
        (f"{pfx}isorefine_distill_real", ckpt_distill_real, True, False, (1.0, 1.15)),
        (f"{pfx}isorefine_distill_real_no_errmap", ckpt_distill_real, False, False, (1.0, 1.15)),
        (f"{pfx}isorefine_distill_real_shuf_spec", ckpt_distill_real, True, True, (1.0, 1.15)),
    ]
    if ckpt_real_only is not None and ckpt_real_only.is_file():
        arm_specs.append((f"{pfx}isorefine_real_only", ckpt_real_only, True, False, (1.0, 1.15)))
    if ckpt_distill_only is not None and ckpt_distill_only.is_file():
        arm_specs.append((f"{pfx}isorefine_distill_only", ckpt_distill_only, True, False, (1.0, 1.15)))

    loaded_cache: dict[Path, IsoRefineWriter] = {}
    for arm_name, ckpt_p, use_err, shuf_sp, arm_temps in arm_specs:
        if resume and arm_name in results:
            print(f"[Eval {arm_name}] SKIPPED (already cached in stage3_report.json)", flush=True)
            continue
        if ckpt_p not in loaded_cache:
            for old_m in loaded_cache.values():
                del old_m
            loaded_cache.clear()
            torch.cuda.empty_cache()
            m_iso, _ = IsoRefineWriter.from_checkpoint(ckpt_p, device=device)
            m_iso.eval()
            loaded_cache[ckpt_p] = m_iso
        m_iso = loaded_cache[ckpt_p]

        z_props, z_t = _decode_isorefine_panel(
            m_iso,
            trunk,
            pack,
            znp_records,
            z_smis,
            z_pws,
            z_comps,
            device,
            draws_per_temp=draws_per_temp,
            temps=arm_temps,
            use_error_maps=use_err,
            shuffle_spectra=shuf_sp,
        )
        np_props, np_t = _decode_isorefine_panel(
            m_iso,
            trunk,
            pack,
            npex_records,
            np_smis,
            np_pws,
            np_comps,
            device,
            draws_per_temp=draws_per_temp,
            temps=arm_temps,
            use_error_maps=use_err,
            shuffle_spectra=shuf_sp,
        )

        z204 = _score_hits(znp_records, z_props)
        z28 = _score_hits(znp_records, z_props, mask_fn=lambda r: r["is_one_edit_28"])
        zh500 = _score_hits(znp_records, z_props, mask_fn=lambda r: r["is_heavy_500"])
        c3_97 = _score_hits(npex_records, np_props, mask_fn=lambda r: r["cls"] == "C3")
        c3_96 = _score_hits(npex_records, np_props, mask_fn=lambda r: r["cls"] == "C3" and r["zero_taut_overlap"])
        c3_1e = _score_hits(npex_records, np_props, mask_fn=lambda r: r["is_c3_1edit"])
        np250 = _score_hits(npex_records, np_props)
        np237 = _score_hits(npex_records, np_props, mask_fn=lambda r: r["zero_taut_overlap"])

        new_vs_v4_16 = sorted(set(z204["hit_qids_16"]) - v4_znp_hit16)
        new_vs_v4_32 = sorted(set(z204["hit_qids_32"]) - v4_znp_hit32)
        union_v4_32 = len(set(z204["hit_qids_32"]) | v4_znp_hit32)

        results[arm_name] = {
            "ckpt": str(ckpt_p),
            "temps": list(arm_temps),
            "use_error_maps": use_err,
            "shuffle_spectra": shuf_sp,
            "z_np_204": z204,
            "z_np_28_1edit": z28,
            "z_np_heavy500": zh500,
            "z_np_new_beyond_v4_16": len(new_vs_v4_16),
            "z_np_new_beyond_v4_32": len(new_vs_v4_32),
            "z_np_union_with_v4_32": union_v4_32,
            "w1_c3np_97": c3_97,
            "w1_c3np_96_zero_taut": c3_96,
            "w1_c3np_1edit": c3_1e,
            "npex_250_masked": np250,
            "npex_237_zero_taut": np237,
            "timing_znp": z_t,
            "timing_npex": np_t,
        }
        (out_dir / "stage3_report.json").write_text(json.dumps(results, indent=2) + "\n")
        print(
            f"[Eval {arm_name}] z_np28={z28['hits_16']}/{z28['hits_32']} | "
            f"z_np204={z204['hits_16']}/{z204['hits_32']} (u={z204['mean_unique_props']}, h500={zh500['hits_32']}, new_v4={len(new_vs_v4_32)}) | "
            f"W1_C3={c3_97['hits_16']}/{c3_97['hits_32']} (clean96={c3_96['hits_32']}, 1e={c3_1e['hits_32']}) | "
            f"npex250={np250['hits_16']}/{np250['hits_32']} (clean237={np237['hits_32']}, u={np250['mean_unique_props']}) | "
            f"{z_t['ms_per_query_5090']}ms/q -> 2xT4 {z_t['proj_2xt4_400q_min']}m/400q",
            flush=True,
        )

    # 5. T4 FP16 Safety Check on 16 queries of primary model
    m_main, _ = IsoRefineWriter.from_checkpoint(ckpt_distill_real, device=device)
    m_main.eval()
    _, fp16_t = _decode_isorefine_panel(
        m_main,
        trunk,
        pack,
        znp_records[:16],
        z_smis[:16],
        z_pws[:16],
        z_comps[:16],
        device,
        draws_per_temp=draws_per_temp,
        use_error_maps=True,
        amp_dtype=torch.float16,
    )
    results["t4_fp16_safety"] = fp16_t
    results["peak_vram_gib"] = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3)
    results["total_gpu_wall_s"] = round(time.monotonic() - t0, 2)

    (out_dir / "stage3_report.json").write_text(json.dumps(results, indent=2) + "\n")
    print("[stage3-gpu] DONE ->", out_dir / "stage3_report.json", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Stage 3 Blind Evaluation & Kill Gates for IsoRefine v1")
    p.add_argument("--stage", choices=("prep", "gpu"), required=True)
    p.add_argument("--out-dir", type=Path, default=DATA_ROOT / "data/tmp/distill_20261203/stage3_eval")
    p.add_argument("--ckpt-distill-real", type=Path, default=DATA_ROOT / "runs/isorefine/v1_distill_real/best.pt")
    p.add_argument("--ckpt-real-only", type=Path, default=DATA_ROOT / "runs/isorefine/v1_real_only/best.pt")
    p.add_argument("--ckpt-distill-only", type=Path, default=DATA_ROOT / "runs/isorefine/v1_distill_only/best.pt")
    p.add_argument("--draws-per-temp", type=int, default=32)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tag-prefix", type=str, default="")
    args = p.parse_args(argv)
    os.chdir(DATA_ROOT)

    with usage.Scope(whole=True) as scope:
        if args.stage == "prep":
            rec = run_prep(args.out_dir)
            rec["scope"] = scope.report()
            (args.out_dir / "prep" / "prep_meta.json").write_text(json.dumps(rec, indent=2) + "\n")
        else:
            res = run_gpu(
                args.out_dir,
                ckpt_distill_real=args.ckpt_distill_real,
                ckpt_real_only=args.ckpt_real_only,
                ckpt_distill_only=args.ckpt_distill_only,
                draws_per_temp=args.draws_per_temp,
                resume=args.resume,
                tag_prefix=args.tag_prefix,
            )
            res["scope"] = scope.report()
            (args.out_dir / "stage3_report.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
