from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from casmi.core.chem import metric_key, normalize_adduct_alias
from casmi.models.generate import edit_beam, switch
from casmi.pipeline.crossfit import ROOT

_M1_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=2048)


def _atom_env_counts(mol: Chem.Mol) -> tuple[Counter[int], dict[int, set[int]]]:
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    _M1_GEN.GetSparseCountFingerprint(mol, additionalOutput=ao)
    info = ao.GetBitInfoMap()
    counts: Counter[int] = Counter()
    atom_bits: dict[int, set[int]] = {}
    for bit_id, occs in info.items():
        counts[bit_id] = len(occs)
        for atom_idx, _rad in occs:
            atom_bits.setdefault(atom_idx, set()).add(bit_id)
    return counts, atom_bits


def changed_parent_atoms(parent_mol: Chem.Mol, parent_counts: Counter[int], parent_atom_bits: dict[int, set[int]], child_smi: str) -> list[int]:
    cmol = Chem.MolFromSmiles(child_smi)
    if cmol is None:
        return []
    c_counts = _M1_GEN.GetSparseCountFingerprint(cmol).GetNonzeroElements()
    lost_bits = {b for b, cnt in parent_counts.items() if cnt > c_counts.get(b, 0)}
    if not lost_bits:
        return []
    n_atoms = parent_mol.GetNumAtoms()
    touched = [a for a in range(n_atoms) if parent_atom_bits.get(a, set()) & lost_bits]
    return touched


def score_children_shift_sites(
    parent_smi: str,
    child_smis: list[str],
    q_peaks: np.ndarray,
    d_peaks: np.ndarray,
    q_pmz: float,
    delta_m: float,
    q_adduct: str,
    d_adduct: str,
) -> np.ndarray:
    n = len(child_smis)
    out = np.zeros(n, dtype=np.float32)
    if n == 0 or not parent_smi:
        return out
    graph = edit_beam.parent_graph(parent_smi)
    pmol = Chem.MolFromSmiles(parent_smi)
    if graph is None or pmol is None or len(graph) != pmol.GetNumAtoms():
        return out
    sites = edit_beam.shift_sites(graph, q_peaks, d_peaks, q_pmz, delta_m, q_adduct, d_adduct)
    if not np.any(sites != 0.0):
        return out
    p_counts, p_atom_bits = _atom_env_counts(pmol)
    for i, csmi in enumerate(child_smis):
        touched = changed_parent_atoms(pmol, p_counts, p_atom_bits, csmi)
        if touched:
            out[i] = float(sites[np.asarray(touched, dtype=np.int64)].mean())
    return out


def expand_graph_switches(
    seed_smiles: list[str],
    ref_smiles: list[str],
    *,
    max_per_seed: int = 12,
    max_out: int = 48,
    max_atoms: int = 38,
) -> list[tuple[str, str]]:
    refs = edit_beam.graph_refs(ref_smiles[:12] if ref_smiles else seed_smiles[:4])
    seen_smi: set[str] = set()
    out: list[tuple[str, str]] = []
    for smi in seed_smiles:
        if not smi or len(smi) > 100:
            continue
        g = edit_beam.parent_graph(smi)
        if g is None or len(g) < 5 or len(g) > max_atoms:
            continue
        parent_id = int(switch.wl_hash(g.element, g.hs, g.bonds))
        sw, hashes, sim, _ = switch.expand(g.element, g.hs, g.bonds, refs)
        if len(sw) == 0:
            continue
        order = np.argsort(-sim, kind="stable")
        seen_h = {parent_id}
        emitted = 0
        for idx in order.tolist():
            h = int(hashes[idx])
            if h in seen_h:
                continue
            seen_h.add(h)
            ok, bonds, hs = switch.apply_switch(g.bonds, g.hs, *sw[idx, 3:])
            if not ok:
                continue
            csmi = switch.to_smiles(switch.Graph(g.element, hs, bonds))
            if not csmi or csmi == smi or csmi in seen_smi:
                continue
            seen_smi.add(csmi)
            out.append((csmi, "switch"))
            emitted += 1
            if emitted >= max_per_seed or len(out) >= max_out:
                break
        if len(out) >= max_out:
            break
    return out


def route_group(route: str) -> str:
    head = route.split(":", 1)[0]
    if head in ("pc1",):
        return "pc1"
    if head in ("pc2",):
        return "pc2"
    if head in ("coco", "coco2", "cocoscaf"):
        return "coco"
    if head in ("spec", "spec2"):
        return "spec"
    if head in ("c3_writer", "wref"):
        return "c3_writer"
    if head in ("pcmove", "pcswitch", "move", "switch", "gmove"):
        return "iso"
    if head == "exchange":
        return "exch"
    if head == "couple":
        return "cpl"
    if head == "dcouple":
        return "dcpl"
    if head == "pms3":
        return "pms3"
    return head or "other"


_GROUP_QUOTA_ORDER: tuple[tuple[str, int], ...] = (
    ("c3_writer", 24),
    ("pms3", 20),
    ("pc1", 20),
    ("pc2", 12),
    ("spec", 12),
    ("dcpl", 8),
    ("cpl", 8),
    ("exch", 8),
    ("coco", 8),
    ("iso", 10),
)
_PROTECTED_QUOTAS: frozenset[str] = frozenset(("c3_writer", "pms3"))


def select_stratified_topk(
    scores: np.ndarray,
    routes: list[str],
    *,
    max_gen: int = 192,
    quota_gen: int | None = None,
    min_per_group: int = 28,
    group_scores: dict[str, np.ndarray] | None = None,
    sort_by_score: bool = True,
) -> np.ndarray:
    n = len(scores)
    eff_quota_gen = max_gen if quota_gen is None else min(max_gen, max(1, int(quota_gen)))
    if n <= eff_quota_gen:
        return np.argsort(-scores, kind="stable")
    order = np.argsort(-scores, kind="stable")
    selected: list[int] = []
    chosen: set[int] = set()
    by_grp: dict[str, list[int]] = {}
    for idx in order.tolist():
        grp = route_group(routes[idx])
        by_grp.setdefault(grp, []).append(idx)
    g_ovr = group_scores or {}
    prot_scale = min(1.0, eff_quota_gen / 96.0)
    prot_alloc: dict[str, int] = {}
    for g, q in _GROUP_QUOTA_ORDER:
        if g in by_grp and g in _PROTECTED_QUOTAS:
            if g == "c3_writer":
                prot_alloc[g] = max(1, min(min_per_group, eff_quota_gen // 2, 24))
            else:
                prot_alloc[g] = max(1, min(min_per_group, int(round(q * prot_scale))))
    other_grps: list[tuple[str, int]] = []
    seen_g: set[str] = set(prot_alloc.keys())
    for g, q in _GROUP_QUOTA_ORDER:
        if g in by_grp and g not in seen_g:
            other_grps.append((g, min(q, min_per_group)))
            seen_g.add(g)
    for g in sorted(by_grp):
        if g not in seen_g:
            other_grps.append((g, min(6, min_per_group)))
    prot_used = sum(min(prot_alloc[g], len(by_grp[g])) for g in prot_alloc)
    other_raw = sum(q for _, q in other_grps)
    other_cap = max(0, int(0.80 * eff_quota_gen) - prot_used)
    other_scale = min(1.0, other_cap / max(other_raw, 1)) if other_raw > 0 else 1.0
    ordered_grps: list[tuple[str, int]] = []
    for g, _ in _GROUP_QUOTA_ORDER:
        if g in prot_alloc:
            ordered_grps.append((g, prot_alloc[g]))
    for g, q in other_grps:
        ordered_grps.append((g, max(1, int(q * other_scale))))
    for grp, quota in ordered_grps:
        idxs = by_grp[grp]
        if grp in g_ovr:
            gs = g_ovr[grp]
            idxs = sorted(idxs, key=lambda i: -float(gs[i]))
        for idx in idxs[:quota]:
            if idx not in chosen and len(selected) < max_gen:
                chosen.add(idx)
                selected.append(idx)
    for idx in order.tolist():
        if len(selected) >= max_gen:
            break
        if idx not in chosen:
            chosen.add(idx)
            selected.append(idx)
    if sort_by_score:
        selected.sort(key=lambda i: -float(scores[i]))
    return np.asarray(selected, dtype=np.int64)


def load_ref_spectra_by_key(
    keys: set[str],
    *,
    train_path: Path = ROOT / "data/raw/competition/train.parquet",
    use_extlib: bool = True,
    analog_index: object | None = None,
    removed_rows: np.ndarray | None = None,
    removed_keys: set[str] | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    if not keys:
        return {}
    if analog_index is not None:
        rem_set = (
            {int(r) for r in np.asarray(removed_rows, dtype=np.int64).tolist()}
            if (removed_rows is not None and len(removed_rows) > 0)
            else None
        )
        rem_keys = set(removed_keys) if removed_keys else None
        ref_smiles: dict[str, str] = getattr(analog_index, "ref_smiles", {})
        best_mem: dict[tuple[str, str], tuple[int, np.ndarray]] = {}
        for pidx in getattr(analog_index, "by_pol", {}).values():
            n_rep = len(pidx.keys)
            for j in range(n_rep):
                rk = str(pidx.keys[j])
                ik = str(pidx.ik14s[j])
                matched = rk if rk in keys else (ik if ik in keys else "")
                if not matched:
                    continue
                if rem_set is not None and int(pidx.row_ids[j]) in rem_set:
                    continue
                if rem_keys is not None:
                    if rk in rem_keys or ik in rem_keys:
                        continue
                    rsmi = ref_smiles.get(rk) or ref_smiles.get(ik, "")
                    if rsmi:
                        mk = metric_key(rsmi)
                        mk_s = mk.decode("utf-8") if isinstance(mk, bytes) else str(mk or "")
                        if mk_s and mk_s in rem_keys:
                            continue
                a = int(pidx.off[j])
                b = int(pidx.off[j + 1])
                n_pk = b - a
                if n_pk < 3:
                    continue
                add_raw = str(pidx.adducts[j] or "")
                add_norm = normalize_adduct_alias(add_raw) or add_raw
                arr = np.column_stack(
                    [np.asarray(pidx.mz[a:b], dtype=np.float64), np.asarray(pidx.inten[a:b], dtype=np.float64)]
                )
                prev = best_mem.get((matched, add_norm))
                if prev is None or n_pk > prev[0]:
                    best_mem[(matched, add_norm)] = (n_pk, arr)
                if add_raw != add_norm:
                    prev_raw = best_mem.get((matched, add_raw))
                    if prev_raw is None or n_pk > prev_raw[0]:
                        best_mem[(matched, add_raw)] = (n_pk, arr)
        return {k: v[1] for k, v in best_mem.items()}
    if not train_path.is_file():
        return {}
    struct = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "train_ik14s"])
    ik_to_key: dict[str, str] = {}
    for k, tiks in zip(struct["key"].to_list(), struct["train_ik14s"].to_list(), strict=True):
        ks = str(k)
        if ks in keys:
            ik_to_key[ks] = ks
            for t in tiks or []:
                if t:
                    ik_to_key[str(t)] = ks
    best: dict[tuple[str, str], tuple[int, np.ndarray]] = {}
    if ik_to_key:
        wanted_iks = list(ik_to_key.keys())
        df = (
            pl.scan_parquet(train_path)
            .select(["inchikey", "adduct", "ms2_mzs", "ms2_normalized_intensities"])
            .with_columns(pl.col("inchikey").str.slice(0, 14).alias("ik14"))
            .filter(pl.col("ik14").is_in(wanted_iks))
            .collect()
        )
        for row in df.iter_rows(named=True):
            rk = ik_to_key.get(str(row["ik14"]))
            if rk is None:
                continue
            add = str(row["adduct"] or "")
            mzs = row["ms2_mzs"] or []
            ints = row["ms2_normalized_intensities"] or []
            n_pk = min(len(mzs), len(ints))
            if n_pk < 3:
                continue
            prev = best.get((rk, add))
            if prev is None or n_pk > prev[0]:
                arr = np.column_stack(
                    [np.asarray(mzs[:n_pk], dtype=np.float64), np.asarray(ints[:n_pk], dtype=np.float64)]
                )
                best[(rk, add)] = (n_pk, arr)

    if use_extlib:
        found_keys = {k for k, _ in best}
        missing = keys - found_keys
        if missing:
            canon_cache: dict[str, str] = {}
            cache_p = ROOT / "data/tmp/crossfit_20261212/extlib_canon_keys_v1.parquet"
            if cache_p.is_file():
                cdf = pl.read_parquet(cache_p)
                canon_cache = dict(zip(cdf["raw_ik14"].to_list(), cdf["canon_key"].to_list(), strict=True))
            gnps_dir = ROOT / "data/tmp/public_nb532_ds/casmi26-extlib-gnps-full"
            if (gnps_dir / "ext_meta.parquet").is_file():
                gmeta = pl.read_parquet(gnps_dir / "ext_meta.parquet", columns=["inchikey14", "adduct"])
                gmz = np.load(gnps_dir / "ext_mz.npy", mmap_mode="r")
                gin = np.load(gnps_dir / "ext_in.npy", mmap_mode="r")
                g_iks = gmeta["inchikey14"].fill_null("").to_list()
                g_adds = gmeta["adduct"].fill_null("").to_list()
                for row_i, (ik, add) in enumerate(zip(g_iks, g_adds, strict=True)):
                    if not ik:
                        continue
                    rk = ik_to_key.get(ik) or canon_cache.get(ik, ik)
                    if rk not in missing:
                        continue
                    m_row = np.asarray(gmz[row_i], dtype=np.float64)
                    i_row = np.asarray(gin[row_i], dtype=np.float64)
                    nz = (m_row > 0.0) & (i_row > 0.0)
                    n_pk = int(nz.sum())
                    if n_pk < 3:
                        continue
                    prev = best.get((rk, add))
                    if prev is None or n_pk > prev[0]:
                        best[(rk, add)] = (n_pk, np.column_stack([m_row[nz], i_row[nz]]))
    return {k: v[1] for k, v in best.items()}


def score_bag_shift_sites(
    q_scans: list[dict],
    child_smis: list[str],
    parent_smis: list[str],
    parent_keys: list[str],
    parent_dms: list[float],
    ref_spectra: dict[tuple[str, str], np.ndarray],
) -> np.ndarray:
    n = len(child_smis)
    out = np.zeros(n, dtype=np.float32)
    if n == 0 or not q_scans or not ref_spectra:
        return out
    best_q_by_add: dict[str, tuple[int, np.ndarray, float]] = {}
    for sc in q_scans:
        add = str(sc.get("adduct") or "")
        mzs = sc.get("mz")
        ints = sc.get("intensity")
        pmz = float(sc.get("precursor_mz", float("nan")))
        if mzs is None or ints is None or not np.isfinite(pmz):
            continue
        n_pk = min(len(mzs), len(ints))
        if n_pk < 3:
            continue
        prev = best_q_by_add.get(add)
        if prev is None or n_pk > prev[0]:
            arr = np.column_stack(
                [np.asarray(mzs[:n_pk], dtype=np.float64), np.asarray(ints[:n_pk], dtype=np.float64)]
            )
            best_q_by_add[add] = (n_pk, arr, pmz)
    if not best_q_by_add:
        return out

    groups: dict[tuple[str, str, float], list[int]] = {}
    for i in range(n):
        ps = parent_smis[i]
        pk = parent_keys[i]
        dm = parent_dms[i]
        if ps and pk and np.isfinite(dm) and abs(dm) >= 0.5:
            groups.setdefault((ps, pk, round(float(dm), 4)), []).append(i)

    for (ps, pk, dm), idxs in groups.items():
        matched_add = ""
        for add in best_q_by_add:
            if (pk, add) in ref_spectra:
                matched_add = add
                break
        if not matched_add:
            continue
        _, q_peaks, q_pmz = best_q_by_add[matched_add]
        d_peaks = ref_spectra[(pk, matched_add)]
        sc_vals = score_children_shift_sites(
            ps,
            [child_smis[i] for i in idxs],
            q_peaks,
            d_peaks,
            q_pmz,
            dm,
            matched_add,
            matched_add,
        )
        for i, val in zip(idxs, sc_vals.tolist(), strict=True):
            out[i] = float(val)
    return out
