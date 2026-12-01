"""Streaming V4-clean 235k-owner multi-scan bag generator for SpecUni-10xData.

Reuses existing precomputed `switch-pack/packed` (3.54M fragment graphs, ZERO RDKit!)
and `data/e2s/kmine2/spectra` (1.90M kept scans) under strictest V4 zero-exposure closure
(`casmi.treecross.bienc._build_strict_v4_blocked`: 77,019 blocked keys, 29,229 blocked owners,
477,600 blocked copy scans + CLEAN_SERIES).

Yields ~235k strictly V4-clean positive owners (~16.3x more structures than `lists-s3-strict`'s
14.4k positive bags) with 1.58M clean scans, hard same-formula (corpus-vs-corpus + DB universe)
and 10-ppm mass-matched cross-formula negatives, plus calibrated ABSENT bags for Head 4.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from casmi.data.domains import DOMAINS
from casmi.e2s.kpack import PackedSpectra
from casmi.specuni.data import DOMAIN_REBALANCE_WEIGHTS, ROOT


def _hash_key64(key: str) -> int:
    """Deterministic 64-bit signed integer hash of a metric_key for fast in-bag deduplication."""
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


def _hash_keys_array(keys: list[str]) -> np.ndarray:
    """Vectorized-friendly conversion of string keys to int64 hashes."""
    out = np.empty(len(keys), dtype=np.int64)
    h = hashlib.blake2b
    ib = int.from_bytes
    for i, k in enumerate(keys):
        out[i] = ib(h(k.encode("utf-8"), digest_size=8).digest(), "little", signed=True)
    return out


def compute_same_formula_weights(
    base_weights: np.ndarray,
    owner_n_sf: np.ndarray,
    *,
    min_same_formula: int = 0,
    same_formula_weight_target: int = 0,
) -> np.ndarray:
    """Apply same-formula-rich weighting and optional minimum isomer threshold, normalized to mean 1.0 over active owners."""
    w = np.asarray(base_weights, dtype=np.float64).copy()
    n_sf = np.asarray(owner_n_sf, dtype=np.int64)
    if same_formula_weight_target > 0:
        w *= np.minimum(n_sf, int(same_formula_weight_target)) / float(same_formula_weight_target)
    if min_same_formula > 0:
        w[n_sf < int(min_same_formula)] = 0.0
    active = w > 0.0
    if np.any(active):
        w /= float(w[active].mean())
    return w


def _build_group_csr(
    groups: np.ndarray,
    rows: np.ndarray,
    key_hashes: np.ndarray,
) -> tuple[dict[int, int], np.ndarray, np.ndarray, np.ndarray]:
    """Build compact CSR arrays indexed by `grp_to_idx[group]` for O(1) same-formula rival lookup."""
    if len(groups) == 0:
        return {}, np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64)
    order = np.argsort(groups, kind="mergesort")
    g_s = groups[order]
    r_s = rows[order].astype(np.int32, copy=False)
    kh_s = key_hashes[order].astype(np.int64, copy=False)
    uniq_g, counts = np.unique(g_s, return_counts=True)
    off = np.zeros(len(uniq_g) + 1, dtype=np.int64)
    np.cumsum(counts, out=off[1:])
    grp_to_idx = {int(g): idx for idx, g in enumerate(uniq_g.tolist())}
    return grp_to_idx, off, r_s, kh_s


class V4ExpandedBagSource:
    """In-memory (~130 MB) streaming bag generator over 235k strictly V4-clean owners + 3.0M unblocked rivals."""

    def __init__(
        self,
        *,
        owner_row: np.ndarray,
        owner_group: np.ndarray,
        owner_mass: np.ndarray,
        owner_kh: np.ndarray,
        owner_mol_id: np.ndarray,
        owner_scan_off: np.ndarray,
        owner_scans: np.ndarray,
        owner_scan_add: np.ndarray,
        owner_weights: np.ndarray,
        corp_grp_map: dict[int, int],
        corp_grp_off: np.ndarray,
        corp_grp_rows: np.ndarray,
        corp_grp_kh: np.ndarray,
        univ_grp_map: dict[int, int],
        univ_grp_off: np.ndarray,
        univ_grp_rows: np.ndarray,
        univ_grp_kh: np.ndarray,
        mass_sorted_mass: np.ndarray,
        mass_sorted_row: np.ndarray,
        mass_sorted_grp: np.ndarray,
        mass_sorted_kh: np.ndarray,
        audit_receipt: dict | None = None,
    ):
        self.owner_row = np.asarray(owner_row, dtype=np.int32)
        self.owner_group = np.asarray(owner_group, dtype=np.int32)
        self.owner_mass = np.asarray(owner_mass, dtype=np.float64)
        self.owner_kh = np.asarray(owner_kh, dtype=np.int64)
        self.owner_mol_id = np.asarray(owner_mol_id, dtype=np.int64)
        self.owner_scan_off = np.asarray(owner_scan_off, dtype=np.int64)
        self.owner_scans = np.asarray(owner_scans, dtype=np.int32)
        self.owner_scan_add = np.asarray(owner_scan_add, dtype=np.int32)
        self.owner_weights = np.asarray(owner_weights, dtype=np.float64)

        self.corp_grp_map = corp_grp_map
        self.corp_grp_off = np.asarray(corp_grp_off, dtype=np.int64)
        self.corp_grp_rows = np.asarray(corp_grp_rows, dtype=np.int32)
        self.corp_grp_kh = np.asarray(corp_grp_kh, dtype=np.int64)

        self.univ_grp_map = univ_grp_map
        self.univ_grp_off = np.asarray(univ_grp_off, dtype=np.int64)
        self.univ_grp_rows = np.asarray(univ_grp_rows, dtype=np.int32)
        self.univ_grp_kh = np.asarray(univ_grp_kh, dtype=np.int64)

        self.mass_sorted_mass = np.asarray(mass_sorted_mass, dtype=np.float64)
        self.mass_sorted_row = np.asarray(mass_sorted_row, dtype=np.int32)
        self.mass_sorted_grp = np.asarray(mass_sorted_grp, dtype=np.int32)
        self.mass_sorted_kh = np.asarray(mass_sorted_kh, dtype=np.int64)

        self.audit_receipt = dict(audit_receipt or {})

    def __len__(self) -> int:
        return int(len(self.owner_row))

    @classmethod
    def load(
        cls,
        *,
        root: Path = ROOT,
        packed_dir: Path | None = None,
        spectra: PackedSpectra | None = None,
        domain_rebalance: bool = True,
        domain_weights: dict[str, float] | None = None,
        min_same_formula: int = 0,
        same_formula_weight_target: int = 0,
    ) -> V4ExpandedBagSource:
        """Load strictly V4-clean 235k owners + 3.0M unblocked candidates from existing disk stores (~4s, ~130 MB)."""
        import pyarrow as pa
        import pyarrow.compute as pc

        from casmi.chem import formula_mass as chem_formula_mass
        from casmi.chem import parse_formula as chem_parse_formula
        from casmi.treecross.bienc import _build_strict_v4_blocked

        t0 = time.monotonic()
        root = Path(root)
        if packed_dir is None:
            packed_dir = root / "data/tmp/iso_unified_20261124/switch-pack/packed"
        if spectra is None:
            spectra = PackedSpectra.load(root / "data/e2s/kmine2/spectra")

        status = np.load(packed_dir / "status.npy", mmap_mode="r")

        # 1. Strictest V4 zero-exposure closure (W1, NP500, H1, H2, z_np, CLEAN_SERIES, Omni-V4)
        blocked_keys, blocked_owners, cs_spec_mask, v4_copy_scans, blk_receipt = _build_strict_v4_blocked(root)
        n_spec = len(spectra.kept)
        scan_ok = np.asarray(spectra.kept, dtype=np.bool_).copy()
        if cs_spec_mask is not None:
            m_len = min(n_spec, len(cs_spec_mask))
            scan_ok[:m_len] &= ~np.asarray(cs_spec_mask[:m_len], dtype=np.bool_)
        if v4_copy_scans is not None and len(v4_copy_scans) > 0:
            vc = v4_copy_scans[(v4_copy_scans >= 0) & (v4_copy_scans < n_spec)]
            scan_ok[vc] = False

        # 2. Load corpus structures (mol_id -> metric_key, exact mass) and V4 corpus members
        mols_pq = pq.read_table(root / "data/corpus/structures.parquet", columns=["mol_id", "key", "mass"])
        m_ids_all = mols_pq["mol_id"].to_numpy()
        mid_to_key = dict(zip(m_ids_all.tolist(), mols_pq["key"].to_pylist(), strict=True))
        mid_to_mass = dict(zip(m_ids_all.tolist(), mols_pq["mass"].to_numpy().tolist(), strict=True))
        del mols_pq, m_ids_all

        v4_members = pq.read_table(
            root / "data/tmp/omni_np_v4_20261125/corpus/members.parquet",
            columns=["mol_id", "group", "row", "spectra"],
        )
        m_mids = v4_members["mol_id"].to_numpy()
        m_grps = v4_members["group"].to_numpy()
        m_rows = v4_members["row"].to_numpy()
        m_sp_list = v4_members["spectra"].to_pylist()
        del v4_members

        dom_ids = np.asarray(spectra.domain_id, dtype=np.int64)
        add_ids = np.asarray(spectra.adduct_id, dtype=np.int32)
        w_map = dict(DOMAIN_REBALANCE_WEIGHTS if domain_weights is None else domain_weights)

        o_rows: list[int] = []
        o_grps: list[int] = []
        o_mids: list[int] = []
        o_mass: list[float] = []
        o_keys: list[str] = []
        o_scan_off: list[int] = [0]
        o_scans: list[int] = []
        o_scan_add: list[int] = []
        o_weights: list[float] = []
        raw_dom_counts: dict[str, int] = {}
        eff_dom_sums: dict[str, float] = {}

        for i in range(len(m_rows)):
            r = int(m_rows[i])
            if r < 0 or r >= len(status) or status[r] != 0:
                continue
            mid = int(m_mids[i])
            if mid in blocked_owners:
                continue
            key = mid_to_key.get(mid)
            if not key or key in blocked_keys:
                continue
            raw_ss = m_sp_list[i]
            if not raw_ss:
                continue
            clean_ss = [int(s) for s in raw_ss if 0 <= int(s) < n_spec and scan_ok[int(s)]]
            if not clean_ss:
                continue

            o_rows.append(r)
            o_grps.append(int(m_grps[i]))
            o_mids.append(mid)
            o_mass.append(float(mid_to_mass[mid]))
            o_keys.append(key)
            o_scans.extend(clean_ss)
            o_scan_add.extend(int(add_ids[s]) for s in clean_ss)
            o_scan_off.append(len(o_scans))

            # Sampling-only domain weight (never passed to model!)
            did = int(dom_ids[clean_ss[0]])
            dom_name = DOMAINS[did] if 0 <= did < len(DOMAINS) else "other"
            wi = float(w_map.get(dom_name, 1.0)) if domain_rebalance else 1.0
            o_weights.append(wi)
            raw_dom_counts[dom_name] = raw_dom_counts.get(dom_name, 0) + 1
            eff_dom_sums[dom_name] = eff_dom_sums.get(dom_name, 0.0) + wi

        del m_sp_list, mid_to_key, mid_to_mass
        owner_row = np.asarray(o_rows, dtype=np.int32)
        owner_group = np.asarray(o_grps, dtype=np.int32)
        owner_mol_id = np.asarray(o_mids, dtype=np.int64)
        owner_mass = np.asarray(o_mass, dtype=np.float64)
        owner_kh = _hash_keys_array(o_keys)
        del o_keys
        owner_weights = np.asarray(o_weights, dtype=np.float64)
        if len(owner_weights) > 0 and owner_weights.mean() > 0:
            owner_weights /= float(owner_weights.mean())

        # 3. Build corpus-vs-corpus same-formula CSR (solely from strictly V4-clean owners)
        corp_grp_map, corp_grp_off, corp_grp_rows, corp_grp_kh = _build_group_csr(
            owner_group, owner_row, owner_kh
        )

        # 4. Load kmine2/groups exact formula masses (18k rows = 0.1 MB; avoids touching 7.3 GB formula_mass.npy!)
        grp_pq = pq.read_table(root / "data/e2s/kmine2/groups.parquet", columns=["group", "formula"])
        g_ids_t = grp_pq["group"].to_numpy()
        g_forms_t = grp_pq["formula"].to_pylist()
        max_gid = int(max(g_ids_t.max(), owner_group.max() if len(owner_group) else 0)) + 1
        grp_mass_lut = np.zeros(max_gid, dtype=np.float64)
        for gid, form in zip(g_ids_t.tolist(), g_forms_t, strict=True):
            grp_mass_lut[gid] = float(chem_formula_mass(chem_parse_formula(form)))
        del grp_pq, g_ids_t, g_forms_t

        # 5. Load kmine2/universe unblocked status==0 same-formula DB rivals via Arrow C++ filter (low RSS)
        univ_pq = pq.read_table(root / "data/e2s/kmine2/universe.parquet", columns=["group", "row", "key"])
        blk_pa = pa.array(list(blocked_keys), type=pa.string())
        not_blk_mask = pc.invert(pc.is_in(univ_pq["key"], value_set=blk_pa)).to_numpy(zero_copy_only=False)
        u_rows_raw = univ_pq["row"].to_numpy()
        row_ok = (u_rows_raw >= 0) & (u_rows_raw < len(status))
        st_ok = np.zeros(len(u_rows_raw), dtype=np.bool_)
        st_ok[row_ok] = status[u_rows_raw[row_ok]] == 0
        u_ok = np.asarray(not_blk_mask, dtype=np.bool_) & st_ok
        u_idx = np.flatnonzero(u_ok)
        u_grps = univ_pq["group"].to_numpy()[u_idx].astype(np.int32)
        u_rows = u_rows_raw[u_idx].astype(np.int32)
        u_key_col = univ_pq["key"].take(pa.array(u_idx, type=pa.int64()))
        del univ_pq, blk_pa, not_blk_mask, row_ok, st_ok, u_ok, u_idx
        # Hash keys in chunks to avoid materializing a 3.1M Python string list
        u_kh = np.empty(len(u_rows), dtype=np.int64)
        chunk = 65536
        for c0 in range(0, len(u_rows), chunk):
            c1 = min(c0 + chunk, len(u_rows))
            u_kh[c0:c1] = _hash_keys_array(u_key_col.slice(c0, c1 - c0).to_pylist())
        del u_key_col

        univ_grp_map, univ_grp_off, univ_grp_rows, univ_grp_kh = _build_group_csr(u_grps, u_rows, u_kh)

        # 6. Build 10-ppm mass-sorted pool across ALL unique unblocked (universe + clean corpus) rows
        u_mass = grp_mass_lut[u_grps]
        all_rows = np.concatenate([u_rows, owner_row])
        all_grps = np.concatenate([u_grps, owner_group])
        all_kh = np.concatenate([u_kh, owner_kh])
        all_mass = np.concatenate([u_mass, owner_mass])
        _, uniq_idx = np.unique(all_rows, return_index=True)
        p_rows = all_rows[uniq_idx]
        p_grps = all_grps[uniq_idx]
        p_kh = all_kh[uniq_idx]
        p_mass = all_mass[uniq_idx]
        del all_rows, all_grps, all_kh, all_mass, uniq_idx, u_mass, grp_mass_lut

        ord_m = np.argsort(p_mass, kind="mergesort")
        mass_sorted_mass = p_mass[ord_m]
        mass_sorted_row = p_rows[ord_m]
        mass_sorted_grp = p_grps[ord_m]
        mass_sorted_kh = p_kh[ord_m]

        # 7. Exact same-formula rival count per owner & optional same-formula-rich weighting/filtering
        max_p_grp = int(max(p_grps.max() if len(p_grps) else 0, owner_group.max() if len(owner_group) else 0)) + 1
        grp_uniq_counts = np.bincount(p_grps, minlength=max_p_grp)
        owner_n_sf = np.maximum(0, grp_uniq_counts[owner_group] - 1).astype(np.int32)

        if min_same_formula > 0 or same_formula_weight_target > 0:
            owner_weights = compute_same_formula_weights(
                owner_weights,
                owner_n_sf,
                min_same_formula=min_same_formula,
                same_formula_weight_target=same_formula_weight_target,
            )
            # Recompute effective domain share after same-formula weighting/filtering
            eff_dom_sums = {d: 0.0 for d in raw_dom_counts}
            for i in range(len(owner_row)):
                wi = float(owner_weights[i])
                if wi <= 0.0:
                    continue
                s_first = int(o_scans[o_scan_off[i]])
                did = int(dom_ids[s_first])
                dom_name = DOMAINS[did] if 0 <= did < len(DOMAINS) else "other"
                eff_dom_sums[dom_name] = eff_dom_sums.get(dom_name, 0.0) + wi

        n_active_owners = int(np.count_nonzero(owner_weights > 0.0))
        tot_n = max(1, len(owner_row))
        tot_w = max(1e-12, sum(eff_dom_sums.values()))
        eff_mean_sf = (
            float(np.dot(owner_weights, owner_n_sf) / max(1e-12, float(owner_weights.sum())))
            if len(owner_row) > 0
            else 0.0
        )
        dom_summary = {
            d: {
                "count": int(cnt),
                "raw_share": round(cnt / tot_n, 4),
                "eff_share": round(eff_dom_sums.get(d, 0.0) / tot_w, 4),
            }
            for d, cnt in sorted(raw_dom_counts.items())
        }
        receipt = {
            "n_owners": int(len(owner_row)),
            "n_active_owners": n_active_owners,
            "n_owners_sf_ge10": int(np.count_nonzero(owner_n_sf >= 10)),
            "n_owners_sf_ge23": int(np.count_nonzero(owner_n_sf >= 23)),
            "min_same_formula": int(min_same_formula),
            "same_formula_weight_target": int(same_formula_weight_target),
            "eff_mean_same_formula": round(eff_mean_sf, 2),
            "n_scans": int(len(o_scans)),
            "n_universe_rivals": int(len(u_rows)),
            "n_mass_pool_mols": int(len(mass_sorted_row)),
            "n_blocked_keys": int(blk_receipt["total_blocked_keys"]),
            "n_blocked_owners": int(blk_receipt["total_blocked_owners"]),
            "n_blocked_copy_scans": int(blk_receipt["v4_copy_scans_count"]),
            "domain_rebalance": bool(domain_rebalance),
            "domain_weights": {k: round(float(v), 4) for k, v in w_map.items()},
            "domain_summary": dom_summary,
            "load_s": round(time.monotonic() - t0, 2),
        }
        return cls(
            owner_row=owner_row,
            owner_group=owner_group,
            owner_mass=owner_mass,
            owner_kh=owner_kh,
            owner_mol_id=owner_mol_id,
            owner_scan_off=np.asarray(o_scan_off, dtype=np.int64),
            owner_scans=np.asarray(o_scans, dtype=np.int32),
            owner_scan_add=np.asarray(o_scan_add, dtype=np.int32),
            owner_weights=owner_weights,
            corp_grp_map=corp_grp_map,
            corp_grp_off=corp_grp_off,
            corp_grp_rows=corp_grp_rows,
            corp_grp_kh=corp_grp_kh,
            univ_grp_map=univ_grp_map,
            univ_grp_off=univ_grp_off,
            univ_grp_rows=univ_grp_rows,
            univ_grp_kh=univ_grp_kh,
            mass_sorted_mass=mass_sorted_mass,
            mass_sorted_row=mass_sorted_row,
            mass_sorted_grp=mass_sorted_grp,
            mass_sorted_kh=mass_sorted_kh,
            audit_receipt=receipt,
        )

    def _sample_from_group(
        self,
        grp_map: dict[int, int],
        off: np.ndarray,
        rows: np.ndarray,
        khs: np.ndarray,
        grp: int,
        n_want: int,
        seen_kh: set[int],
        seen_rows: set[int],
        rng: np.random.Generator,
        out_rows: list[int],
        out_grps: list[int],
    ) -> int:
        if n_want <= 0:
            return 0
        g_idx = grp_map.get(grp)
        if g_idx is None:
            return 0
        lo, hi = int(off[g_idx]), int(off[g_idx + 1])
        avail = hi - lo
        if avail <= 0:
            return 0
        # Over-sample slightly to absorb key_hash collisions without scanning huge groups
        n_draw = min(avail, n_want + 4)
        if avail <= n_draw:
            idxs = np.arange(lo, hi, dtype=np.int64)
            rng.shuffle(idxs)
        else:
            idxs = lo + rng.choice(avail, size=n_draw, replace=False)
        added = 0
        for idx in idxs.tolist():
            r = int(rows[idx])
            kh = int(khs[idx])
            if kh in seen_kh or r in seen_rows:
                continue
            seen_kh.add(kh)
            seen_rows.add(r)
            out_rows.append(r)
            out_grps.append(grp)
            added += 1
            if added >= n_want:
                break
        return added

    def _sample_mass_rivals(
        self,
        mass: float,
        n_want: int,
        seen_kh: set[int],
        seen_rows: set[int],
        rng: np.random.Generator,
        out_rows: list[int],
        out_grps: list[int],
        *,
        prefer_diff_group: int | None = None,
    ) -> int:
        if n_want <= 0 or len(self.mass_sorted_mass) == 0:
            return 0
        added = 0
        m_arr = self.mass_sorted_mass
        r_arr = self.mass_sorted_row
        g_arr = self.mass_sorted_grp
        k_arr = self.mass_sorted_kh

        # Progressive mass window: 10 ppm -> 25 ppm -> 50 ppm -> 200 ppm -> 1.0 Da fallback
        for tol in (
            max(mass * 10e-6, 0.002),
            max(mass * 25e-6, 0.005),
            max(mass * 50e-6, 0.010),
            max(mass * 200e-6, 0.050),
            1.0,
        ):
            lo = int(np.searchsorted(m_arr, mass - tol, side="left"))
            hi = int(np.searchsorted(m_arr, mass + tol, side="right"))
            avail = hi - lo
            if avail <= 0:
                continue
            need = n_want - added
            n_draw = min(avail, max(need * 3, need + 8))
            if avail <= n_draw:
                idxs = np.arange(lo, hi, dtype=np.int64)
                rng.shuffle(idxs)
            else:
                idxs = lo + rng.choice(avail, size=n_draw, replace=False)
            for idx in idxs.tolist():
                r = int(r_arr[idx])
                kh = int(k_arr[idx])
                if kh in seen_kh or r in seen_rows:
                    continue
                g = int(g_arr[idx])
                if prefer_diff_group is not None and g == prefer_diff_group and tol <= max(mass * 25e-6, 0.005):
                    continue
                seen_kh.add(kh)
                seen_rows.add(r)
                out_rows.append(r)
                out_grps.append(g)
                added += 1
                if added >= n_want:
                    return added
        return added

    def sample_bag(
        self,
        owner_idx: int,
        rng: np.random.Generator,
        *,
        c_max: int = 24,
        s_max: int = 6,
        absent_frac: float = 0.15,
        max_corpus_neg: int = 6,
        cross_formula_prob: float = 0.50,
    ) -> dict:
        """Stream one V4-clean multi-scan bag ready for `FastBagPacker.pack(...)`."""
        oid = int(owner_idx)
        t_row = int(self.owner_row[oid])
        t_grp = int(self.owner_group[oid])
        t_mass = float(self.owner_mass[oid])
        t_kh = int(self.owner_kh[oid])

        # 1. Sample 1..s_max clean scans (50% single-adduct multi-CE, 50% multi-adduct across owner)
        s0, s1 = int(self.owner_scan_off[oid]), int(self.owner_scan_off[oid + 1])
        scans_all = self.owner_scans[s0:s1]
        adds_all = self.owner_scan_add[s0:s1]
        n_s = len(scans_all)
        if n_s <= s_max:
            if n_s > 1 and rng.random() < 0.30:
                pick_add = adds_all[int(rng.integers(0, n_s))]
                sub = scans_all[adds_all == pick_add]
                chosen_scans = sub.tolist() if len(sub) > 0 else scans_all.tolist()
            else:
                chosen_scans = scans_all.tolist()
        else:
            if rng.random() < 0.50:
                pick_add = adds_all[int(rng.integers(0, n_s))]
                sub = scans_all[adds_all == pick_add]
                if len(sub) > s_max:
                    chosen_scans = sub[rng.choice(len(sub), size=s_max, replace=False)].tolist()
                elif len(sub) > 0:
                    chosen_scans = sub.tolist()
                else:
                    chosen_scans = scans_all[rng.choice(n_s, size=s_max, replace=False)].tolist()
            else:
                chosen_scans = scans_all[rng.choice(n_s, size=s_max, replace=False)].tolist()

        # 2. Sample K=c_max candidates: truth + hard same-formula (corpus + DB) + 10-ppm mass-matched rivals
        is_absent = bool(absent_frac > 0.0 and rng.random() < absent_frac)
        n_neg_want = c_max if is_absent else max(1, c_max - 1)
        n_cross_reserve = int(rng.integers(3, 8)) if (n_neg_want >= 8 and rng.random() < cross_formula_prob) else 0
        n_same_f_want = max(0, n_neg_want - n_cross_reserve)

        seen_kh: set[int] = {t_kh}
        seen_rows: set[int] = {t_row}
        neg_rows: list[int] = []
        neg_grps: list[int] = []

        # (a) Corpus-vs-corpus same-formula hard negatives (eliminates corpus-vs-DB shortcut)
        n_corp = self._sample_from_group(
            self.corp_grp_map,
            self.corp_grp_off,
            self.corp_grp_rows,
            self.corp_grp_kh,
            t_grp,
            min(max_corpus_neg, n_same_f_want),
            seen_kh,
            seen_rows,
            rng,
            neg_rows,
            neg_grps,
        )
        # (b) DB same-formula hard negatives from kmine2/universe
        self._sample_from_group(
            self.univ_grp_map,
            self.univ_grp_off,
            self.univ_grp_rows,
            self.univ_grp_kh,
            t_grp,
            n_same_f_want - n_corp,
            seen_kh,
            seen_rows,
            rng,
            neg_rows,
            neg_grps,
        )
        # (c) 10-ppm (and progressive fallback) mass-matched rivals to fill up to n_neg_want
        rem = n_neg_want - len(neg_rows)
        if rem > 0:
            self._sample_mass_rivals(
                t_mass,
                rem,
                seen_kh,
                seen_rows,
                rng,
                neg_rows,
                neg_grps,
                prefer_diff_group=(t_grp if n_cross_reserve > 0 else None),
            )

        # 3. Assemble candidate list and shuffle uniformly
        if is_absent and len(neg_rows) >= 2:
            cand_rows = neg_rows[:c_max]
            cand_grps = neg_grps[:c_max]
            t_orig = -1
            has_t = False
        else:
            cand_rows = [t_row] + neg_rows[: max(0, c_max - 1)]
            cand_grps = [t_grp] + neg_grps[: max(0, c_max - 1)]
            t_orig = 0
            has_t = True

        n_c = len(cand_rows)
        perm = rng.permutation(n_c)
        rows_s = [cand_rows[i] for i in perm]
        grps_s = [cand_grps[i] for i in perm]
        # Map true group IDs to compact 0..F-1 local formula IDs
        g_local: dict[int, int] = {}
        fids_s: list[int] = []
        for g in grps_s:
            fid = g_local.get(g)
            if fid is None:
                fid = len(g_local)
                g_local[g] = fid
            fids_s.append(fid)
        t_idx = int(np.where(perm == t_orig)[0][0]) if (has_t and t_orig >= 0) else -1

        return {
            "bag_id": -(oid + 1),  # negative ID distinguishes streamed V4 bags from S3 bag_ids
            "qid": int(self.owner_mol_id[oid]),
            "rows": rows_s,
            "formula_ids": fids_s,
            "spectra": chosen_scans,
            "truth_idx": t_idx,
            "bag_has_truth": has_t and (t_idx >= 0),
        }
