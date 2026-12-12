"""Bounded CPU prefetch and store-free molecule subsetting for v33.

The same instance buffer serves direct scoring, CPU workers and selected
subsets. Worker reads lock only the size cache around shared state updates.
Prepacked batches also retain a local molecule index so selected candidates
and missed-truth auxiliaries can reuse sorted formulas and pair codes.
"""

from __future__ import annotations

import hashlib
import threading
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from casmi.cache import random_access
from casmi.cache import read_ahead as read_ahead_rows
from casmi.compile_cache import grant
from casmi.e2s.kpack import (
    CODE_GROUP,
    GROUP_OF,
    PackedSpectra,
    _copy_rows,
)
from casmi.molstore import COLUMNS, MolStore
from casmi.v33.bilateral_packer import pack_templates
from casmi.v33.bilateral_pairformer import BilateralPairformerConfig
from casmi.v33.instance_packing import InstanceBuffer, instance_indices, prepare_instance_buffer
from casmi.v33.joint_forward_pairformer import (
    JointBagSpec,
    JointForwardPairformerConfig,
    MolGroupSizeCache,
    _fast_gather_into_with_sizes,
    _select_bag_obs_peaks,
    get_mol_group_size_cache,
    truncate_bag_candidates_unbiased,
)

if TYPE_CHECKING:
    from casmi.v33.frozen_grid import FrozenHit, FrozenReader

_CACHE_LOCK_GUARD = threading.Lock()


def _get_cache_lock(cache: MolGroupSizeCache) -> Any:
    lock = getattr(cache, "_v33_async_lock", None)
    if lock is not None:
        return lock
    with _CACHE_LOCK_GUARD:
        lock = getattr(cache, "_v33_async_lock", None)
        if lock is None:
            lock = threading.Lock()
            setattr(cache, "_v33_async_lock", lock)
        return lock


def thread_safe_lookup_with_status(
    cache: MolGroupSizeCache,
    mols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Thread-safe equivalent of ``MolGroupSizeCache.lookup_with_status``.

    Reads and updates ``cache._keys`` / ``cache._sizes`` / ``cache._extra`` under a per-cache lock
    while releasing the lock during ``ms.group_sizes`` calls so concurrent worker threads can run
    ``Heavy3CutMolStore._upgrade_row`` in parallel without serialising on the cache lock.
    """
    m = np.asarray(mols, dtype=np.int64).reshape(-1)
    n = int(m.size)
    if n == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z.copy(), z.copy(), z.copy(), np.zeros(0, dtype=np.int8)

    lock = _get_cache_lock(cache)
    out = np.empty((n, 5), dtype=np.int32)
    still_miss_pos: list[int] = []
    still_miss_rows: list[int] = []

    with lock:
        keys = cache._keys
        sizes = cache._sizes
        if keys.size > 0:
            pos = np.searchsorted(keys, m)
            pos_c = np.minimum(pos, keys.size - 1)
            hit = (pos < keys.size) & (keys[pos_c] == m)
            if np.any(hit):
                out[hit] = sizes[pos_c[hit]]
            miss_idx = np.flatnonzero(~hit)
        else:
            miss_idx = np.arange(n, dtype=np.int64)

        if miss_idx.size > 0:
            extra = cache._extra
            for idx_i in miss_idx.tolist():
                row_i = int(m[idx_i])
                cached = extra.get(row_i)
                if cached is not None:
                    out[idx_i] = cached
                else:
                    still_miss_pos.append(idx_i)
                    still_miss_rows.append(row_i)

    if still_miss_rows:
        u_miss, inv = np.unique(np.asarray(still_miss_rows, dtype=np.int64), return_inverse=True)
        na_u = cache.ms.group_sizes("atom_off", u_miss).astype(np.int32, copy=False)
        nb_u = cache.ms.group_sizes("bond_off", u_miss).astype(np.int32, copy=False)
        nu_u = cache.ms.group_sizes("formula_off", u_miss).astype(np.int32, copy=False)
        nf_u = cache.ms.group_sizes("frag_off", u_miss).astype(np.int32, copy=False)
        st_u = np.asarray(cache.ms.status[u_miss], dtype=np.int32)
        fetched = np.stack((na_u, nb_u, nu_u, nf_u, st_u), axis=1)
        with lock:
            # Other workers can compact the overlay while sizes are fetched.
            # Do not put those keys into the overlay a second time.
            if keys is not cache._keys:
                slot = np.searchsorted(cache._keys, u_miss).clip(max=cache._keys.size - 1)
                fresh = cache._keys[slot] != u_miss
                u_miss = u_miss[fresh]
                na_u, nb_u, nu_u, nf_u, st_u = (a[fresh] for a in (na_u, nb_u, nu_u, nf_u, st_u))
            extra = cache._extra
            for row_v, a_v, b_v, u_v, f_v, s_v in zip(
                u_miss.tolist(),
                na_u.tolist(),
                nb_u.tolist(),
                nu_u.tolist(),
                nf_u.tolist(),
                st_u.tolist(),
                strict=True,
            ):
                extra[row_v] = (a_v, b_v, u_v, f_v, s_v)
            if len(extra) >= cache._compact_thresh:
                cache._compact()
        out[np.asarray(still_miss_pos, dtype=np.int64)] = fetched[inv]

    return (
        out[:, 0].astype(np.int64),
        out[:, 1].astype(np.int64),
        out[:, 2].astype(np.int64),
        out[:, 3].astype(np.int64),
        out[:, 4].astype(np.int8),
    )


def prewarm_mol_group_sizes_parallel(
    ms: MolStore,
    rows: np.ndarray,
    *,
    threads: int | None = None,
    size_cache: MolGroupSizeCache | None = None,
) -> int:
    """Pre-warm ``MolGroupSizeCache`` (and ``Heavy3CutMolStore`` 3-cut upgrades in parallel when present)."""
    r_arr = np.asarray(rows, dtype=np.int64).reshape(-1)
    if r_arr.size == 0:
        return 0
    u = np.unique(r_arr)
    cache = size_cache if size_cache is not None else get_mol_group_size_cache(ms)
    lock = _get_cache_lock(cache)
    with lock:
        n_before = len(cache)
    if hasattr(ms, "precompute_rows"):
        n_thr = max(1, min(grant() if threads is None else int(threads), grant()))
        ms.precompute_rows(u, threads=n_thr)
    thread_safe_lookup_with_status(cache, u)
    with lock:
        cache._compact()
        return len(cache) - n_before


@dataclass
class HostPackedInstances(InstanceBuffer):
    """A gathered CPU buffer with a molecule index for slicing without store reads."""

    mols: np.ndarray
    inst_to_mol: np.ndarray
    mol_to_local: dict[int, int]
    na: np.ndarray
    nb: np.ndarray
    nu: np.ndarray
    nf: np.ndarray
    group_offs: dict[str, np.ndarray]
    mol_views: dict[str, np.ndarray]


@dataclass
class JointBatchInputs:
    """Structure-independent CPU work shared by training, validation and serving."""

    inst_mc_rows: np.ndarray
    inst_scan_ids: np.ndarray
    eff_bags: list[JointBagSpec]
    bag_cands: list[np.ndarray]
    bag_fids: list[np.ndarray]
    bag_scans: list[np.ndarray]
    bag_targets: list[int]
    obs_infos: list[dict[str, Any]]
    all_cand_map: list[tuple[int, int, int, int]]
    cand_scan_inst_per_bag: list[np.ndarray]
    tmpl_packed: list[dict[str, np.ndarray] | None]
    training: bool
    batch_seed: int | None


def _slate_signature(bags: Sequence[JointBagSpec]) -> tuple:
    # Bind to the caller's bag objects and snapshot the ordered row identities.
    # The producer and consumer live in one process. A subset, shuffled slate,
    # changed scan assignment or target must never borrow a neighbour's buffers.
    return tuple(
        (id(b), b.owner_id, b.target, b.cand_mc_rows.tobytes(), b.scan_ids.tobytes(), b.formula_ids.tobytes())
        for b in bags
    )


@dataclass
class PrepackedHostBatch(JointBatchInputs):
    """Host inputs plus either the molecule pack or a verified frozen replay."""

    host_all: HostPackedInstances | None
    source: tuple
    joint_cfg: JointForwardPairformerConfig
    pairformer_cfg: BilateralPairformerConfig
    store: MolStore
    spectra: PackedSpectra
    frozen_hit: FrozenHit | None = None

    def validate(self, bags, ms, spectra, jc, pc, training: bool) -> None:
        if (self.host_all is None) == (self.frozen_hit is None):
            raise ValueError("Expected exactly one of a host pack or a frozen hit")
        if len(self.eff_bags) != len(bags):
            raise ValueError(f"prepacked_all has {len(self.eff_bags)} bags, expected {len(bags)}")
        if self.training != training:
            raise ValueError(f"prepacked_all.training={self.training} != model.training={training}")
        if self.joint_cfg != jc or self.pairformer_cfg != pc:
            raise ValueError("prepacked_all configuration mismatch")
        if self.store is not ms or self.spectra is not spectra or self.source != _slate_signature(bags):
            raise ValueError("prepacked_all slate or source store mismatch")
        # Truncating candidates retains acquisition fields by reference. A
        # replacement on the original bag would otherwise be invisible to
        # the physical digest of its truncated copy at consumption.
        if self.frozen_hit is not None and any(
            raw.fold_id != eff.fold_id
            or raw.scan_instrument_ids is not eff.scan_instrument_ids
            or raw.scan_raw_mz is not eff.scan_raw_mz
            or raw.scan_suppressed_mz is not eff.scan_suppressed_mz
            for raw, eff in zip(bags, self.eff_bags, strict=True)
        ):
            raise ValueError("Frozen prefetch acquisition changed")

    @property
    def nbytes(self) -> int:
        return self.frozen_hit.nbytes if self.frozen_hit is not None else self.molecules().nbytes

    def molecules(self) -> HostPackedInstances:
        if self.host_all is None:
            raise ValueError("Frozen hit has no molecule pack")
        return self.host_all


def pack_mol_scan_host(
    ms: MolStore,
    spectra: PackedSpectra,
    inst_mc_rows: np.ndarray,
    inst_scan_ids: np.ndarray,
    *,
    edge_mult: int = 24,
    size_cache: MolGroupSizeCache | None = None,
) -> HostPackedInstances:
    """CPU-only host packing matching ``pack_mol_scan_instances`` bit-for-bit, safe on worker threads."""
    mols, im, unique_sids, isp = instance_indices(inst_mc_rows, inst_scan_ids)
    cache = size_cache if size_cache is not None else get_mol_group_size_cache(ms)
    na, nb, nu, nf, st_m = thread_safe_lookup_with_status(cache, mols)

    host, gv = prepare_instance_buffer(
        spectra, mols, im, unique_sids, isp, na, nb, nu, nf, edge_mult=edge_mult
    )
    # Direct single-threaded gather for ANY nm (no redundant group_sizes re-read or nested threadpool
    # even on full-slate K~565 batches where nm > 1024; byte-for-byte identical to gather_into).
    _fast_gather_into_with_sizes(ms, mols, gv, na, nb, nu, nf, statuses=st_m, sort_formulas=True)

    group_offs = {
        "atom_off": np.r_[0, np.cumsum(na)].astype(np.int64),
        "bond_off": np.r_[0, np.cumsum(nb)].astype(np.int64),
        "frag_off": np.r_[0, np.cumsum(nf)].astype(np.int64),
        "formula_off": np.r_[0, np.cumsum(nu)].astype(np.int64),
        CODE_GROUP: np.r_[0, np.cumsum(na * na)].astype(np.int64),
    }
    mol_to_local = {int(m): idx for idx, m in enumerate(mols.tolist())}
    return HostPackedInstances(
        buf_t=host.buf_t,
        shape=host.shape,
        meta=host.meta,
        mols=mols,
        inst_to_mol=im,
        mol_to_local=mol_to_local,
        na=na,
        nb=nb,
        nu=nu,
        nf=nf,
        group_offs=group_offs,
        mol_views=gv,
    )


def materialize_host_batch_to_device(
    host: InstanceBuffer | PrepackedHostBatch,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Upload a CPU ``HostPackedInstances`` buffer to ``device`` and run ``gpumatch.expand`` + ``gpu_peak_features``."""
    h = host.molecules() if isinstance(host, PrepackedHostBatch) else host
    return h.to_device(device)


def pack_subset_from_host_batch(
    parent: HostPackedInstances | PrepackedHostBatch,
    sub_mc_rows: np.ndarray,
    sub_scan_ids: np.ndarray,
    spectra: PackedSpectra,
    device: torch.device,
    *,
    edge_mult: int = 24,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Pack a subset of ``(mol_row, scan_id)`` instances by slicing directly out of ``parent``'s host arrays.

    Zero ``MolStore`` reads, zero ``Heavy3CutMolStore._upgrade_row`` calls, zero ``_sort_formulas`` /
    ``_pair_codes`` recomputation. Produces bit-for-bit identical ``(batch, matching, meta)`` to
    ``pack_mol_scan_instances(ms, spectra, sub_mc_rows, sub_scan_ids, device, edge_mult=edge_mult)``.
    """
    h = parent.molecules() if isinstance(parent, PrepackedHostBatch) else parent
    sub_mols, sub_im, unique_sids, isp = instance_indices(sub_mc_rows, sub_scan_ids)
    sub_nm = int(sub_mols.shape[0])

    m2l = h.mol_to_local
    local_idx = np.empty(sub_nm, dtype=np.int64)
    for k_i, mol_row in enumerate(sub_mols.tolist()):
        loc = m2l.get(mol_row)
        if loc is None:
            raise KeyError(
                f"Molecule row {mol_row} not present in parent HostPackedInstances (has {len(m2l)} unique mols)"
            )
        local_idx[k_i] = loc

    sub_na = h.na[local_idx]
    sub_nb = h.nb[local_idx]
    sub_nu = h.nu[local_idx]
    sub_nf = h.nf[local_idx]

    sub_host, dst_gv = prepare_instance_buffer(
        spectra, sub_mols, sub_im, unique_sids, isp, sub_na, sub_nb, sub_nu, sub_nf, edge_mult=edge_mult
    )
    src_gv = h.mol_views
    src_offs = h.group_offs
    for name, group in GROUP_OF.items():
        col_shape = () if name == "code" else COLUMNS[name][1]
        width = int(np.prod(col_shape)) if col_shape else 1
        _copy_rows(dst_gv[name].reshape(-1), src_gv[name].reshape(-1), src_offs[group], local_idx, width)

    return materialize_host_batch_to_device(sub_host, device)


def prepare_joint_inputs(
    bags: Sequence[JointBagSpec],
    spectra: PackedSpectra,
    joint_cfg: JointForwardPairformerConfig,
    pairformer_cfg: BilateralPairformerConfig,
    *,
    training: bool = True,
    batch_seed: int | None = None,
    generator: torch.Generator | None = None,
) -> JointBatchInputs:
    """Apply one truncation, observed-peak and template policy on all paths."""
    if len(bags) == 0:
        raise ValueError("prepare_joint_inputs requires at least 1 bag")

    jc = joint_cfg
    pc = pairformer_cfg
    k_total_cap = int(jc.k_total)
    max_scans = int(jc.max_scans_per_bag)

    if training:
        if generator is not None:
            gen: torch.Generator | None = generator
        elif batch_seed is not None:
            gen = torch.Generator().manual_seed(int(batch_seed))
        else:
            gen = None
    else:
        gen = None

    eff_bags: list[JointBagSpec] = [
        truncate_bag_candidates_unbiased(
            bag,
            k_total_cap,
            generator=gen if training else None,
            eval_mode=(not training),
        )
        for bag in bags
    ]
    bag_cands: list[np.ndarray] = []
    bag_fids: list[np.ndarray] = []
    bag_scans: list[np.ndarray] = []
    bag_targets: list[int] = []
    obs_infos: list[dict[str, Any]] = []
    obs_limit, _ = jc.peak_limits(pc)

    for bag in eff_bags:
        cands = np.asarray(bag.cand_mc_rows, dtype=np.int64)
        fids = np.asarray(bag.formula_ids, dtype=np.int64)[: cands.shape[0]]
        sids = np.asarray(bag.scan_ids, dtype=np.int64)[:max_scans]
        tgt = int(bag.target) if (0 <= int(bag.target) < int(cands.shape[0])) else -1
        bag_cands.append(cands)
        bag_fids.append(fids)
        bag_scans.append(sids)
        bag_targets.append(tgt)
        obs_infos.append(
            _select_bag_obs_peaks(
                bag,
                spectra,
                sids,
                max_obs_peaks=obs_limit,
                separate_precursor_peak=jc.separate_precursor_peak,
                precursor_ppm_tol=jc.precursor_ppm_tol,
                precursor_min_da=jc.precursor_min_da,
            )
        )

    B = len(eff_bags)
    all_mc_l: list[int] = []
    all_sid_l: list[int] = []
    all_cand_map: list[tuple[int, int, int, int]] = []
    cand_scan_inst_per_bag: list[np.ndarray] = []
    for b_i in range(B):
        k_b = int(bag_cands[b_i].shape[0])
        s_b = int(bag_scans[b_i].shape[0])
        csi = np.zeros((k_b, s_b), dtype=np.int64)
        for c_i in range(k_b):
            mc_r = int(bag_cands[b_i][c_i])
            for s_i in range(s_b):
                inst_i = len(all_mc_l)
                all_mc_l.append(mc_r)
                all_sid_l.append(int(bag_scans[b_i][s_i]))
                all_cand_map.append((inst_i, b_i, c_i, s_i))
                csi[c_i, s_i] = inst_i
        cand_scan_inst_per_bag.append(csi)

    inst_mc_rows = np.asarray(all_mc_l, dtype=np.int64)
    inst_scan_ids = np.asarray(all_sid_l, dtype=np.int64)
    # Pre-pack templates on CPU too so forward() does zero template matching on the GPU thread.
    has_any_tmpl = any(bag.templates for bag in eff_bags) and pc.use_template_track
    M_t = int(jc.max_templates)
    Pt_t = int(jc.max_tmpl_peaks)
    tmpl_packed: list[dict[str, np.ndarray] | None] = [None] * B
    if has_any_tmpl:
        for b_i in range(B):
            if not eff_bags[b_i].templates:
                continue
            oi = obs_infos[b_i]
            tp = pack_templates(
                eff_bags[b_i].templates,
                query_pmz=oi["bag_pmz"],
                query_obs_mz=oi["obs_mz"],
                query_obs_scan_pmz=oi["obs_scan_pmz"],
                max_templates=M_t,
                max_tmpl_peaks=Pt_t,
                sketch_dim=pc.sketch_dim,
                tol_da=pc.tmpl_match_tol_da,
                ppm_tol=pc.tmpl_match_ppm_tol,
            )
            if jc.shuffle_template_correspondence:
                shuf_sk = np.array(tp["tmpl_sketch"], copy=True)
                tval = tp["tmpl_valid"]
                for m_i in range(M_t):
                    nv = int(np.sum(tval[m_i]))
                    if nv >= 2:
                        seed_bytes = hashlib.blake2b(
                            f"shuf_tpl:{getattr(eff_bags[b_i], 'owner_id', str(b_i))}:{m_i}".encode("utf-8"),
                            digest_size=8,
                        ).digest()
                        perm_rng = np.random.default_rng(int.from_bytes(seed_bytes, "little"))
                        perm = perm_rng.permutation(nv)
                        if np.array_equal(perm, np.arange(nv)):
                            perm = np.roll(perm, 1)
                        shuf_sk[m_i, :nv] = shuf_sk[m_i, perm]
                tp["tmpl_sketch"] = shuf_sk
            tmpl_packed[b_i] = tp

    return JointBatchInputs(
        inst_mc_rows=inst_mc_rows,
        inst_scan_ids=inst_scan_ids,
        eff_bags=eff_bags,
        bag_cands=bag_cands,
        bag_fids=bag_fids,
        bag_scans=bag_scans,
        bag_targets=bag_targets,
        obs_infos=obs_infos,
        all_cand_map=all_cand_map,
        cand_scan_inst_per_bag=cand_scan_inst_per_bag,
        tmpl_packed=tmpl_packed,
        training=bool(training),
        batch_seed=batch_seed,
    )


def prepack_joint_batch_host(
    bags: Sequence[JointBagSpec],
    ms: MolStore,
    spectra: PackedSpectra,
    joint_cfg: JointForwardPairformerConfig,
    pairformer_cfg: BilateralPairformerConfig,
    *,
    training: bool = True,
    batch_seed: int | None = None,
    generator: torch.Generator | None = None,
    size_cache: MolGroupSizeCache | None = None,
    read_ahead: bool = False,
    frozen_reader: FrozenReader | None = None,
) -> PrepackedHostBatch:
    """Prepare a complete ``PrepackedHostBatch`` purely on CPU (safe inside worker threads).

    For reproducible multi-worker async execution, pass a per-batch ``batch_seed`` drawn sequentially
    on the main thread rather than sharing a mutable ``torch.Generator`` across threads.
    """
    inputs = prepare_joint_inputs(
        bags, spectra, joint_cfg, pairformer_cfg,
        training=training, batch_seed=batch_seed, generator=generator,
    )
    packed = PrepackedHostBatch(
        **vars(inputs), host_all=None, source=_slate_signature(bags),
        store=ms, spectra=spectra, joint_cfg=joint_cfg, pairformer_cfg=pairformer_cfg,
    )
    if frozen_reader is not None:
        packed.frozen_hit = frozen_reader.probe(packed)
        if packed.frozen_hit is not None:
            return packed
    if read_ahead:
        # Announce the selected rows once per molecule, even for multi-scan
        # questions. The payload ranges depend on both offsets of every row.
        rows = np.concatenate(inputs.bag_cands)
        if (rows < 0).any() or (rows >= len(ms)).any():
            raise ValueError("Cannot prefetch a row outside the molecule store")
        for group in ms._groups:
            if group is not None:
                read_ahead_rows(ms._mapped[group], rows, rows + 2)
        read_ahead_rows(ms._mapped["status"], rows, rows + 1)
        ms.read_ahead(rows, threads=1, compute=False)
    packed.host_all = pack_mol_scan_host(
        ms, spectra, inputs.inst_mc_rows, inputs.inst_scan_ids,
        edge_mult=joint_cfg.edge_mult, size_cache=size_cache,
    )
    return packed


def candidate_scan_work(bag: JointBagSpec, k_total: int, max_scans_per_bag: int) -> int:
    n = len(bag.cand_mc_rows)
    return max(1, min(n, k_total) if k_total > 0 else n) * max(1, min(len(bag.scan_ids), max_scans_per_bag))


def budgeted_slices(work: Sequence[int], max_bags: int, budget: int) -> Iterator[slice]:
    """Greedy packing shared by the optimizer schedule and actual microbatches."""
    start, used = 0, 0
    for i, count in enumerate(work):
        if i > start and (i - start >= max_bags or (budget > 0 and used + count > budget)):
            yield slice(start, i)
            start, used = i, 0
        used += count
    if start < len(work):
        yield slice(start, len(work))


def build_budgeted_batches(
    bags: Sequence[JointBagSpec],
    *,
    max_bags: int = 2,
    max_cand_scans: int | None = None,
    k_total: int = 0,
    max_scans_per_bag: int = 4,
) -> list[list[JointBagSpec]]:
    """Group ``bags`` sequentially under ``max_bags`` and an optional ``max_cand_scans`` budget.

    Preserves input order (no sorting by size, so shuffled bag distributions remain unbiased).
    A single bag whose ``eff_cands * eff_scans`` exceeds ``max_cand_scans`` is emitted alone as a
    size-1 batch (never dropped). When ``max_cand_scans is None``, produces exact fixed-size slices.
    """
    bs = max(1, int(max_bags))
    if max_cand_scans is None or int(max_cand_scans) <= 0:
        return [list(bags[i : i + bs]) for i in range(0, len(bags), bs)]

    work = [candidate_scan_work(b, k_total, max_scans_per_bag) for b in bags]
    return [list(bags[sl]) for sl in budgeted_slices(work, bs, int(max_cand_scans))]


class AsyncJointBatchPrefetcher:
    """Bounded multi-worker CPU prefetcher yielding ``(sub_bags, PrepackedHostBatch)`` in exact input order.

    Worker count is capped by ``casmi.compile_cache.grant()`` (respecting ``MLQ_CPUS`` / cpuset).
    In-flight buffers are strictly bounded by ``prefetch_depth`` so host RSS never grows with shard size.
    Per-batch RNG seeds are derived sequentially on the producer thread, making output 100% identical
    regardless of ``num_workers`` (including ``num_workers=0`` synchronous mode).
    """

    def __init__(
        self,
        batches: Sequence[Sequence[JointBagSpec]],
        ms: MolStore,
        spectra: PackedSpectra,
        joint_cfg: JointForwardPairformerConfig,
        pairformer_cfg: BilateralPairformerConfig,
        *,
        training: bool = True,
        num_workers: int = 2,
        prefetch_depth: int = 4,
        seed: int | None = None,
        size_cache: MolGroupSizeCache | None = None,
        read_ahead: bool = False,
        frozen_reader: FrozenReader | None = None,
    ) -> None:
        self._batches = [list(b) for b in batches if len(b) > 0]
        self._ms = ms
        self._spectra = spectra
        self._joint_cfg = joint_cfg
        self._pairformer_cfg = pairformer_cfg
        self._training = bool(training)
        max_grant = max(1, int(grant()))
        self.num_workers = max(0, min(int(num_workers), max_grant))
        self.prefetch_depth = max(1, int(prefetch_depth))
        if frozen_reader is not None and self.prefetch_depth > frozen_reader.depth:
            raise ValueError("Worker depth exceeds frozen reader budget")
        self._frozen_reader = frozen_reader
        self._size_cache = size_cache if size_cache is not None else get_mol_group_size_cache(ms)
        self._read_ahead = read_ahead
        if read_ahead:
            # MolGroupSizeCache sets MADV_RANDOM on payload columns. Offset
            # tables can also trigger megabytes of speculation for one row.
            for group in ms._groups:
                random_access(ms._mapped[group if group is not None else "status"])

        if seed is not None:
            seed_gen = torch.Generator().manual_seed(int(seed))
            self._batch_seeds: list[int | None] = [
                int(torch.randint(0, (1 << 62) - 1, (1,), generator=seed_gen).item())
                for _ in range(len(self._batches))
            ]
        else:
            self._batch_seeds = [None] * len(self._batches)

        self._pool: ThreadPoolExecutor | None = None
        self._closed = False

    def __len__(self) -> int:
        return len(self._batches)

    def __enter__(self) -> AsyncJointBatchPrefetcher:
        return self

    def close(self) -> None:
        self._closed = True
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _pack_one(self, idx: int) -> PrepackedHostBatch:
        return prepack_joint_batch_host(
            self._batches[idx],
            self._ms,
            self._spectra,
            self._joint_cfg,
            self._pairformer_cfg,
            training=self._training,
            batch_seed=self._batch_seeds[idx],
            size_cache=self._size_cache,
            read_ahead=self._read_ahead,
            frozen_reader=self._frozen_reader,
        )

    def __iter__(self) -> Iterator[tuple[list[JointBagSpec], PrepackedHostBatch]]:
        n = len(self._batches)
        if n == 0:
            return
        if self.num_workers <= 0:
            for idx in range(n):
                yield self._batches[idx], self._pack_one(idx)
            return

        pool = ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="v33-async-pack")
        self._pool = pool
        inflight: deque[tuple[int, Future[PrepackedHostBatch]]] = deque()
        next_submit = 0
        depth = self.prefetch_depth
        try:
            while next_submit < n and len(inflight) < depth:
                inflight.append((next_submit, pool.submit(self._pack_one, next_submit)))
                next_submit += 1

            while inflight:
                idx, fut = inflight.popleft()
                packed = fut.result()
                if next_submit < n and not self._closed:
                    inflight.append((next_submit, pool.submit(self._pack_one, next_submit)))
                    next_submit += 1
                yield self._batches[idx], packed
        finally:
            for _, fut in inflight:
                fut.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            if self._pool is pool:
                self._pool = None
