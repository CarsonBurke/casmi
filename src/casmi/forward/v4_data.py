"""Versioned v4 preparation and atomic truth-plus-three-isomer batches.

Preparation is multicore CPU work and must run through mlq. The shared forward
collator and its top-128 NLL inputs are unchanged. The auxiliary grid sees every
positive finite peak retained by SpectrumStore (whose upstream corpus cap is512).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.special import log_ndtr

from casmi.chem import ELEMENT_INDEX
from casmi.eval.candidates import metric_keys
from casmi.forward.data import (
    ITEMS,
    N_LOSS,
    BatchOverflow,
    BatchShape,
    Collator,
    MoleculeSource,
    item_table,
    pack_greedy,
)
from casmi.forward.train import TrainConfig
from casmi.holdout import require_kept_from, split_binding
from casmi.inverse.provenance import negative_exclusion_masks, verify_corrected_splits
from casmi.molstore import MolStore, mol_cache
from casmi.receipt import file_digest
from casmi.spectra import LIBS, SpectrumStore
from casmi.training import eligible_spectra, group_by_mol

ROOT = Path(__file__).resolve().parents[3]
IDENTITY_AUDIT = ROOT / "data/tmp/inverse_architecture/negative_identity_audit.json"
GRID_WIDTH = 0.01
GAUSSIAN_CUTOFF = 8.0
GROUP_SIZE = 4
TARGET_RULE = 'gaussian_observed_v2'
GRID_GEOMETRY_RULE = 'positive_width_intersection_v3'


def static_memory_inventory(shape: BatchShape, parent_weight_bytes: int = 0) -> dict:
    """Exact static storage; graph/activation peaks must still be measured on GPU."""
    _, size = shape.layout()
    return {'host_one_input_buffer_bytes':size,'host_current_plus_one_prefetch_bytes':2*size,
            'gpu_static_input_and_staging_bytes':2*size,'parent_weight_storage_bytes':parent_weight_bytes,
            'minimum_gpu_input_plus_parent_weights_bytes':2*size+parent_weight_bytes,
            'scope':'StaticBatch has two GPU buffers; excludes activations, gradients, optimizer, compiler and graph pools; GPU qualification must measure total peak'}


def interval_probability(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Stable standard-normal interval probabilities, including either tail."""
    low, high = np.broadcast_arrays(np.asarray(low, float), np.asarray(high, float))
    if np.any(low > high):
        raise ValueError("reversed Gaussian interval")
    positive = low > 0
    outer = np.where(positive, -low, high)
    inner = np.where(positive, -high, low)
    a, b = log_ndtr(outer), log_ndtr(inner)
    return np.exp(a) * -np.expm1(b - a)


def raw_support(mz, intensity, precursor: float) -> tuple[np.ndarray, np.ndarray, float]:
    """All retained store support; coalesce empirical sqrt weights at equal mass."""
    mz, intensity = np.asarray(mz, float), np.asarray(intensity, float)
    end = precursor + 2.0
    good = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (mz <= end) & (intensity > 0)
    mass, inverse = np.unique(mz[good], return_inverse=True)
    weight = np.bincount(inverse, weights=np.sqrt(intensity[good]))
    if len(weight):
        weight /= weight.sum()
    return mass, weight, end


def gaussian_grid_kernel(mass, end: float, offset_ppm: float, sigma_ppm: float,
                         sigma_abs: float, width: float = GRID_WIDTH):
    """Sparse (source index, physical grid ID, probability) for finite8σ kernels."""
    mass = np.asarray(mass,float)
    center = mass * (1 + offset_ppm * 1e-6)
    sigma = np.sqrt((mass * sigma_ppm * 1e-6) ** 2 + sigma_abs ** 2)
    lower = np.maximum(0.0, center - GAUSSIAN_CUTOFF * sigma)
    upper = np.minimum(end, center + GAUSSIAN_CUTOFF * sigma)
    if np.any(lower >= upper):
        raise ValueError("a valid calibrated ion has no acquisition-range support")
    first = np.floor(lower / width).astype(np.int64)
    last = np.ceil(upper / width).astype(np.int64) - 1
    count = last - first + 1
    local = np.repeat(np.arange(len(mass)), count)
    start = np.cumsum(count) - count
    cells = np.repeat(first, count) + np.arange(int(count.sum())) - np.repeat(start, count)
    lo = np.maximum(cells * width, lower[local])
    hi = np.minimum((cells + 1) * width, upper[local])
    # Floating division can enumerate an endpoint cell whose clipped intersection
    # is empty (e.g. ceil(.07/.01)-1==7 and cell7 starts exactly at end=.07).
    # Empty intersections have zero measure; remove them BEFORE the CDF, for both
    # item and observed kernels, rather than passing invalid compact-bin indices.
    positive_width = hi > lo
    if not positive_width.all():
        local,cells,lo,hi = (array[positive_width] for array in (local,cells,lo,hi))
    probability = interval_probability((lo - center[local]) / sigma[local], (hi - center[local]) / sigma[local])
    normalizer = interval_probability((lower - center) / sigma, (upper - center) / sigma)
    probability /= normalizer[local]
    mass_sum = np.bincount(local, weights=probability, minlength=len(mass))
    if len(mass) and not np.allclose(mass_sum, 1.0, atol=2e-13, rtol=0):
        raise ValueError("Gaussian grid lost probability mass")
    # Eliminate only arithmetic accumulation error after the mass-conservation check.
    probability /= mass_sum[local]
    return local,cells,probability


def grid_distribution(item_mz, valid, observed_mz, observed_weight, end: float,
                      offset_ppm: float, sigma_ppm: float, sigma_abs: float,
                      *, width: float = GRID_WIDTH, penalize_absence: bool = True,
                      target_rule: str = TARGET_RULE) -> dict[str, np.ndarray | float]:
    """Alias-invariant signal and resolution-matched empirical target on one grid.

    Production V2 convolves original sqrt-intensity weights with kernels centered
    at the observed masses (no second calibration offset). The raw observed support
    mask stays separate. V1's point target is retained solely as an audit control.
    """
    flat = np.asarray(item_mz,float).reshape(-1)
    active = np.flatnonzero(np.asarray(valid,bool).reshape(-1))
    local,cells,probability = gaussian_grid_kernel(flat[active],end,offset_ppm,sigma_ppm,sigma_abs,width)
    observed_mz,observed_weight = np.asarray(observed_mz,float),np.asarray(observed_weight,float)
    if target_rule == TARGET_RULE:
        target_source,target_cells,target_probability = gaussian_grid_kernel(observed_mz,end,0.,sigma_ppm,sigma_abs,width)
        target_mass = observed_weight[target_source]*target_probability
    elif target_rule == 'delta_observed_v1':
        target_cells = np.minimum(np.floor(observed_mz/width).astype(np.int64),math.ceil(end/width)-1)
        target_mass = observed_weight
    else:
        raise ValueError('unknown v4 target rule')
    half = np.maximum(np.asarray(observed_mz) * 30e-6, 0.003)
    support_cells = []
    for mass, h in zip(observed_mz, half, strict=True):
        a, b = max(0, math.floor((mass-h) / width)), math.ceil(min(end, mass+h) / width)
        support_cells.extend(range(a, b))
    bins = np.unique(np.r_[cells, target_cells, np.asarray(support_cells, np.int64)])
    # The right endpoint belongs to the final finite-range cell.
    bins = bins[(bins >= 0) & (bins * width < end)]
    lookup = np.searchsorted(bins, cells)
    weights = np.zeros(len(bins))
    if len(target_cells):
        np.add.at(weights,np.searchsorted(bins,target_cells),target_mass)
    bin_width = np.minimum((bins+1) * width, end) - bins * width
    observed = np.isin(bins, np.asarray(support_cells, np.int64))
    missing = 1.0 - bin_width.sum() / end
    if missing < -1e-12:
        raise ValueError("represented grid exceeds acquisition range")
    return {"item": active[local].astype(np.int32), "bin": lookup.astype(np.int32),
            "prob": probability.astype(np.float32), "bin_id": bins,
            "width": bin_width.astype(np.float32), "weight": weights.astype(np.float32),
            "observed": observed, "penalize": ~observed & penalize_absence,
            "missing_uniform": max(0.0, missing)}


@dataclass(frozen=True)
class V4BatchShape(BatchShape):
    grid_edges: int = 0
    grid_bins: int = 0

    def fields(self):
        return super().fields() | {
            "positive_spec": (np.bool_, (self.spectra,)),
            "spec_group": (np.int32, (self.spectra,)),
            "spec_slot": (np.int32, (self.spectra,)),
            "group_valid": (np.bool_, (self.spectra // GROUP_SIZE,)),
            "library_drop": (np.bool_, (self.spectra,)),
            "v4_support_valid": (np.bool_, (self.spectra,)),
            "v4_g_item": (np.int32, (self.grid_edges,)),
            "v4_g_bin": (np.int32, (self.grid_edges,)),
            "v4_g_prob": (np.float32, (self.grid_edges,)),
            "v4_g_valid": (np.bool_, (self.grid_edges,)),
            "v4_bin_spec": (np.int32, (self.grid_bins,)),
            "v4_bin_observed": (np.bool_, (self.grid_bins,)),
            "v4_bin_penalize": (np.bool_, (self.grid_bins,)),
            "v4_bin_valid": (np.bool_, (self.grid_bins,)),
            "v4_bin_width": (np.float32, (self.grid_bins,)),
            "v4_bin_weight": (np.float32, (self.grid_bins,)),
            "v4_missing_uniform": (np.float32, (self.spectra,)),
        }


@dataclass(frozen=True)
class GroupPlan:
    owner: int
    molecules: tuple[int, int, int, int]
    spectrum: int
    library_drop: bool


class V4Collator(Collator):
    def __init__(self, spectra, shape, reference: dict, **kwargs):
        super().__init__(spectra, shape, **kwargs)
        self.reference = reference

    def collate_groups(self, data, groups: list[GroupPlan]) -> list[dict]:
        """Overflow splits only BETWEEN complete1+3 groups, never inside one."""
        return list(self.iter_groups(data, groups))

    def iter_groups(self, data, groups: list[GroupPlan]):
        if not groups:
            return
        started = time.monotonic()
        try:
            part = self._groups(data, groups)
        except BatchOverflow as error:
            split = True
            detail = str(error)
        else:
            part['collate_seconds'] = time.monotonic()-started
            yield part
            return
        # Leave the exception scope before allocating child buffers, releasing the
        # failed large buffer and its traceback instead of retaining each level.
        if split and len(groups) <= 1:
            raise BatchOverflow(f'atomic v4 owner_ids={[g.owner for g in groups]} cannot fit: {detail}')
        middle = len(groups)//2
        yield from self.iter_groups(data, groups[:middle])
        yield from self.iter_groups(data, groups[middle:])

    def _groups(self, data, groups):
        items = [(MoleculeSource(data.store, m), [g.spectrum]) for g in groups for m in g.molecules]
        batch = super().__call__(items)
        v = self.shape.views(batch["buf"].numpy())
        n = GROUP_SIZE * len(groups)
        v["positive_spec"][:n:GROUP_SIZE] = True
        v["spec_group"][:n] = np.repeat(np.arange(len(groups)), GROUP_SIZE)
        v["spec_slot"][:n] = np.tile(np.arange(GROUP_SIZE), len(groups))
        v["group_valid"][:len(groups)] = True
        v["library_drop"][:n] = np.repeat([g.library_drop for g in groups], GROUP_SIZE)
        row, edge, bins = 0, 0, 0
        grid_overflow = False
        for s, (src, specs) in enumerate(items):
            spec = specs[0]
            formula, mass = src.store.formula_table(src.index)
            adduct = int(self.spectra.adduct_id[spec])
            charge = int(self.spectra.adducts.charge[adduct])
            imz, valid = item_table(mass, formula[:, ELEMENT_INDEX['H']], formula[:, ELEMENT_INDEX['O']], charge,
                                     float(self.spectra.adducts.carrier_mass[adduct]), int(self.carrier_h[adduct]), N_LOSS-1)
            precursor = float(self.spectra.precursor_mz[spec])
            valid &= imz <= precursor + max(self.tol_ppm*1e-6*precursor, self.tol_abs)
            mz, weights, end = raw_support(*self.spectra.peaks(spec), precursor)
            dom, mode = int(self.spectra.domain_id[spec]), int(charge > 0)
            result = grid_distribution(imz, valid, mz, weights, end,
                float(self.reference['offset_ppm'][dom, mode]), float(np.exp(self.reference['log_sigma_ppm'][dom])),
                float(np.exp(self.reference['log_sigma_abs'])),
                penalize_absence=(self.spectra.peak_off[spec+1]-self.spectra.peak_off[spec] < 512))
            E, B = len(result['item']), len(result['width'])
            if edge+E > self.shape.grid_edges or bins+B > self.shape.grid_bins:
                grid_overflow = True
                if len(groups)>1:
                    raise BatchOverflow(f'v4 sparse grid requires at least edges={edge+E},bins={bins+B}; '
                                        f'caps edges={self.shape.grid_edges},bins={self.shape.grid_bins}')
                # Count all four members of an oversized single atomic group so
                # its failure reports the actual required capacity, never a drop.
                edge,bins,row = edge+E,bins+B,row+len(mass)
                continue
            e, b = slice(edge,edge+E), slice(bins,bins+B)
            v['v4_g_item'][e] = result['item'] + row*ITEMS
            v['v4_g_bin'][e] = result['bin'] + bins
            v['v4_g_prob'][e] = result['prob']
            v['v4_g_valid'][e] = True
            v['v4_bin_spec'][b] = s
            v['v4_bin_observed'][b] = result['observed']
            v['v4_bin_penalize'][b] = result['penalize']
            v['v4_bin_valid'][b] = True
            v['v4_bin_width'][b] = result['width']
            v['v4_bin_weight'][b] = result['weight']
            v['v4_missing_uniform'][s] = result['missing_uniform']
            v['v4_support_valid'][s] = len(mz) > 0
            edge, bins, row = edge+E, bins+B, row+len(mass)
        if grid_overflow:
            raise BatchOverflow(f'v4 sparse grid required_edges={edge},required_bins={bins}; '
                                f'caps edges={self.shape.grid_edges},bins={self.shape.grid_bins}')
        batch.update(n_groups=len(groups), positive_spectra=len(groups), owner_ids=[g.owner for g in groups],
                     grid_edges=edge, grid_bins=bins)
        return batch


class TrainingData:
    def __init__(self, manifest_path: Path, *, allow_unready=False):
        self.path = Path(manifest_path)
        self.manifest = json.loads(self.path.read_text())
        if not allow_unready and self.manifest.get('status') != 'ready':
            raise ValueError('v4 preparation/physical packing audit is incomplete')
        if not allow_unready:
            verify_manifest_inputs(self.path,self.manifest)
        self.frame = pl.read_parquet(self.path.parent / 'owners.parquet')
        self.store = MolStore(mol_cache())
        self.spectra = SpectrumStore()
        self.owners = self.frame['owner'].to_numpy()
        self.molecules = np.array(self.frame['molecules'].to_list(), np.int64)
        self.acquisitions = self.frame['spectra'].to_list()


class GroupSampler:
    def __init__(self, data: TrainingData, shape: V4BatchShape, max_peaks=128, seed=0, library_dropout=.1):
        self.data, self.shape, self.max_peaks = data, shape, max_peaks
        self.seed, self.library_dropout = seed, library_dropout

    def plans(self, epoch: int) -> list[GroupPlan]:
        order = np.random.default_rng((self.seed,epoch,71)).permutation(len(self.data.owners))
        rng = np.random.default_rng((self.seed,epoch,73))
        drop = rng.random(len(order)) < self.library_dropout
        rng = np.random.default_rng((self.seed,epoch,79))
        spec = [int(a[rng.integers(len(a))]) for a in self.data.acquisitions]
        return [GroupPlan(int(self.data.owners[i]), tuple(self.data.molecules[i]), spec[i], bool(drop[i])) for i in order]

    def costs(self, plans):
        m = np.array([g.molecules for g in plans])
        s = self.data.store
        atom,frag,bond,form = [np.diff(getattr(s,f'{name}_off'))[m].sum(1) for name in ('atom','frag','bond','formula')]
        peaks = np.array([min(self.data.spectra.peak_off[g.spectrum+1]-self.data.spectra.peak_off[g.spectrum],self.max_peaks) for g in plans])*GROUP_SIZE
        return np.column_stack([np.full(len(plans),GROUP_SIZE),atom+GROUP_SIZE,frag,bond,form,
                                np.full(len(plans),GROUP_SIZE),form,frag,peaks]).astype(np.int64)

    def batches(self, epoch):
        plans = self.plans(epoch)
        ends = pack_greedy(self.costs(plans),self.shape.limits())
        return [plans[a:b] for a,b in zip(np.r_[0,ends[:-1]],ends,strict=True)]


def verify_manifest_inputs(path, manifest):
    for name, expected in manifest['inputs'].items():
        if file_digest(Path(name)) != expected:
            raise ValueError(f'frozen v4 input changed: {name}')
    if file_digest(Path(manifest['parent']))['sha256'] != manifest['parent_sha256']:
        raise ValueError('v4 parent checkpoint changed')
    for name, expected in manifest['source_hashes'].items():
        if file_digest(ROOT/name)['sha256'] != expected:
            raise ValueError(f'frozen v4 data source changed: {name}')
    if mol_cache().generation() != manifest['cache_generation']:
        raise ValueError('v4 molecular cache identity changed')


def load_manifest(path: Path) -> dict:
    manifest = json.loads(Path(path).read_text())
    verify_manifest_inputs(path,manifest)
    return manifest


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def _prefetch_one(iterator):
    """One current plus one prefetched physical buffer; no unbounded host queue."""
    sentinel = object()
    def take():
        return next(iterator,sentinel)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(take)
        while True:
            started = time.monotonic()
            part = future.result()
            wait = time.monotonic()-started
            if part is sentinel:
                break
            future = executor.submit(take)
            part['prefetch_wait_seconds'] = wait
            yield part


def training_components(manifest_path: Path) -> dict:
    data = TrainingData(manifest_path)
    manifest = data.manifest
    shape = V4BatchShape(**manifest['shape'])
    sampler = GroupSampler(data,shape,max_peaks=manifest['parent_train_config'].get('max_peaks',128))
    collator = V4Collator(data.spectra,shape,{k:np.asarray(v) for k,v in manifest['measurement_reference'].items()},
                          max_peaks=manifest['parent_train_config'].get('max_peaks',128))
    def physical_batches(epoch, physical_skip=0):
        split_path = data.path.parent/f'epoch_{epoch}_splits.json'
        known = json.loads(split_path.read_text()) if split_path.exists() else {}
        physical = 0
        for logical,groups in enumerate(sampler.batches(epoch)):
            sizes = known.get(str(logical),[])
            consumed = 0
            for size in sizes:
                if physical >= physical_skip:
                    parts = collator.collate_groups(data,groups[consumed:consumed+size])
                    if len(parts) != 1:
                        raise ValueError('a frozen physical group partition changed')
                    yield parts[0]
                physical += 1
                consumed += size
            for part in collator.iter_groups(data,groups[consumed:]):
                sizes.append(part['n_groups'])
                known[str(logical)] = sizes
                _write_json(split_path,known)
                if physical >= physical_skip:
                    yield part
                physical += 1
    def batches(epoch, physical_skip=0):
        return _prefetch_one(iter(physical_batches(epoch,physical_skip)))
    return {'data':data,'shape':shape,'sampler':sampler,'collator':collator,'batches':batches,
            'seen_libraries':np.asarray(manifest['seen_libraries'],bool)}


def audit_packing(manifest_path: Path, session_minutes: float = 12) -> bool:
    """Resume a full epoch0 CPU collation audit without retaining batch buffers."""
    started = time.monotonic()
    manifest = json.loads(manifest_path.read_text())
    verify_manifest_inputs(manifest_path,manifest)
    data = TrainingData(manifest_path,allow_unready=True)
    shape = V4BatchShape(**manifest['shape'])
    sampler = GroupSampler(data,shape,max_peaks=manifest['parent_train_config'].get('max_peaks',128))
    collator = V4Collator(data.spectra,shape,{k:np.asarray(v) for k,v in manifest['measurement_reference'].items()},
                          max_peaks=manifest['parent_train_config'].get('max_peaks',128))
    batches = sampler.batches(0)
    progress_path = manifest_path.parent/'packing_audit.json'
    records = json.loads(progress_path.read_text()) if progress_path.exists() else []
    for logical in range(len(records),len(batches)):
        if time.monotonic()-started >= session_minutes*60:
            print(f'PACKING_AUDIT_PENDING {logical}/{len(batches)}; resume the same command',flush=True)
            return False
        record = {'logical':logical,'group_sizes':[],'max_grid_edges':0,'max_grid_bins':0,'seconds':0.0}
        for part in collator.iter_groups(data,batches[logical]):
            record['group_sizes'].append(part['n_groups'])
            for key in ('grid_edges','grid_bins'):
                record['max_'+key] = max(record['max_'+key],part[key])
            record['seconds'] += part['collate_seconds']
        records.append(record)
        _write_json(progress_path,records)
        if logical % 10 == 0:
            print(f'packing {logical+1}/{len(batches)} {time.monotonic()-started:.1f}s',flush=True)
    nphysical = sum(len(r['group_sizes']) for r in records)
    owners = int(manifest['eligible_owners'])
    if sum(sum(r['group_sizes']) for r in records) != owners:
        raise ValueError('physical packing lost/duplicated owners')
    max_edge = max(r['max_grid_edges'] for r in records)
    max_bin = max(r['max_grid_bins'] for r in records)
    manifest['shape']['grid_edges'] = min(((max_edge+1+63)//64)*64,
        manifest['preparation_recipe']['grid_edge_cap'])
    manifest['shape']['grid_bins'] = min(((max_bin+1+63)//64)*64,
        manifest['preparation_recipe']['grid_bin_cap'])
    manifest['memory_inventory'] = static_memory_inventory(V4BatchShape(**manifest['shape']),
        manifest['memory_inventory']['parent_weight_storage_bytes'])
    manifest['exposure'] = {'frozen':False,'proposal_epochs':manifest['epochs'],
        'eligible_owners':owners,'total_positive_exposure':owners*manifest['epochs'],
        'batches_per_epoch':nphysical,'positive_spectra_per_batch':owners/nphysical,
        'eval_every_positive':owners,'warmup_positive':owners}
    manifest['audit']['physical_packing'] = {'logical_batches':len(batches),'physical_batches':nphysical,
        'max_grid_edges':max_edge,'max_grid_bins':max_bin,'total_cpu_collate_seconds':sum(r['seconds'] for r in records),
        'epoch0_positive_exposure':owners,'scope':'complete epoch0; future acquisition/epoch ordering may split whole groups differently'}
    _write_json(manifest_path.parent/'epoch_0_splits.json',{str(r['logical']):r['group_sizes'] for r in records})
    manifest['status'] = 'ready'
    _write_json(manifest_path,manifest)
    print(json.dumps({'status':'ready','exposure':manifest['exposure'],'shape':manifest['shape'],
                      'physical_packing':manifest['audit']['physical_packing']},indent=2),flush=True)
    return True


def prepare(args):
    """Frozen identity-safe roster/cost audit; invoked only inside the queue."""
    args.out.mkdir(parents=True,exist_ok=True)
    manifest_path = args.out/'manifest.json'
    recipe = {'parent':str(args.parent.resolve()),'splits':str(args.splits.resolve()),
              'identity_audit':str(args.identity_audit.resolve()),'pair_budget':args.pair_budget,
              'grid_edges_per_item':args.grid_edges_per_item,'grid_edge_cap':args.grid_edge_cap,
              'grid_bin_cap':args.grid_bin_cap,'grid_width':GRID_WIDTH,'tail_sigma':GAUSSIAN_CUTOFF,
              'proposal_epochs':args.epochs,'target_rule':TARGET_RULE,'grid_geometry_rule':GRID_GEOMETRY_RULE}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get('preparation_recipe') != recipe:
            raise ValueError('v4 preparation recipe changed; use a new --out namespace, never overwrite/resume old shapes')
        if previous.get('status') == 'packing_audit':
            audit_packing(manifest_path,args.audit_session_minutes)
            return
        if previous.get('status') == 'ready':
            verify_manifest_inputs(manifest_path,previous)
            print(json.dumps({'status':'ready','exposure':previous['exposure']},indent=2),flush=True)
            return
        raise ValueError('incomplete pre-audit preparation exists; inspect it and use a new --out namespace')
    corpus_path = ROOT/'data/corpus/structures.parquet'
    verify_corrected_splits(ROOT,args.identity_audit,args.splits)
    state = torch.load(args.parent,map_location='cpu',weights_only=False)
    print(json.dumps({'parent_weights':state.get('weights','legacy-unrecorded'),
                      'parent_step':state.get('step'),'parent_config':state['config']},default=str),flush=True)
    if state.get('weights') != 'ema':
        raise ValueError('v4 parent must explicitly record EMA weights; resolve unverified legacy provenance first')
    parent = state['config']
    cfg = TrainConfig()
    for name in ('min_peaks','max_abs_ppm','high_res_only','max_peaks'):
        setattr(cfg,name,parent.get(name,getattr(cfg,name)))
    corpus = pl.read_parquet(corpus_path,columns=['mol_id','key','formula','smiles'])
    excluded = np.load(args.splits/'train_excluded_mols.npy')
    sp = SpectrumStore()
    ok = eligible_spectra(sp,MolStore(ROOT/'data/molstore/corpus'),cfg)
    adduct = np.maximum(sp.adduct_id,0)
    ok &= (sp.adduct_id >= 0) & (np.abs(sp.adducts.charge[adduct]) == 1)
    ok &= ~np.isin(sp.mol_id,excluded)
    ok[np.load(args.splits/'train_excluded_spectra.npy')] = False
    ok[np.load(args.splits/'val_spectra.npy')] = False
    groups = group_by_mol(np.flatnonzero(ok),sp.mol_id)
    held = corpus.filter(pl.col('mol_id').is_in(excluded.tolist()))
    blocked_parts = [held.select('key','smiles')]
    for name in ('hard','foreign','mined'):
        blocked_parts.append(pl.scan_parquet(ROOT/f'data/decoys/{name}.parquet').filter(
            pl.col('mol_id').is_in(excluded.tolist())).select('key','smiles').collect())
    blocked_parts.append(pl.scan_parquet(ROOT/'data/decoys/decoys.parquet').filter(
        pl.col('formula').is_in(held['formula'].unique().to_list())).select('key','smiles').collect())
    blocked = pl.concat(blocked_parts).unique('smiles')
    fresh = metric_keys(blocked['smiles'].to_list(),args.workers)
    forbidden = sorted(set(blocked['key'].drop_nulls()) | set(fresh['key'].drop_nulls()))
    hard_path = ROOT/'data/decoys/hard.parquet'
    hard = pl.read_parquet(hard_path).with_row_index('hard_row')
    mask = negative_exclusion_masks(ROOT,args.identity_audit,excluded,{'hard':hard.height},
                                     {'hard':'data/decoys/hard.parquet'})['hard']
    hard = hard.filter(~pl.Series(mask)).filter(pl.col('mol_id').is_in(list(groups)))
    hard = hard.join(corpus.select('mol_id',pl.col('key').alias('owner_key'),pl.col('formula').alias('owner_formula')),on='mol_id')
    hard = hard.filter((pl.col('formula') == pl.col('owner_formula')) & (pl.col('key') != pl.col('owner_key'))
                       & ~pl.col('key').is_in(forbidden))
    fresh = metric_keys(hard['smiles'].unique().to_list(),args.workers).rename({'key':'metric_key'})
    hard = hard.join(fresh,on='smiles').filter(pl.col('metric_key').is_not_null()
        & ~pl.col('metric_key').is_in(forbidden) & (pl.col('metric_key') != pl.col('owner_key')))
    hard = hard.sort(['mol_id','tanimoto','metric_key'],descending=[False,True,False]).unique(['mol_id','metric_key'],maintain_order=True)
    cache = mol_cache()
    rows = cache.rows(hard['smiles'],workers=args.workers,chunk=256,commit_rows=8192)
    store = MolStore(cache)
    hard = hard.with_columns(pl.Series('cache_row',rows)).filter(pl.Series(store.status[rows] != 2))
    chosen = hard.group_by('mol_id',maintain_order=True).head(3).group_by('mol_id').agg('cache_row','hard_row','metric_key')
    chosen = chosen.filter(pl.col('cache_row').list.len() == 3).join(corpus,on='mol_id').sort('mol_id')
    positive = cache.rows(chosen['smiles'],workers=args.workers,chunk=256,commit_rows=8192)
    store = MolStore(cache)
    records = [{'owner':r['mol_id'],'molecules':[int(p),*r['cache_row']], 'negative_rows':r['hard_row'],
                'negative_keys':r['metric_key'],'spectra':groups[r['mol_id']].tolist()}
               for r,p in zip(chosen.iter_rows(named=True),positive,strict=True) if store.status[p] != 2]
    frame = pl.DataFrame(records)
    frame.write_parquet(args.out/'owners.parquet')
    exclusion_path = args.out/'negative_exclusions.json'
    exclusion_path.write_text(json.dumps({'identity_audit':file_digest(args.identity_audit),
        'competitor_metric_keys':forbidden,'policy':'heldout truth equivalents plus same-formula/foreign/hard/mined heldout competitors'},indent=2)+'\n')
    binding = split_binding(args.splits,exclusions=exclusion_path)
    require_kept_from(args.parent,state,binding,str(args.splits),None)
    reference = {k:state['model'][k].cpu().numpy().tolist() for k in ('offset_ppm','log_sigma_ppm','log_sigma_abs')}
    initial = {'status':'preparing','preparation_recipe':recipe,'parent_train_config':parent,
               'measurement_reference':reference,'seen_libraries':[], 'shape':{}}
    manifest_path.write_text(json.dumps(initial)+'\n')
    data = TrainingData(manifest_path,allow_unready=True)
    sampler = GroupSampler(data,None,max_peaks=cfg.max_peaks)
    plans = sampler.plans(0)
    costs = sampler.costs(plans)
    if not len(plans):
        raise ValueError('no complete eligible truth-plus-three groups')
    if costs[:,7].max() > args.pair_budget:
        raise ValueError('a single complete group exceeds pair budget; increase budget, never split a group')
    base = BatchShape.fit(costs,args.pair_budget,.99,256,256,2.5)
    # Conservative sparse capacity; actual occupancy is audited when batches collate.
    if args.grid_edge_cap <= 0 or args.grid_bin_cap <= 0:
        raise ValueError('sparse grid capacity caps must be positive')
    shape = V4BatchShape(**asdict(base),
                         grid_edges=min(base.item_rows*ITEMS*args.grid_edges_per_item,args.grid_edge_cap),
                         grid_bins=min(base.item_rows*ITEMS+base.peaks*4,args.grid_bin_cap))
    sampler.shape = shape
    batches = sampler.batches(0)
    actual_specs = np.concatenate(frame['spectra'].to_list())
    seen = np.zeros(len(LIBS),bool)
    seen[np.unique(sp.lib_id[actual_specs])] = True
    manifest = initial | {'version':4,'status':'packing_audit','parent':str(args.parent),'parent_weights':state.get('weights','legacy-unrecorded'),
        'parent_sha256':file_digest(args.parent)['sha256'],'split_binding':binding,'shape':asdict(shape),
        'seen_libraries':seen.tolist(),'eligible_owners':len(records),'eligible_acquisitions':len(actual_specs),
        'epochs':args.epochs,'cache_generation':cache.generation(),'target_rule':TARGET_RULE,
        'grid_geometry_rule':GRID_GEOMETRY_RULE,
        'memory_inventory':static_memory_inventory(shape,sum(t.numel()*t.element_size() for t in state['model'].values())),
        'exposure':{'frozen':False,'eligible_owners':len(records),'total_positive_exposure':len(records)*args.epochs,
                    'batches_per_epoch':None,'positive_spectra_per_batch':None},
        'epoch0_planned_batches':len(batches),'source_hashes':{str(p.relative_to(ROOT)):file_digest(p)['sha256']
            for p in (Path(__file__),ROOT/'src/casmi/forward/data.py',ROOT/'src/casmi/chem.py')},
        'inputs':{str(p):file_digest(p) for p in (args.identity_audit,hard_path,corpus_path,args.out/'owners.parquet',exclusion_path)},
        'audit':{'eligible_before_negatives':len(groups),'heldout_competitor_keys':len(forbidden),
                 'positive_costs':costs.sum(0).tolist(),'max_group_pairs':int(costs[:,7].max()),
                 'loss_scope':'one true spectrum perownerpass; baseNLL top128; auxiliary allstored peaks (corpus cap512)',
                 'absence_range':'(0, precursor+2]; 512-peak-capped acquisitions have no unobserved-bin hurdle penalty',
                 'grid_width_da':GRID_WIDTH,'gaussian_cutoff_sigma':GAUSSIAN_CUTOFF,
                 'target_rule':TARGET_RULE,'target_kernel':'observed-mz centered, same frozen parent sigma, no offset; finite-range normalized8sigma',
                 'grid_geometry_rule':GRID_GEOMETRY_RULE,
                 'gaussian_two_tail_bound':math.erfc(GAUSSIAN_CUTOFF/math.sqrt(2))}}
    _write_json(manifest_path,manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('parent_train_config','seen_libraries','inputs','source_hashes')},indent=2),flush=True)
    del hard,fresh,chosen,corpus,blocked,blocked_parts
    audit_packing(manifest_path,args.audit_session_minutes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--parent',type=Path,default=ROOT/'runs/forward/v3_set/best.pt')
    parser.add_argument('--splits',type=Path,default=ROOT/'data/splits')
    parser.add_argument('--identity-audit',type=Path,default=IDENTITY_AUDIT)
    parser.add_argument('--pair-budget',type=int,default=200_000)
    parser.add_argument('--grid-edges-per-item',type=int,default=8)
    parser.add_argument('--grid-edge-cap',type=int,default=2_000_000)
    parser.add_argument('--grid-bin-cap',type=int,default=500_000)
    parser.add_argument('--epochs',type=int,default=1)
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--audit-session-minutes',type=float,default=12)
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()
