"""Method-neutral generation readouts; labels never enter proposal construction.

Raw samples retain invalid outputs and multiplicity. Query manifests supply the
entire denominator, including unsupported and failed queries. All identity tests
use the competition's metric_key, rather than a method's canonical SMILES.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import metric_key, parse_formula


@dataclass(frozen=True)
class RunSpec:
    method: str
    checkpoint_hash: str
    training_manifest_hash: str
    code_revision: str
    query_manifest_hash: str
    formula_mode: Literal['oracle', 'inferred']
    context_id: str
    sample_budget: int
    ranking: Literal['frequency', 'native_inchi_frequency', 'input_order']
    data_scope: Literal['casmi_allowed', 'published_reference'] = 'casmi_allowed'
    formula_policy: Literal['exact', 'none'] = 'exact'

    def __post_init__(self):
        if self.sample_budget <= 0:
            raise ValueError('sample_budget must be positive')
        if self.formula_mode not in ('oracle', 'inferred'):
            raise ValueError('unknown formula mode')
        if self.ranking not in ('frequency', 'native_inchi_frequency', 'input_order'):
            raise ValueError('unknown ranking')
        if self.formula_policy not in ('exact', 'none'):
            raise ValueError('unknown formula policy')
        if self.data_scope not in ('casmi_allowed', 'published_reference'):
            raise ValueError('unknown data scope')
        if not all((self.method, self.checkpoint_hash, self.training_manifest_hash,
                    self.code_revision, self.query_manifest_hash, self.context_id)):
            raise ValueError('provenance fields must be nonempty')


def import_samples(samples: dict[str, list[str]], spec: RunSpec) -> pl.DataFrame:
    """Import ordered raw decoded SMILES, including invalid/empty sample slots.

    This is an interchange convention, not an upstream DiffMS file parser.
    Harmonized frequency ranking uses metric-equivalent keys and earliest-draw tie breaks.
    native_inchi_frequency reproduces pinned DiffMS InChI counting, then scores
    its ordered candidates against competition identity. Input-order ranking requires the producer to export its native ordered list;
    its sample budget is still the total attempted draws, including discarded ones.
    """
    rows = []
    for qid, draws in samples.items():
        if len(draws) > spec.sample_budget:
            raise ValueError(f'{qid}: exported samples exceed attempted budget')
        for ordinal, smiles in enumerate(draws):
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            connected = mol is not None and len(Chem.GetMolFrags(mol)) == 1
            key = metric_key(smiles) if connected else None
            rows.append({'qid': str(qid), 'ordinal': ordinal, 'smiles': smiles,
                         'metric_key': key, 'native_inchi': Chem.MolToInchi(mol) if connected else None, 'valid_connected': key is not None,
                         'formula': CalcMolFormula(mol) if connected else None})
    return pl.DataFrame(rows, schema={'qid': pl.String, 'ordinal': pl.UInt32,
                                    'smiles': pl.String, 'metric_key': pl.String, 'native_inchi': pl.String,
                                    'valid_connected': pl.Boolean, 'formula': pl.String})


def evaluate(queries: pl.DataFrame, samples: pl.DataFrame, outcomes: pl.DataFrame,
             spec: RunSpec) -> pl.DataFrame:
    """Return per-query declared-ranking readouts and provenance.

    Queries: qid, truth_key, formula, cell, split. Outcomes: qid, status
    (ok/failed/unsupported), attempted_samples, wall_seconds. Exactly one outcome
    per manifest query is mandatory: missing execution must not become a hidden
    denominator exclusion. This evaluates formula-matching connected candidates.
    """
    required = {'qid', 'truth_key', 'formula', 'cell', 'split'}
    if not required <= set(queries.columns):
        raise ValueError(f'query manifest requires {sorted(required)}')
    qids = queries.get_column('qid').cast(pl.String).to_list()
    if len(set(qids)) != len(qids) or not qids:
        raise ValueError('manifest qids must be unique and nonempty')
    if any(queries[column].null_count() for column in required):
        raise ValueError('query manifest fields must be nonnull')
    queries = queries.with_columns(pl.col('qid').cast(pl.String))
    outcomes = outcomes.with_columns(pl.col('qid').cast(pl.String))
    if outcomes.height != len(qids) or set(outcomes['qid']) != set(qids):
        raise ValueError('outcomes must cover exactly the manifest')
    if not set(samples['qid']) <= set(qids):
        raise ValueError('sample qid absent from manifest')
    if samples.select(pl.struct('qid', 'ordinal').n_unique()).item() != samples.height:
        raise ValueError('sample ordinals must be unique within query')
    by_query = {key[0]: frame.sort('ordinal').to_dicts()
                for key, frame in samples.partition_by('qid', as_dict=True).items()}
    execution = {row['qid']: row for row in outcomes.to_dicts()}
    rows = []
    for query in queries.to_dicts():
        qid = query['qid']
        outcome = execution[qid]
        status = outcome['status']
        attempted = outcome['attempted_samples']
        seconds = outcome['wall_seconds']
        if status not in ('ok', 'failed', 'unsupported'):
            raise ValueError(f'{qid}: unknown status {status}')
        if not isinstance(attempted, int) or not 0 <= attempted <= spec.sample_budget:
            raise ValueError(f'{qid}: invalid attempted count')
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f'{qid}: invalid wall_seconds')
        raw = by_query.get(qid, [])
        if len(raw) > attempted:
            raise ValueError(f'{qid}: more exported samples than attempted draws')
        if status == 'ok' and attempted != spec.sample_budget:
            raise ValueError(f'{qid}: completed query did not consume frozen sample budget')
        if status == 'ok' and spec.ranking in ('frequency', 'native_inchi_frequency') and len(raw) != attempted:
            raise ValueError(f'{qid}: frequency ranking requires every raw sample slot')
        if status != 'ok' and raw:
            raise ValueError(f'{qid}: failed/unsupported query must not supply predictions')
        target_formula = parse_formula(query['formula'])
        valid = [r for r in raw if r['valid_connected']]
        matched = [r for r in valid if parse_formula(r['formula']) == target_formula]
        admitted = matched if spec.formula_policy == 'exact' else valid
        identity_column = 'native_inchi' if spec.ranking == 'native_inchi_frequency' else 'metric_key'
        counts = Counter(r[identity_column] for r in admitted)
        identities = list(dict.fromkeys(r[identity_column] for r in admitted))
        if spec.ranking in ('frequency', 'native_inchi_frequency'):
            identities.sort(key=lambda key: -counts[key])  # stable earliest-draw ties
        identity_keys = {r[identity_column]: r['metric_key'] for r in admitted}
        ranked_keys = [identity_keys[identity] for identity in identities]
        rank = next((i for i, key in enumerate(ranked_keys, 1) if key == query['truth_key']), 0)
        keys = set(ranked_keys)
        rows.append({**query, **asdict(spec), 'status': status,
                     'attempted_samples': attempted, 'wall_seconds': seconds,
                     'exported_samples': len(raw), 'valid_samples': len(valid),
                     'formula_samples': len(matched), 'unique_candidates': len(keys),
                     'truth_rank': rank, 'recall': float(rank > 0),
                     'top1': float(rank == 1), 'top10': float(0 < rank <= 10),
                     'mrr': 1 / rank if rank else 0.0})
    return pl.DataFrame(rows)


def paired_metrics(left: pl.DataFrame, right: pl.DataFrame) -> pl.DataFrame:
    """Paired query deltas at matched samples/context; no common-supported filtering.

    Published-reference scope is intentionally rejected here: it is context, not
    evidence for CASMI uplift. Cost matching is a separate curve, not implied by
    sample matching. One outcome per metric-equivalent identity is required.
    """
    controls = ('query_manifest_hash', 'formula_mode', 'context_id', 'sample_budget', 'data_scope', 'formula_policy')
    if set(left['qid']) != set(right['qid']):
        raise ValueError('pairing requires identical query manifests')
    for frame in (left, right):
        if frame['qid'].n_unique() != frame.height or frame['truth_key'].n_unique() != frame.height:
            raise ValueError('pairing unit must be a unique metric-equivalent identity')
        if set(frame['data_scope']) != {'casmi_allowed'}:
            raise ValueError('published-reference results cannot establish CASMI uplift')
    paired = left.join(right, on='qid', suffix='_right', validate='1:1')
    for column in (*controls, 'truth_key', 'formula', 'cell', 'split'):
        if paired.filter(pl.col(column) != pl.col(column + '_right')).height:
            raise ValueError(f'unmatched {column}')
    provenance = tuple(RunSpec.__dataclass_fields__)
    return paired.select('qid', 'truth_key', 'formula', 'cell', 'split',
                         *provenance, *(column + '_right' for column in provenance),
                         *[(pl.col(name + '_right') - pl.col(name)).alias(name + '_delta')
                           for name in ('recall', 'top1', 'top10', 'mrr', 'wall_seconds')],
                         ((pl.col('top1_right') == 1) & (pl.col('top1') == 0)).alias('rescue'),
                         ((pl.col('top1_right') == 0) & (pl.col('top1') == 1)).alias('loss'))


def paired_interval(paired: pl.DataFrame, metric: str, *, resamples: int = 2000) -> tuple[float, float, float]:
    """Stratified molecule bootstrap of a paired mean; no training-seed sweeps."""
    if resamples <= 0:
        raise ValueError('resamples must be positive')
    strata = [group[metric].to_numpy() for group in paired.partition_by('cell')]
    if not strata or paired.height == 0:
        raise ValueError('empty comparison')
    rng = np.random.default_rng(0)
    totals = np.zeros(resamples)
    for values in strata:
        totals += values[rng.integers(len(values), size=(resamples, len(values)))].sum(axis=1)
    lo, hi = np.quantile(totals / paired.height, [0.025, 0.975])
    return float(paired[metric].mean()), float(lo), float(hi)
