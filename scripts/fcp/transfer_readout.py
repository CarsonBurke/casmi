"""Static whole-query BF16 readouts with FP32 listwise reductions and explicit nesting.

This file imports the archived W1 rank/query APIs only for labels, weights and
shortlist semantics. It never loads an archived forward model.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn


def file_hash(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            hasher.update(block)
    return hasher.hexdigest()


def exclusion_sets(folds, outer, inner=None):
    held = {outer} if inner is None else {outer, inner}
    return ~np.isin(folds, list(held))


def listwise_loss(scores, truth, valid, weights):
    present = truth.logical_and(valid).any(-1) & (weights > 0)
    scores = scores.float().masked_fill(~valid, -torch.inf)
    # Mask BEFORE logsumexp: its backward is undefined on an all-infinite row.
    positive = torch.logsumexp(torch.where(present[:, None], scores.masked_fill(~truth, -torch.inf), 0), -1)
    normalizer = torch.logsumexp(torch.where(present[:, None], scores, 0), -1)
    used = torch.where(present, weights.float(), torch.zeros_like(weights.float()))
    return ((normalizer - positive) * used).sum() / used.sum().clamp_min(1e-30)


class StaticReadout(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.h = nn.Sequential(nn.Linear(8, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.h[-1].weight)
        nn.init.zeros_(self.h[-1].bias)
        self.a = nn.Parameter(torch.ones(()))

    def forward(self, density, descriptors, peak_weight, ll, valid, peak_valid):
        # Shapes B,C,P and B,P,4. Invalid candidates cannot affect query contrasts.
        supported = torch.isfinite(density) & valid[:, :, None] & peak_valid[:, None, :]
        d = density.float().masked_fill(~supported, -torch.inf)
        best = d.amax(1, keepdim=True)
        relative = torch.where(supported, d - torch.where(torch.isfinite(best), best, 0), -torch.inf)
        reach = supported.float().sum(1) / valid.sum(1).clamp_min(1)[:, None]
        desc = descriptors[:, None, :, :].expand(-1, density.shape[1], -1, -1)
        x = torch.cat([torch.stack([torch.tanh(d / 8), torch.sigmoid(d), torch.tanh(relative / 8),
                                   reach[:, None, :].expand_as(d)], -1), desc], -1)
        correction = self.h(x).squeeze(-1).float()
        correction = correction * peak_weight[:, None, :] * peak_valid[:, None, :]
        return self.a.float() * ll.float() + correction.sum(-1)


class StaticTable(nn.Module):
    """Resident flat peak cache; query gathers always have the same full dimensions."""
    def __init__(self, peaks, scores, qids, device):
        super().__init__()
        layout = pl.read_parquet(peaks / 'cands.parquet').join(scores, on=['qid', 'ik14'], how='left').sort('qid', 'ik14')
        qlayout = pl.read_parquet(peaks / 'queries.parquet')
        qmap = {r['qid']: r for r in qlayout.to_dicts()}
        grouped = {q: frame for (q,), frame in layout.group_by('qid', maintain_order=True)}
        self.rows = layout
        self.qids = np.asarray(qids)
        C = max(len(frame) for frame in grouped.values())
        P = max(row['n_peaks'] for row in qmap.values())
        Q = len(qids) + 1  # final query is padding
        off = np.zeros((Q, C), np.int64)
        ll = np.zeros((Q, C), np.float32)
        valid = np.zeros((Q, C), bool)
        label = np.zeros((Q, C), bool)
        qo, npk = np.zeros(Q, np.int64), np.zeros(Q, np.int64)
        for i, q in enumerate(qids):
            if q not in grouped or q not in qmap:
                continue  # all-query evaluation later retains these absent-list failures
            rows = grouped[q]
            n = len(rows)
            off[i, :n] = rows['peak_off'].fill_null(0).to_numpy()
            values = rows['fwd_ll'].fill_null(float('nan')).to_numpy()
            ll[i, :n] = np.where(np.isfinite(values), values, 0)
            valid[i, :n] = np.isfinite(values) & (qmap[q]['n_peaks'] > 0)
            label[i, :n] = rows['is_true'].to_numpy()
            qo[i], npk[i] = qmap[q]['peak_off'], qmap[q]['n_peaks']
        for name, array in [('off', off), ('ll', ll), ('valid', valid), ('label', label), ('qo', qo), ('npk', npk),
                            ('dens', np.r_[np.load(peaks / 'dens.npy'), np.float16(-np.inf)]),
                            ('desc', np.concatenate([np.load(peaks / 'desc.npy'), np.zeros((1, 4), np.float32)])),
                            ('w', np.r_[np.load(peaks / 'w.npy'), np.float32(0)])]:
            self.register_buffer(name, torch.as_tensor(array, device=device))
        self.register_buffer('position', torch.arange(P, device=device))
        self.C, self.P, self.padding = C, P, Q - 1

    def batch(self, indices):
        pv = self.position[None, :] < self.npk[indices, None]
        valid = self.valid[indices]
        dp = self.off[indices, :, None] + self.position[None, None, :]
        dp = torch.where(valid[:, :, None] & pv[:, None, :], dp, len(self.dens) - 1)
        qp = self.qo[indices, None] + self.position[None, :]
        qp = torch.where(pv, qp, len(self.w) - 1)
        return self.dens[dp], self.desc[qp], self.w[qp], self.ll[indices], valid, pv


def fit(args):
    spec = importlib.util.spec_from_file_location('fcp_frozen_coordinator', Path(__file__).with_name('coordinator.py'))
    coordinator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(coordinator)
    coordinator.verify_worker(args.manifest, 'rank_source', Path(__file__))
    from casmi.eval.report import query_weights, truth_popularity
    from casmi.queries import read_queries
    from casmi.rank import stage2_shortlist
    session_start = time.monotonic()
    if not torch.cuda.is_available():
        raise ValueError('readout requires CUDA; no CPU fallback')
    full, short = stage2_shortlist(args.pool, args.rerank, 500)
    scores = full.filter(pl.Series(short)).select('qid', 'ik14', 'is_true').join(
        pl.read_parquet(args.scores), on=['qid', 'ik14'], how='left')
    mapping = pl.read_parquet(args.folds).sort('qid')
    qids, fold = mapping['qid'].to_numpy(), mapping['fold'].to_numpy()
    table = StaticTable(args.peaks, scores, qids, 'cuda')
    # Full queries and all peaks, fixed batch selected from peak-cell memory budget.
    batch_queries = max(1, min(32, 2 ** int(np.floor(np.log2(max(1, 4194304 // (table.C * table.P)))))))
    context = {'folds_sha256': file_hash(args.folds),
               'scores_sha256': file_hash(args.scores),
               'source_sha256': file_hash(Path(__file__)),
               'input_hashes': {name: file_hash(getattr(args, name)) for name in ('pool', 'rerank', 'queries')},
               'shape': {'queries': batch_queries, 'candidates': table.C, 'peaks': table.P},
               'peak_hashes': {p.name: file_hash(p)
                               for p in args.peaks.iterdir() if p.is_file()}}
    weights = dict(query_weights(read_queries(args.queries), truth_popularity(full), pools={'np': 1., 'pub': 1.}).iter_rows())
    weight = torch.tensor([weights.get(int(q), 0.) for q in qids] + [0.], device='cuda', dtype=torch.float32)
    eligible = (table.label & table.valid).any(1).cpu().numpy()[:-1] & (weight[:-1].cpu().numpy() > 0)
    args.out.mkdir(parents=True, exist_ok=True)
    # Stable parameter storage lets every exclusion fit reuse compiled kernels.
    # Reset tensor values, optimizer and schedule; never carry training across fits.
    torch.manual_seed(0)
    shared_model = StaticReadout().cuda()
    initial = {name: value.detach().clone() for name, value in shared_model.state_dict().items()}
    subsets = [(f,) for f in range(5)] + [(f, g) for f in range(5) for g in range(f + 1, 5)]
    if args.predict_only:
        subsets = []
    elif args.exclude:
        excluded = tuple(sorted(set(args.exclude)))
        if excluded not in subsets:
            raise ValueError('one or two distinct exclusion folds required')
        subsets = [excluded]
    for excluded in subsets:
        path = args.out / ('exclude_' + '_'.join(map(str, excluded)) + '.pt')
        if path.exists():
            prior = torch.load(path, map_location='cpu', weights_only=False)
            if prior.get('context') != context or tuple(prior.get('excluded', ())) != excluded:
                raise ValueError('cached nested readout has different inputs/configuration')
            continue
        model = shared_model.train()
        model.load_state_dict(initial)
        opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
        train = np.flatnonzero(eligible & ~np.isin(fold, excluded))
        if not len(train):
            raise ValueError('empty nested readout training set')
        batches = (len(train) + batch_queries - 1) // batch_queries
        def schedule(step, total_steps=20 * batches):
            return .5 * (1 + np.cos(np.pi * step / total_steps))
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
        def objective(indices, active=model):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                score = active(*table.batch(indices))
            return listwise_loss(score, table.label[indices], table.valid[indices], weight[indices])
        compiled = torch.compile(objective, fullgraph=True, mode='reduce-overhead')
        rng = np.random.default_rng(0)
        resume = path.with_suffix('.resume.pt')
        epoch, cursor, order = 0, 0, None
        if resume.exists():
            state = torch.load(resume, weights_only=False)
            if state.get('context') != context or tuple(state['excluded']) != excluded:
                raise ValueError('readout resume input/configuration mismatch')
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            rng.bit_generator.state = state['rng']
            epoch, cursor, order = state['epoch'], state['cursor'], state['order']
        while epoch < 20:
            if order is None:
                order = rng.permutation(train)
            for start in range(cursor, len(order), batch_queries):
                indices = np.full(batch_queries, table.padding, np.int64)
                batch = order[start:start + batch_queries]
                indices[:len(batch)] = batch
                opt.zero_grad(set_to_none=True)
                loss = compiled(torch.as_tensor(indices, device='cuda'))
                loss.backward()
                opt.step()
                scheduler.step()
                cursor = start + len(batch)
                if time.monotonic() - session_start >= 25 * 60:
                    temporary = resume.with_suffix('.partial')
                    torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'scheduler': scheduler.state_dict(),
                        'rng': rng.bit_generator.state, 'epoch': epoch, 'cursor': cursor, 'order': order,
                        'context': context, 'excluded': excluded}, temporary)
                    temporary.replace(resume)
                    raise SystemExit(75)  # coordinator queues another exact continuation session
            epoch, cursor, order = epoch + 1, 0, None
        temporary = path.with_suffix('.partial')
        torch.save({'model': model.state_dict(), 'excluded': excluded, 'epochs': 20, 'context': context}, temporary)
        temporary.replace(path)
        resume.unlink(missing_ok=True)
    if args.exclude:
        return
    # Every outer table's train rows exclude its own fold and the recipient's fold.
    for outer in range(5):
        outputs = []
        for recipient in range(5):
            excluded = tuple(sorted({outer, recipient}))
            model = shared_model.eval()
            state = torch.load(args.out / ('exclude_' + '_'.join(map(str, excluded)) + '.pt'), weights_only=False)
            model.load_state_dict(state['model'])
            def predict(indices, active=model):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    score = active(*table.batch(indices))
                score = score.masked_fill(~table.valid[indices], -torch.inf)
                best = score.amax(1, keepdim=True)
                return score - torch.where(torch.isfinite(best), best, 0)
            compiled = torch.compile(predict, fullgraph=True, mode='reduce-overhead')
            qs = np.flatnonzero(fold == recipient)
            with torch.no_grad():
                for start in range(0, len(qs), batch_queries):
                    idx = np.full(batch_queries, table.padding, np.int64)
                    batch = qs[start:start + batch_queries]
                    idx[:len(batch)] = batch
                    predictions = compiled(torch.as_tensor(idx, device='cuda')).cpu().numpy()
                    for local, i in enumerate(batch):
                        rows = table.rows.filter(pl.col('qid') == int(qids[i]))
                        if rows.is_empty():
                            continue
                        valid = table.valid[i, :len(rows)].cpu().numpy()
                        outputs.append(rows.select('qid', 'ik14').with_columns(
                            pl.Series('fwd_readout', np.where(valid, predictions[local, :len(rows)], np.nan), nan_to_null=True)))
        temporary = args.out / f'outer{outer}.partial'
        pl.concat(outputs).sort('qid', 'ik14').write_parquet(temporary)
        temporary.replace(args.out / f'outer{outer}.parquet')
    (args.out / 'complete.json').write_text(json.dumps({'context': context, 'nested_fits': 15,
        'outputs': {path.name: file_hash(path) for path in args.out.glob('outer*.parquet')}}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pool', 'rerank', 'queries', 'scores', 'peaks', 'folds', 'out', 'manifest'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--exclude', type=int, choices=range(5), nargs='+')
    parser.add_argument('--predict-only', action='store_true')
    fit(parser.parse_args())


if __name__ == '__main__':
    main()
