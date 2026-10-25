"""Resumable v13 generator training; invoke only through an mlq CUDA allocation.

The frozen recipe samples three corpus-equivalent epochs. Twenty-five minute
sessions advance that same schedule; they never restart the learning-rate curve.
Validation uses one actual spectrum per development identity. Only that teacher
loss selects weights; clean-embedding greedy reconstruction is diagnostic.

Selection is blind to relatives: `evaluate` passes none, and only each identity's
first acquisition, while training retrieves four (with dropout) and production
generation uses them. A model that gains through its relatives can be selected late
or not at all, and acquisition order moves the selected point. This is the frozen v13
protocol (docs/history/v13-generator-plan.md), kept so that the paused run resumes on
one criterion. Relative-aware selection needs a declared development retrieval (which
corpus, novelty caps, identity rejection) and all-acquisition, equal-identity
reporting; `casmi.denovo.dev_generation`, which the 2026-10-12 update makes the basis
of future choices, also runs without relatives.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from rdkit import Chem

from casmi.batchbuf import layout, views
from casmi.chem import formula_mass, metric_key, parse_formula
from casmi.cuda_graph import GraphedStep, StaticBatch, use_expandable_segments
from casmi.denovo.data import Arrays, Targets, bootstrap_condition, relative_batch
from casmi.denovo.model import Generator, GeneratorConfig
from casmi.denovo.prepare_hash import digest
from casmi.denovo.sample import constrain_logits
from casmi.denovo.tokens import HEAVY, Vocab, heavy_counts, stereo_free
from casmi.training import EMA, ema_decay, lr_at, make_optimizers, set_lr_scale


@dataclass
class Recipe:
    batch: int = 128
    epochs: float = 3.0
    lr: float = 0.0003
    min_lr_frac: float = 0.1
    weight_decay: float = 0.01
    optimizer: str = 'normuon'
    muon_lr: float = 0.005
    muon_wd: float = 0.05
    ema_epochs: float = 0.5
    warmup_epochs: float = 0.05
    bank_size: int = 65536
    bank_refresh: int = 256
    retrieval_k: int = 64
    evaluation_steps: int = 256
    clean_probability: float = 0.1
    relative_dropout: float = 0.2
    workers: int = 4
    initialization: int = 20261011
    embedding_chunk: int = 4096
    plateau_epochs: float = 1.0
    plateau_relative_improvement: float = 0.005


@dataclass
class BatchShape:
    batch: int
    config: GeneratorConfig

    def layout(self):
        b, c = self.batch, self.config
        return layout({'tokens': (np.int64, (b, c.max_len)),
                       'embedding': (np.float32, (b, c.d_embed)),
                       'heavy': (np.float32, (b, len(HEAVY))),
                       'hydrogen': (np.float32, (b,)), 'mass': (np.float32, (b,)),
                       'relative_tokens': (np.int64, (b, c.relatives, c.rel_len)),
                       'relative_embeddings': (np.float32, (b, c.relatives, c.d_embed)),
                       'relative_scores': (np.float32, (b, c.relatives)),
                       'relative_heavy': (np.float32, (b, c.relatives, len(HEAVY)))})

    def views(self, buf):
        return views(buf, self.layout()[0])

    def pack(self, values: dict) -> torch.Tensor:
        buf = np.zeros(self.layout()[1], np.uint8)
        target = self.views(buf)
        for name, value in values.items():
            target[name][:] = value
        return torch.from_numpy(buf)


def teacher_statistics(logits: torch.Tensor, targets: torch.Tensor, pad: int) -> torch.Tensor:
    loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=pad, reduction='sum')
    valid = targets != pad
    correct = ((logits.argmax(-1) == targets) | ~valid).all(-1).float().sum()
    return torch.stack([loss, valid.sum(), correct, valid.any(-1).sum()])


class TrainStep(GraphedStep):
    def __init__(self, model, opts, ema, shape, atoms):
        self.model, self.opts, self.ema, self.atoms = model, opts, ema, atoms
        self.forward = torch.compile(model, dynamic=False, fullgraph=True)
        self.loss = torch.zeros((), device='cuda')
        super().__init__(StaticBatch(shape, torch.device('cuda')), warmup=2)

    def _body(self):
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)
        v = self.batch.views
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            logits = self.forward(v['tokens'][:, :-1], **{k: x for k, x in v.items() if k != 'tokens'},
                                  token_atoms=self.atoms)
            stats = teacher_statistics(logits, v['tokens'][:, 1:], self.model.config.pad)
            loss = stats[0] / stats[1]
        loss.backward()
        for opt in self.opts:
            opt.step()
        self.ema.update()
        self.loss.copy_(loss.detach())


class ReferenceBank:
    """Refresh once per declared interval; exact GPU top-k within the bound bank."""
    def __init__(self, allowed, embeddings, recipe):
        self.allowed, self.embeddings, self.recipe = allowed, embeddings, recipe
        self.rows, self.gpu = None, None
        self.search = torch.compile(lambda e, bank: (e.float() @ bank.T).topk(
            min(recipe.retrieval_k, len(allowed), recipe.bank_size), dim=1), fullgraph=True)

    def refresh(self, step: int):
        generation = step // self.recipe.bank_refresh
        rng = np.random.default_rng(np.random.SeedSequence([20261011, 734, generation]))
        self.rows = rng.choice(self.allowed, min(self.recipe.bank_size, len(self.allowed)), replace=False)
        self.gpu = F.normalize(torch.as_tensor(np.array(self.embeddings[self.rows], dtype=np.float32),
                                               device='cuda'), dim=-1)

    @torch.no_grad()
    def retrieve(self, condition):
        scores, indices = self.search(condition, self.gpu)
        return self.rows[indices.cpu().numpy()], scores.cpu().numpy()


def development_data(condition_dir: Path, vocab: Vocab, max_len: int):
    table = pl.read_parquet(condition_dir / 'validation.parquet')
    held = np.load(condition_dir / 'development.npy')
    calibration = np.load(condition_dir / 'calibration.npz')
    owner = calibration['owner']
    if len(held) != len(table) or len(calibration['molecule']) != len(table):
        raise ValueError('development conditions and structure table are not row-aligned')
    records, unsupported, seen = [], 0, set()
    for row in np.flatnonzero(held):
        s = table['smiles'][int(row)]
        key = metric_key(s)
        if key is None or key in seen:
            continue
        seen.add(key)
        mol = Chem.MolFromSmiles(s)
        canonical = Chem.MolToSmiles(stereo_free(mol))
        encoded = vocab.encode(canonical)
        formula = table['formula'][int(row)]
        try:
            heavy = heavy_counts(formula)
        except KeyError:
            unsupported += 1
            continue
        spectra = np.flatnonzero(owner == row)
        if encoded is None or len(encoded) > max_len or not len(spectra):
            unsupported += 1
            continue
        tokens = np.full(max_len, vocab.pad, np.int64)
        tokens[:len(encoded)] = encoded
        counts = parse_formula(formula)
        records.append({'tokens': tokens, 'heavy': heavy.astype(np.float32),
                        'hydrogen': counts.get('H', 0), 'mass': formula_mass(counts),
                        'embedding': calibration['spectrum'][spectra[0]],
                        'clean': calibration['molecule'][row], 'key': key, 'formula': formula})
    if not records:
        raise ValueError('development set has no representable structures')
    return records, {'identities': len(seen), 'supported': len(records), 'unsupported': unsupported}


@torch.no_grad()
def evaluate(model, shape, atoms, records, vocab, reconstruct=True):
    """Measured-spectrum teacher loss and clean-g(M) autoregressive metric reconstruction."""
    model.eval()
    forward = torch.compile(model, dynamic=False, fullgraph=True)
    encode, step = torch.compile(model.encode, fullgraph=True), torch.compile(model.step, fullgraph=True)
    totals = torch.zeros(4, device='cuda')
    reconstructed = 0
    for start in range(0, len(records), shape.batch):
        actual = records[start:start + shape.batch]
        rows = actual + [actual[-1]] * (shape.batch - len(actual))
        values = {name: np.stack([r[name] for r in rows]) for name in
                  ('tokens', 'embedding', 'heavy', 'hydrogen', 'mass')}
        packed = shape.pack(values).to('cuda')
        v = shape.views(packed)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = forward(v['tokens'][:, :-1], **{k: v[k] for k in ('embedding', 'heavy', 'hydrogen', 'mass')},
                             token_atoms=atoms)
            totals += teacher_statistics(logits[:len(actual)], v['tokens'][:len(actual), 1:], model.config.pad)
            if not reconstruct:
                continue
            v['embedding'].copy_(torch.as_tensor(np.stack([r['clean'] for r in rows]), device='cuda'))
            memory, mask = encode(**{k: v[k] for k in ('embedding', 'heavy', 'hydrogen', 'mass')})
            cache = model.init_cache(memory, mask)
            token = torch.full((shape.batch,), vocab.bos, device='cuda', dtype=torch.long)
            remaining = v['heavy'].clone()
            ids = torch.full((shape.batch, model.config.max_len), vocab.pad, device='cuda', dtype=torch.long)
            ids[:, 0] = token
            done = torch.zeros(shape.batch, device='cuda', dtype=torch.bool)
            for pos in range(1, model.config.max_len):
                logits = step(token, remaining, cache).float()
                logits = constrain_logits(logits, remaining, atoms, vocab)
                logits.masked_fill_(done[:, None], -torch.inf)
                logits[:, vocab.eos] = torch.where(done, 0.0, logits[:, vocab.eos])
                token = logits.argmax(-1)
                remaining -= atoms[token]
                done |= token == vocab.eos
                ids[:, pos] = token
        for row, sequence in zip(actual, ids[:len(actual)].cpu().tolist(), strict=True):
            if vocab.eos not in sequence:
                continue
            smiles = vocab.decode(sequence)
            from rdkit.Chem import rdMolDescriptors
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None and parse_formula(rdMolDescriptors.CalcMolFormula(mol)) == parse_formula(row['formula']):
                reconstructed += metric_key(smiles) == row['key']
    loss, tokens, sequences, n = totals.cpu().tolist()
    model.train()
    metrics = {'development_teacher_loss': loss / tokens,
               'development_teacher_sequence_accuracy': sequences / n, 'development_supported': len(records)}
    if reconstruct:
        metrics['clean_greedy_metric_reconstruction'] = reconstructed / len(records)
    return metrics


def checkpoint(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def binding(paths: list[Path], recipe: Recipe, config: GeneratorConfig) -> dict:
    return {'recipe': asdict(recipe), 'model': asdict(config),
            'inputs': {str(p.resolve()): digest(p) for p in paths}}


def tensorboard_writer(run: Path, completed: int):
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(run / 'tb', purge_step=completed + 1, flush_secs=30)


def run(stack: ExitStack):
    began = time.monotonic()
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', type=Path, required=True)
    ap.add_argument('--arrays', type=Path, required=True)
    ap.add_argument('--conditions', type=Path, required=True)
    ap.add_argument('--bench', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--session-minutes', type=float, default=25)
    ap.add_argument('--batch', type=int, default=128, choices=(128, 256))
    ap.add_argument('--config', type=Path, help='JSON overrides of GeneratorConfig; part of immutable recipe')
    args = ap.parse_args()
    if args.session_minutes <= 0:
        raise ValueError('session duration must be positive')
    recipe = Recipe(batch=args.batch)
    vocab = Vocab(tuple(json.loads((args.corpus / 'vocab.json').read_text())['tokens']))
    config = GeneratorConfig(**(json.loads(args.config.read_text()) if args.config else {}))
    config.vocab, config.pad = len(vocab.tokens), vocab.pad
    arrays = Arrays(args.arrays)
    if arrays.tokens.shape[1] != config.max_len or config.rel_len != config.max_len:
        raise ValueError('complete canonical relative/target sequences must match model token capacity')
    corpus_meta = json.loads((args.corpus / 'manifest.json').read_text())
    provenance = corpus_meta['sources'].get('additional_holdouts')
    if provenance is None or provenance.get('sha256') != digest(args.conditions / 'validation.parquet'):
        raise ValueError('repair corpus with --additional-holdouts validation.parquet before training')
    embeddings = np.load(args.corpus / 'embed/emb.f16.npy', mmap_mode='r')
    done_path = args.corpus / 'embed/emb.done'
    expected_chunks = math.ceil(len(embeddings) / recipe.embedding_chunk)
    if not done_path.exists() or int(done_path.read_text()) != expected_chunks:
        raise ValueError('inverse embedding table is incomplete (emb.done chunk count)')
    actual_embed_meta = json.loads((args.corpus / 'embed/emb.json').read_text())
    if (actual_embed_meta.get('rows') != len(embeddings)
            or actual_embed_meta.get('dimension') != config.d_embed
            or actual_embed_meta.get('chunk') != recipe.embedding_chunk
            or actual_embed_meta.get('checkpoint_sha256') != corpus_meta['expected_checkpoint'].get('sha256')
            or actual_embed_meta.get('input_sha256') != digest(args.corpus / 'embed/db.parquet')):
        raise ValueError('inverse embedding provenance differs from frozen checkpoint/input/shape')
    if actual_embed_meta != corpus_meta['embedding_metadata']:
        raise ValueError('corpus manifest does not certify current inverse embedding provenance')
    fps = np.load(args.corpus / 'fps.npy', mmap_mode='r')
    excluded = np.load(args.bench / 'train_excluded.npy')
    base = pl.read_parquet(args.corpus / 'corpus.parquet', columns=['excluded'])['excluded'].to_numpy()
    if len(excluded) != len(base) or len(embeddings) != len(base) or len(arrays.tokens) != len(base):
        raise ValueError('training masks, structures, arrays and embeddings must be row-aligned')
    if not hasattr(arrays, 'keys'):
        raise ValueError('prepare complete metric identity keys before training')
    allowed = np.flatnonzero(~(excluded | base) & (arrays.keys != b''))
    if not len(allowed):
        raise ValueError('conservative global hard-C3 union leaves no training rows')
    if embeddings.shape[1] != config.d_embed:
        raise ValueError('incompatible inverse embedding dimension')
    for offset in range(0, len(allowed), 32768):
        part = np.asarray(embeddings[allowed[offset:offset + 32768]], dtype=np.float32)
        if not np.isfinite(part).all() or (np.linalg.norm(part, axis=-1) < 0.9).any():
            raise ValueError('allowed inverse embeddings contain invalid or unwritten rows')
    caps = pl.read_parquet(args.bench / 'b2.parquet')['nn_sim'].to_numpy()
    if not len(caps) or not np.isfinite(caps).all():
        raise ValueError('frozen time-split similarities required')
    records, coverage = development_data(args.conditions, vocab, config.max_len)
    calibration = np.load(args.conditions / 'calibration.npz')
    development = np.load(args.conditions / 'development.npy')
    selected = np.flatnonzero(~development[calibration['owner']])
    if not len(selected):
        raise ValueError('no calibration-half residuals remain')
    _, owner_groups = np.unique(calibration['owner'][selected], return_inverse=True)
    residual_rows = [np.flatnonzero(owner_groups == i) for i in range(owner_groups.max() + 1)]
    measured_cosine = (calibration['spectrum'] * calibration['molecule'][calibration['owner']]).sum(-1)
    paths = [args.corpus / 'manifest.json', args.corpus / 'embed/emb.f16.npy', args.arrays / 'manifest.json', args.arrays / 'keys.npy',
             args.bench / 'manifest.json', args.bench / 'train_excluded.npy',
             args.conditions / 'manifest.json', args.conditions / 'calibration.npz',
             args.conditions / 'development.npy', Path(__file__), Path(__file__).with_name('model.py'),
             Path(__file__).with_name('data.py'), Path(__file__).with_name('sample.py'),
             Path(__file__).with_name('tokens.py')]
    bound = binding(paths, recipe, config)
    args.out.mkdir(parents=True, exist_ok=True)
    recipe_path = args.out / 'recipe.json'
    if recipe_path.exists() and json.loads(recipe_path.read_text()) != bound:
        raise ValueError('recipe/input content changed; use a distinct output directory')
    recipe_path.write_text(json.dumps(bound, indent=2) + '\n')
    use_expandable_segments()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('native BF16 CUDA is required; CPU/fp32 execution is unsupported')
    torch.set_float32_matmul_precision('high')
    random.seed(recipe.initialization)
    np.random.seed(recipe.initialization)
    torch.manual_seed(recipe.initialization)
    rng = np.random.default_rng(recipe.initialization)
    model = Generator(config).cuda()
    hidden = [m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)
              and min(m.weight.shape) >= 16 and m.weight is not model.token.weight]
    opts = make_optimizers(model, hidden, recipe)
    per_epoch = math.ceil(len(allowed) / recipe.batch)
    total = math.ceil(recipe.epochs * len(allowed) / recipe.batch)
    ema = EMA(list(model.parameters()), ema_decay(recipe, per_epoch))
    completed, best = 0, float('inf')
    validated_step, evaluation_seconds = 0, 180.0
    progress_step, progress_loss, stopped = 0, float('inf'), False
    reconstruction_epoch, reconstruction_seconds = -1, 180.0
    last = args.out / 'last.pt'
    if last.exists():
        state = torch.load(last, map_location='cuda', weights_only=False)
        if state['binding'] != bound:
            raise ValueError('checkpoint recipe binding differs')
        model.load_state_dict(state['model'])
        for opt, saved in zip(opts, state['optimizers'], strict=True):
            opt.load_state_dict(saved)
        ema.load_state_dict(state['ema'])
        completed, best = state['step'], state['best']
        validated_step = state['validated_step']
        evaluation_seconds = state['evaluation_seconds']
        progress_step, progress_loss, stopped = state['progress_step'], state['progress_loss'], state['stopped']
        reconstruction_epoch, reconstruction_seconds = state['reconstruction_epoch'], state['reconstruction_seconds']
        rng.bit_generator.state = state['numpy_rng']
        random.setstate(state['python_rng'])
        torch.set_rng_state(state['rng_cpu'].cpu())
        torch.cuda.set_rng_state(state['rng_cuda'].cpu())
    # Construct the writer only after CUDA allocation/configuration and resume.
    # Discard events from updates beyond the durable checkpoint on a retry.
    writer = tensorboard_writer(args.out, completed)
    stack.callback(writer.close)
    for split, indices in (('calibration', selected),
                           ('development', np.flatnonzero(development[calibration['owner']]))):
        for quantile, value in zip((10, 50, 90), np.quantile(measured_cosine[indices], [.1, .5, .9]), strict=True):
            writer.add_scalar(f'condition/measured_cosine_{split}_q{quantile}', value, completed)
    atoms = torch.as_tensor(vocab.atoms(), device='cuda')
    residual = torch.as_tensor(calibration['residual'][selected], device='cuda')
    shape = BatchShape(recipe.batch, config)
    train_step = TrainStep(model, opts, ema, shape, atoms)
    bank = ReferenceBank(allowed, embeddings, recipe)
    bank.refresh(completed)
    deadline = began + args.session_minutes * 60
    # Every checkpoint owns the exact RNG state after the last completed update.
    def save():
        checkpoint(last, {'model': model.state_dict(), 'model_config': asdict(config), 'optimizers': [o.state_dict() for o in opts],
                          'ema': ema.state_dict(), 'step': completed, 'total': total, 'best': best, 'binding': bound,
                          'validated_step': validated_step, 'evaluation_seconds': evaluation_seconds,
                          'progress_step': progress_step, 'progress_loss': progress_loss, 'stopped': stopped,
                          'reconstruction_epoch': reconstruction_epoch, 'reconstruction_seconds': reconstruction_seconds,
                          'numpy_rng': rng.bit_generator.state, 'python_rng': random.getstate(),
                          'rng_cpu': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state()})
        status = {'step': completed, 'total': total, 'validated_step': validated_step,
                  'training_complete': completed == total and validated_step == completed,
                  'stopped_for_development_plateau': stopped, 'best_teacher_loss': best}
        temporary = args.out / 'status.json.tmp'
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(args.out / 'status.json')
        writer.flush()
    def validate():
        nonlocal best, validated_step, evaluation_seconds, progress_step, progress_loss, stopped
        nonlocal reconstruction_epoch, reconstruction_seconds
        started = time.monotonic()
        with ema.applied():
            reconstruct = (completed >= per_epoch and completed // per_epoch > reconstruction_epoch) or completed == total
            metrics = evaluate(model, shape, atoms, records, vocab, reconstruct=reconstruct)
            if reconstruct:
                reconstruction_epoch = completed // per_epoch
                metrics['clean_greedy_metric_reconstruction_all_identities'] = (
                    metrics['clean_greedy_metric_reconstruction'] * len(records) / coverage['identities'])
            metrics |= {'step': completed, **coverage}
            value = metrics['development_teacher_loss']
            if not math.isfinite(value):
                raise FloatingPointError('nonfinite development teacher loss; checkpoint selection aborted')
            improved = value < best
            if improved:
                best = value
                checkpoint(args.out / 'best.pt', {'model': model.state_dict(), 'model_config': asdict(config),
                                                 'step': completed, 'metrics': metrics, 'binding': bound})
            if value < progress_loss * (1 - recipe.plateau_relative_improvement):
                progress_step, progress_loss = completed, value
            stopped = (completed >= per_epoch and
                       completed - progress_step >= recipe.plateau_epochs * per_epoch)
            for name, value in metrics.items():
                if name != 'step':
                    writer.add_scalar(f'val/{name}', value, completed)
            writer.add_scalar('val/best_teacher_loss', best, completed)
            writer.add_scalar('val/selected_best', int(improved), completed)
        validated_step = completed
        seconds = time.monotonic() - started
        if reconstruct:
            reconstruction_seconds = seconds
        else:
            evaluation_seconds = seconds
        save()

    def evaluation_budget():
        needs_reconstruction = (completed >= per_epoch and completed // per_epoch > reconstruction_epoch) or completed == total
        return 1.2 * (reconstruction_seconds if needs_reconstruction else evaluation_seconds)

    # Deferred validation is retried before new updates, including a final checkpoint.
    if completed > validated_step and (completed % recipe.evaluation_steps == 0 or completed == total):
        if deadline - time.monotonic() <= evaluation_budget():
            save()
            print(json.dumps({'session_complete': True, 'pending_validation': completed}), flush=True)
            return
        validate()
    logged_step, logged_time = completed, time.monotonic()
    while completed < total and not stopped and time.monotonic() < deadline:
        end = min(total, (completed // recipe.evaluation_steps + 1) * recipe.evaluation_steps)
        dataset = Targets(args.arrays, allowed, vocab, recipe.batch, end, start=completed)
        loader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=recipe.workers,
                                             prefetch_factor=2, pin_memory=False)
        for target in loader:
            if completed % recipe.bank_refresh == 0:
                bank.refresh(completed)
            rows = target['row'].numpy()
            gm = torch.as_tensor(np.array(embeddings[rows], dtype=np.float32), device='cuda')
            condition, _ = bootstrap_condition(gm, residual, residual_rows, rng, recipe.clean_probability)
            relative_rows, scores = bank.retrieve(condition)
            rel = relative_batch(relative_rows, scores, rows, rng.choice(caps, len(rows)), arrays,
                                 embeddings, fps, config.relatives, rng, recipe.relative_dropout)
            noisy = condition.cpu().numpy()
            values = {'tokens': target['tokens'].numpy(), 'embedding': noisy,
                      'heavy': target['counts'].numpy()[:, :-1], 'hydrogen': target['counts'].numpy()[:, -1],
                      'mass': target['mass'].numpy(), **rel}
            set_lr_scale(opts, lr_at(completed, total, max(1, int(recipe.warmup_epochs * per_epoch)), recipe) / recipe.lr)
            train_step(shape.pack(values))
            completed += 1
            if completed % 32 == 0:
                train_loss = float(train_step.loss)
                if not math.isfinite(train_loss):
                    raise FloatingPointError('nonfinite training loss; preserving previous checkpoint')
                now = time.monotonic()
                writer.add_scalar('train/loss', train_loss, completed)
                writer.add_scalar('train/no_relative_fraction',
                                  float((~(rel['relative_tokens'] != vocab.pad).any(axis=(1, 2))).mean()), completed)
                simulated_cosine = (noisy * np.asarray(embeddings[rows], dtype=np.float32)).sum(-1)
                for quantile, value in zip((10, 50, 90), np.quantile(simulated_cosine, [.1, .5, .9]), strict=True):
                    writer.add_scalar(f'condition/simulated_cosine_q{quantile}', value, completed)
                writer.add_scalar('train/lr', lr_at(completed - 1, total,
                                  max(1, int(recipe.warmup_epochs * per_epoch)), recipe), completed)
                writer.add_scalar('perf/session_seconds', now - began, completed)
                writer.add_scalar('perf/steps_per_s', (completed - logged_step) / (now - logged_time), completed)
                logged_step, logged_time = completed, now
            if time.monotonic() >= deadline:
                break
        del loader, dataset
        save()
        if completed == end and deadline - time.monotonic() > evaluation_budget():
            validate()
        elif completed == end:
            break
    save()
    print(json.dumps({'session_complete': True, 'training_complete': completed == total,
                      'step': completed, 'total': total, 'stopped_for_development_plateau': stopped}), flush=True)


def main():
    with ExitStack() as stack:
        run(stack)


if __name__ == '__main__':
    main()
