"""Source-bound A/F trainer. Execution requires separate queued native-BF16 CUDA authority.

Importing this entry point and inspecting its CLI never imports torch. A packet
must verify before any model, tensor runtime, or cache is loaded.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from casmi.denovo.alignment_sampling import IdentitySampler
from casmi.denovo.alignment_selection import canonical_digest, verify_sources


@dataclass(frozen=True)
class Recipe:
    arm: str
    justification: str
    epochs: int = 12
    batch: int = 512
    hidden_dim: int = 512
    temperature: float = .07
    contrast_weight: float = 1.
    lr: float = .0003
    muon_lr: float = .01
    weight_decay: float = .01
    muon_wd: float = .01
    optimizer: str = 'normuon'
    min_lr_frac: float = .1
    ema_epochs: float = 1.

    def __post_init__(self):
        if (self.arm not in ('A', 'F') or type(self.epochs) is not int or self.epochs != 12 or type(self.batch) is not int or self.batch < 1 or
                type(self.hidden_dim) is not int or self.hidden_dim < 1 or not self.justification.strip() or
                not all(math.isfinite(x) for x in (self.temperature, self.contrast_weight, self.lr, self.muon_lr,
                    self.weight_decay, self.muon_wd, self.min_lr_frac, self.ema_epochs)) or
                self.temperature <= 0 or self.contrast_weight < 0 or min(self.lr, self.muon_lr, self.ema_epochs) <= 0 or
                min(self.weight_decay, self.muon_wd) < 0 or not 0 <= self.min_lr_frac <= 1 or
                self.optimizer not in ('muon', 'normuon')):
            raise ValueError('fixed 12-epoch matched A/F recipe required')


def paired_recipe(document, arm):
    if set(document) != {'A', 'F'} or arm not in document:
        raise ValueError('both matched A/F recipes required')
    recipes = {key: Recipe(**value) for key, value in document.items()}
    a, f = (asdict(recipes[key]) for key in ('A', 'F'))
    if a.pop('arm') != 'A' or f.pop('arm') != 'F' or a != f:
        raise ValueError('A/F recipes must match except arm')
    return recipes[arm]


class CalibrationSelection:
    """Streaming minimum of per-epoch EMA all-acquisition equal-identity loss.

    Gate outputs are never consulted. Exact ties retain the earliest epoch.
    History binds every completed epoch for deterministic epoch-boundary resume.
    """

    def __init__(self, contract, history=()):
        self.contract = contract
        self.history = []
        for epoch, score in history:
            self._append(epoch, score)

    def _append(self, epoch, score):
        if epoch != len(self.history) + 1 or epoch > 12 or not math.isfinite(score):
            raise ValueError('ordered finite calibration epoch history required')
        self.history.append((epoch, float(score)))

    def observe(self, epoch, predictions, targets, *, is_ema):
        if is_ema is not True:
            raise ValueError('EMA checkpoint selection required')
        score = self.contract.calibration_loss(predictions, targets)
        previous = min((s for _, s in self.history), default=math.inf)
        self._append(epoch, score)
        return score, score < previous

    @property
    def best(self):
        if not self.history:
            return None
        return min(self.history, key=lambda pair: pair[1])


def validate_embeddings(payload, structures, ownership):
    """Targets use original structure order; spectra use new retained ownership order."""
    gm, fs, formula = (payload[k] for k in ('molecule', 'spectrum', 'formula'))
    owner, spectra = ownership['original_prepared_owner'], ownership['store_spectrum_indices']
    if (not np.array_equal(payload['owner'], owner) or not np.array_equal(payload['spectra'], spectra) or
            gm.ndim != 2 or fs.ndim != 2 or formula.ndim != 2 or len(gm) != len(structures) or
            len(formula) != len(gm) or len(fs) != len(owner) or gm.shape[1] != fs.shape[1] or formula.shape[1] != 13):
        raise ValueError('embedding structure/retained ownership order differs')
    for a in (gm, fs, formula):
        if a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError('finite float32 cached embeddings/features required')
    for a in (gm, fs):
        if not np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5, rtol=1e-5):
            raise ValueError('unit cached embeddings required')
    return gm, fs, formula, owner


def train(args):
    # This ordering is a security/provenance contract, not an optimization.
    from casmi.denovo.alignment_packet import verify_loaded_modules, verify_training_packet
    packet = verify_training_packet(args.packet, expected_sha256=args.packet_sha256,
                                    source_root=args.source_root, runtime_root=args.runtime_root)
    def data(role):
        return args.source_root / packet['data_files'][role]['path']
    recipe = paired_recipe(json.loads(data('recipe').read_text()), args.arm)
    contract = packet['_selection_contract']

    import polars as pl
    structures = pl.read_parquet(data('structures'))
    ownership = np.load(data('ownership'), allow_pickle=False)
    payload = np.load(data('training_embeddings'), allow_pickle=False)
    gm, fs, formula, owner = validate_embeddings(payload, structures, ownership)
    metadata = pl.read_parquet(data('spectrum_metadata'), columns=['lib'])
    libraries = metadata['lib'].to_numpy()[ownership['store_spectrum_indices']]
    keys, dev = structures['metric_key'].to_numpy(), structures['development'].to_numpy()
    sampler = IdentitySampler(owner, keys, dev, libraries)
    budget = sampler.budget(recipe.batch)
    calibration = np.load(data('calibration'), allow_pickle=False)
    validation = pl.read_parquet(data('validation'))
    development = np.load(data('development'), allow_pickle=False)
    contract.validate_cache(owner=calibration['owner'], spectra=calibration['spectra'],
                            metric_keys=validation['key'].to_numpy(), mol_ids=validation['mol_id'].to_numpy(),
                            development=development)
    cf = np.load(data('calibration_formula'), allow_pickle=False)
    if cf.shape != (len(validation), 13) or cf.dtype != np.float32 or not np.isfinite(cf).all():
        raise ValueError('bound calibration formula feature rows required')
    contract._vectors(calibration['spectrum'], calibration['molecule'])

    import torch

    from casmi.denovo.alignment import AlignmentConfig, MeasuredAlignment, alignment_loss
    from casmi.training import EMA, lr_at, make_optimizers
    verify_loaded_modules(args.runtime_root, packet['runtime_sources'])
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('queued native BF16 CUDA required')
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(0)
    config = AlignmentConfig(gm.shape[1], formula.shape[1], recipe.hidden_dim, recipe.arm)
    model = MeasuredAlignment(config).cuda()
    hidden = [m.weight for m in model.encoder if isinstance(m, torch.nn.Linear)]
    opts = make_optimizers(model, hidden, recipe)
    per_epoch, total = budget['steps_per_epoch'], budget['total_steps']
    ema = EMA(list(model.parameters()), 1 - 1 / max(1, recipe.ema_epochs * per_epoch))
    gm_gpu, fs_gpu, formula_gpu = [torch.from_numpy(a).cuda() for a in (gm, fs, formula)]
    owner_gpu = torch.from_numpy(owner).cuda()
    identity_gpu = torch.from_numpy(np.unique(keys, return_inverse=True)[1]).cuda()
    cs_gpu, cf_gpu = [torch.from_numpy(a).cuda() for a in (calibration['spectrum'], cf)]
    co_gpu = torch.from_numpy(calibration['owner']).cuda()
    binding = {'packet_sha256': args.packet_sha256, 'recipe': asdict(recipe), 'model_config': asdict(config),
               'sampling': budget, 'sampler_binding': sampler.binding,
               'selection_sha256': contract.sha256, 'selection': 'calibration-all-acquisition-equal-identity-EMA',
               'parameter_count': sum(p.numel() for p in model.parameters())}

    @torch.compile(fullgraph=True, dynamic=False)
    def objective(ids):
        target_owner = owner_gpu[ids]
        # Exactly one acquisition per draw; adapt each acquisition before aggregation.
        predicted = model(fs_gpu[ids], formula_gpu[target_owner])
        return alignment_loss(predicted, gm_gpu[target_owner], identity_gpu[target_owner],
                              recipe.temperature, recipe.contrast_weight)

    @torch.compile(fullgraph=True, dynamic=False)
    def training_predict(ids):
        return model(fs_gpu[ids], formula_gpu[owner_gpu[ids]])

    @torch.compile(fullgraph=True, dynamic=False)
    def predict(ids):
        return model(cs_gpu[ids], cf_gpu[co_gpu[ids]])

    def save(path, state):
        temporary = path.with_suffix('.tmp')
        torch.save(state, temporary)
        temporary.replace(path)

    args.out.mkdir(parents=True, exist_ok=True)
    resume, step, selector = args.out / 'last.pt', 0, CalibrationSelection(contract)
    if resume.exists():
        state = torch.load(resume, map_location='cuda', weights_only=False)
        if state['binding'] != binding or state['step'] % per_epoch or not 0 <= state['step'] <= total:
            raise ValueError('resume binding or epoch boundary differs')
        model.load_state_dict(state['model'])
        for opt, saved in zip(opts, state['optimizers'], strict=True):
            opt.load_state_dict(saved)
        ema.load_state_dict(state['ema'])
        sampler.load_state_dict(state['sampler'])
        selector = CalibrationSelection(contract, state['selection_history'])
        step = state['step']
        if len(selector.history) != step // per_epoch or sampler.draws != step * recipe.batch:
            raise ValueError('resume selection/sampling budget differs')
        torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
    selection_ids = np.asarray([i for r in contract.calibration for i in r['eligible_calibration_npz_rows']], dtype=np.int64)
    while step < total:
        ids = torch.from_numpy(sampler.sample(recipe.batch)).cuda()
        for opt in opts:
            for group in opt.param_groups:
                group['lr'].fill_(group['base_lr'] * lr_at(step, total, per_epoch, recipe) / recipe.lr)
            opt.zero_grad(set_to_none=True)
        losses, angular, contrast = objective(ids)
        loss = losses.mean()
        loss.backward()
        for opt in opts:
            opt.step()
        ema.update()
        step += 1
        if step % per_epoch:
            continue
        if not math.isfinite(float(loss.detach())):
            raise FloatingPointError('nonfinite alignment objective')
        # Only calibration acquisitions are adapted for selection; gate entries are
        # untouched unit placeholders required by the complete-cache shape contract.
        predictions = calibration['spectrum'].copy()
        with torch.no_grad(), ema.applied():
            for start in range(0, len(selection_ids), recipe.batch):
                chunk = selection_ids[start:start + recipe.batch]
                padded = np.resize(chunk, recipe.batch)
                predictions[chunk] = predict(torch.from_numpy(padded).cuda())[:len(chunk)].cpu().numpy()
        # Adapter-held-out diagnostics are never checkpoint selection. Their source
        # inverse exposure differs from selection/gate; label them separately.
        diagnostic = {}
        dev_ids = np.flatnonzero(dev[owner])
        if len(dev_ids):
            errors = np.empty(len(dev_ids), dtype=np.float64)
            with torch.no_grad(), ema.applied():
                for start in range(0, len(dev_ids), recipe.batch):
                    chunk = dev_ids[start:start + recipe.batch]
                    padded = np.resize(chunk, recipe.batch)
                    prediction = training_predict(torch.from_numpy(padded).cuda())[:len(chunk)].cpu().numpy()
                    errors[start:start + len(chunk)] = 1 - np.sum(prediction * gm[owner[chunk]], axis=1)
            identity, inverse = np.unique(keys[owner[dev_ids]], return_inverse=True)
            identity_error = np.bincount(inverse, weights=errors) / np.bincount(inverse)
            diagnostic['adapter_dev_identity_angular'] = float(identity_error.mean())
            dev_e180 = np.zeros(len(identity), dtype=bool)
            np.logical_or.at(dev_e180, inverse, libraries[dev_ids] == 'enveda-180')
            for label, mask in (('e180-containing', dev_e180), ('other', ~dev_e180)):
                diagnostic['adapter_dev_' + label] = {'identities': int(mask.sum()),
                    'angular': float(identity_error[mask].mean()) if mask.any() else None}
        for label in ('e180-containing', 'other'):
            losses = [float(np.mean(1 - predictions[r['eligible_calibration_npz_rows']] @
                      calibration['molecule'][r['validation_row']])) for r in contract.calibration
                      if r['eligible_acquisition_count'] and r['reporting_stratum'] == label]
            diagnostic['calibration_' + label] = {'identities': len(losses),
                'angular': float(np.mean(losses)) if losses else None}
        epoch = step // per_epoch
        score, improved = selector.observe(epoch, predictions, calibration['molecule'], is_ema=True)
        state = {'binding': binding, 'model': model.state_dict(), 'optimizers': [o.state_dict() for o in opts],
                 'ema': ema.state_dict(), 'step': step, 'sampler': sampler.state_dict(),
                 'selection_history': selector.history, 'diagnostics': diagnostic, 'torch_rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all()}
        verify_sources(args.runtime_root, packet['runtime_sources'])
        verify_loaded_modules(args.runtime_root, packet['runtime_sources'])
        # Save selected EMA before committing last: interrupted publication retries
        # the preceding epoch instead of losing an improved checkpoint.
        if improved:
            with ema.applied():
                save(args.out / 'best.pt', {**state, 'model': model.state_dict(), 'selected_epoch': epoch})
        save(resume, state)
        print(json.dumps({'epoch': epoch, 'calibration_angular': score, 'selected': improved,
                          'training_draws': sampler.draws, 'last_batch_train_objective': float(loss.detach()),
                          'last_batch_train_angular': float(angular.detach().mean()), 'last_batch_train_contrast': float(contrast.detach().mean()),
                          'diagnostics': diagnostic, 'binding_sha256': canonical_digest(binding)}), flush=True)
    verify_training_packet(args.packet, expected_sha256=args.packet_sha256,
                           source_root=args.source_root, runtime_root=args.runtime_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('packet', 'source-root', 'runtime-root', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--packet-sha256', required=True)
    parser.add_argument('--arm', choices=('A', 'F'), required=True)
    train(parser.parse_args())


if __name__ == '__main__':
    main()
