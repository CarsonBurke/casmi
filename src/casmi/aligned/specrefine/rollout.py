"""KV-cached rollouts that retain the behavior support and chosen token probabilities."""

import torch
from torch.nn import functional as F

from casmi.aligned.specrefine.objective import nucleus_logits
from casmi.aligned.writer import Writer, evidence_fields
from casmi.denovo.fast_decode import GuidedDecodeWorkspace
from casmi.denovo.model import count_features


class Rollout(GuidedDecodeWorkspace):
    def __init__(self, model, vocab, memory, mask, ctx_mem, ctx_mask, *, width, length, temperature, top_p):
        super().__init__(
            model, vocab, memory, mask, None, None, model.token_atoms, width, length,
            temperature=temperature, graph_chunk=8, ctx_mem=ctx_mem, ctx_mask=ctx_mask, use_prior=False,
            compact_cross=True, grouped_cross=True,
        )
        self.top_p = top_p
        self.behavior_logp = self.score_cond.new_zeros(self.total, length - 1)
        self.nucleus = torch.zeros(
            self.total, length - 1, len(vocab.tokens), dtype=torch.bool, device=memory.device,
        )

    def _cond_probs(self, logits_cond):
        allowed = self.atoms[None].le(self.remaining[:, None]).all(-1)
        allowed[:, self.vocab.pad] = False
        allowed[:, self.vocab.bos] = False
        allowed[:, self.vocab.eos] = self.remaining.eq(0).all(-1)
        allowed &= ~self.done[:, None]
        allowed[:, self.vocab.eos] |= self.done
        logits = logits_cond.float().masked_fill(~allowed, -torch.inf)
        logits[:, self.vocab.eos] = torch.where(self.done, 0.0, logits[:, self.vocab.eos])
        logp = F.log_softmax(logits, -1)
        log_behavior = F.log_softmax(nucleus_logits(logits / self.temperature, self.top_p), -1)
        return logp, log_behavior, log_behavior.exp()

    def _finish_sample(self, logp_cond, log_behavior, next_token):
        position = (self.cond_cache.position - 1).reshape(1)
        chosen = log_behavior.gather(-1, next_token[:, None])
        self.behavior_logp.index_copy_(1, position, chosen)
        self.nucleus.index_copy_(1, position, log_behavior.isfinite()[:, None])
        super()._finish_sample(logp_cond, log_behavior, next_token)

    def draw(self, heavy):
        self.capture(heavy)
        self.reset(heavy)
        for _ in range((self.length - 1) // self.graph_chunk):
            self.graph.replay()
            if bool(self.done.all()):
                break
        if self.remainder_graph is not None and not bool(self.done.all()):
            self.remainder_graph.replay()
        return self.ids, self.done


DECODER_MODULES = ("token", "position", "remaining", "decoder", "decoder_norm", "ctx_attn")


def decoder_only(model: Writer) -> list[torch.nn.Parameter]:
    """Keep the entire blind-formula computation at the SFT weights."""
    model.eval().requires_grad_(False)
    parameters = []
    for name in DECODER_MODULES:
        module = getattr(model, name).requires_grad_(True)
        parameters.extend(module.parameters())
    return parameters


def encode(model, formula, v):
    c = model.config
    ctx = v["c_idx"]
    analog = v["p_analog"]
    tokens = v["c_tok"]
    ev = {k: v[k] for k in evidence_fields(c)}
    memory, mask = model.encode(
        formula, **ev, p_analog=analog, c_idx=ctx, c_present=tokens.ne(c.pad).any(-1),
    )
    ctx_memory, ctx_mask = model.encode_context(
        formula[ctx], memory[ctx, 1 + c.spectra:], tokens, v["c_formula"], v["c_feat"], analog, p_w=v["p_w"][ctx],
    )
    num_rows = formula.shape[0]
    full_ctx = ctx_memory.new_zeros((num_rows, *ctx_memory.shape[1:])).index_copy_(0, ctx, ctx_memory)
    full_mask = ctx_mask.new_zeros((num_rows, *ctx_mask.shape[1:])).index_copy_(0, ctx, ctx_mask)
    return memory, mask, full_ctx, full_mask


def sampled_prefix(model, vocab, ids, heavy, owner, nucleus):
    inputs, targets = ids[:, :-1], ids[:, 1:]
    remaining = heavy[owner, None] - model.token_atoms[inputs].cumsum(1)
    active = inputs.eq(vocab.eos).cumsum(-1).eq(0) & targets.ne(vocab.pad)
    allowed = model.token_atoms.le(remaining[..., None, :]).all(-1)
    allowed[..., vocab.bos] = False
    allowed[..., vocab.pad] = False
    allowed[..., vocab.eos] = remaining.eq(0).all(-1)
    fallback = torch.arange(allowed.shape[-1], device=allowed.device).eq(vocab.eos)
    allowed = torch.where(active[..., None], allowed, fallback)
    nucleus = torch.where(active[..., None], nucleus, fallback)
    return inputs, targets, remaining, active, allowed, nucleus


def score(model, inputs, remaining, memory, mask, context, ctx_mask):
    """Teacher-force independent sequences while projecting each query's evidence once per layer."""
    positions = torch.arange(inputs.shape[-1], device=inputs.device)
    draws = inputs.shape[0] // memory.shape[0]
    x = model.token(inputs) + model.position(positions) + model.remaining(count_features(remaining))
    some = ctx_mask.any(-1)
    pad = (-ctx_mask.shape[-1]) % 8
    safe_mask = F.pad(ctx_mask | ~some[:, None], (0, pad))
    for i, block in enumerate(model.decoder):
        x = block(x, block.project_cached_memory(memory), mask, draws=draws)
        if i in model.ctx_layer_map:
            attn = model.ctx_attn[model.ctx_layer_map[i]]
            kv = tuple(F.pad(value, (0, 0, 0, pad)) for value in attn.project_context(context))
            x = x + attn.step(x, kv, safe_mask, some, draws=draws, grouped=True).to(x.dtype)
    return model.output(model.decoder_norm(x))
