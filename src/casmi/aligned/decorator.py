"""Graph-pointer `CoreDecorator` (`analog_v5_edit`, Ceiling Rewrite #1): warm-starts from `analog_v4_24k`'s lossless
rotary spectrum encoder + `context_v2` analog encoder + 8-layer decoder, adds a 3-layer graph-biased `CoreEncoder`
(`N_c <= 64` heavy atoms -> `192 + 64 = 256` memory tokens), and decodes monotonic atom-indexed edit programs
`<bos> <@a1> [bond1] <R1> <@a2> ... <eos>` via an equivariant atom-pointer output head (`q(h) . k(core_mem)`)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.aligned.core_edit import MAX_CORE_ATOMS, MAX_EDIT_LEN, DecVocab
from casmi.aligned.writer import N_ELEMENTS, Writer, WriterConfig, config_of, evidence_fields
from casmi.denovo.model import DecodeCache, count_features
from casmi.denovo.tokens import Vocab
from casmi.transformer import ReLU2


class CoreGraphBlock(nn.Module):
    """Bidirectional Transformer block over core atoms `(B, N_c, d)` with discrete 2D graph-distance attention bias."""

    def __init__(self, d: int, heads: int, ffn_mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.dropout = dropout
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.adj_bias = nn.Embedding(8, heads)  # 0=pad/far, 1=self, 2=single, 3=double, 4=triple, 5=arom, 6=2hop, 7=3hop
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, d * ffn_mult), ReLU2(), nn.Linear(d * ffn_mult, d))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        B, N, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q = F.rms_norm(q, (self.hd,))
        k = F.rms_norm(k, (self.hd,))
        bias = self.adj_bias(adj.long()).permute(0, 3, 1, 2).to(q.dtype)  # (B, H, N, N)
        safe_mask = mask | ~mask.any(1, keepdim=True)
        bias = bias.masked_fill(~safe_mask[:, None, None, :], -1e4)
        p = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=p)
        x = x + self.out(a.transpose(1, 2).reshape(B, N, d))
        x = x + self.ffn(self.ln2(x))
        return x * mask[..., None].to(x.dtype)


@dataclass
class DecoratorConfig:
    core_layers: int = 3
    max_core: int = MAX_CORE_ATOMS
    max_edit_len: int = MAX_EDIT_LEN
    dropout: float = 0.0


class CoreDecorator(nn.Module):
    """Wraps a `Writer` (`analog_v4_24k`) with a 2D graph `CoreEncoder` and equivariant atom-pointer edit head."""

    def __init__(self, writer: Writer, base_vocab: Vocab, dec_cfg: DecoratorConfig | None = None):
        super().__init__()
        self.writer = writer
        self.dec_cfg = dec_cfg or DecoratorConfig()
        self.dvoc = DecVocab(base_vocab, self.dec_cfg.max_core)
        c = self.writer.config
        d = c.d
        self.base_vocab_size = self.dvoc.base_size
        self.max_core = self.dec_cfg.max_core
        self.total_vocab = len(self.dvoc.tokens)

        self.register_buffer("dec_token_atoms", torch.as_tensor(self.dvoc.atoms(), dtype=torch.float32), persistent=False)
        self.register_buffer("_feat_scale", torch.tensor([1.0, 1.0, 1.0 / 6.0, 1.0 / 4.0, 1.0 / 4.0], dtype=torch.float32), persistent=False)

        # Graph-aware CoreEncoder (outputs 64 atom tokens aligned 1-to-1 with `<@0>..<@63>`)
        self.core_z = nn.Embedding(128, d, padding_idx=0)
        self.core_feat = nn.Linear(5, d)
        self.core_delta = nn.Linear(2 * N_ELEMENTS + 2 * c.mass_bands, d)
        self.core_blocks = nn.ModuleList(
            CoreGraphBlock(d, c.heads, ffn_mult=2, dropout=self.dec_cfg.dropout)
            for _ in range(self.dec_cfg.core_layers)
        )
        self.core_norm = nn.LayerNorm(d)

        # Equivariant atom-pointer input/output bridge for `<@0>..<@63>`
        self.anchor_in = nn.Linear(d, d)
        self.anchor_type = nn.Parameter(torch.randn(d) * (d ** -0.5))
        self.ptr_q = nn.Linear(d, d, bias=False)
        self.ptr_k = nn.Linear(d, d, bias=False)
        self.edit_pos = nn.Embedding(self.dec_cfg.max_edit_len, d)
        with torch.no_grad():
            nn.init.normal_(self.core_z.weight, std=d ** -0.5)
            self.core_z.weight[0].zero_()
            n_copy = min(self.dec_cfg.max_edit_len, c.max_len)
            self.edit_pos.weight[:n_copy].copy_(self.writer.position.weight[:n_copy])

    def encode_core(
        self,
        formula_q: torch.Tensor,
        core_formula: torch.Tensor,
        atom_z: torch.Tensor,
        atom_feat: torch.Tensor,
        adj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode locked core `(B, N_c)` -> `(core_mem (B, N_c, d), core_mask (B, N_c))`."""
        mask = atom_z > 0
        f_scale = atom_feat.float() * self._feat_scale
        delta_f = (formula_q - core_formula).float()
        with torch.autocast(formula_q.device.type, enabled=False):
            delta_m = (delta_f.double() * self.writer.element_mass).sum(-1).clamp(min=0.0)
        delta_tok = self.core_delta(torch.cat([count_features(delta_f), self.writer.mass(delta_m)], -1))
        x = self.core_z(atom_z.long().clamp(0, 127)) + self.core_feat(f_scale) + delta_tok[:, None, :]
        x = x * mask[..., None].to(x.dtype)
        for blk in self.core_blocks:
            x = blk(x, mask, adj)
        return self.core_norm(x) * mask[..., None].to(x.dtype), mask

    def encode_all(
        self,
        formula_q: torch.Tensor,
        evidence: dict[str, torch.Tensor],
        core_formula: torch.Tensor,
        atom_z: torch.Tensor,
        atom_feat: torch.Tensor,
        adj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Encode spectrum (192) + core graph (64) -> combined `memory` (256), `mask` (256), `core_mem` (64),
        `core_mask` (64), and optional `ctx_mem`/`ctx_mask`."""
        w = self.writer
        c = w.config
        ev = {k: evidence[k] for k in evidence_fields(c)}
        ctx_mem = ctx_mask = None
        if c.context > 0 and "c_tok" in evidence:
            c_tok = evidence["c_tok"]
            p_analog = evidence["p_analog"]
            c_present = (c_tok != c.pad).any(-1)
            spec_mem, spec_mask = w.encode(formula_q, **ev, p_analog=p_analog, c_present=c_present)
            peaks_start = 1 + c.spectra
            ctx_mem, ctx_mask = w.encode_context(
                formula_q, spec_mem[:, peaks_start:], c_tok,
                evidence["c_formula"], evidence["c_feat"], p_analog, p_w=evidence["p_w"],
            )
        else:
            spec_mem, spec_mask = w.encode(formula_q, **ev)
        core_mem, core_mask = self.encode_core(formula_q, core_formula, atom_z, atom_feat, adj)
        memory = torch.cat([spec_mem, core_mem], dim=1)
        mask = torch.cat([spec_mask, core_mask], dim=1)
        return memory, mask, core_mem, core_mask, ctx_mem, ctx_mask

    def embed_edit_tokens(self, tokens: torch.Tensor, core_mem: torch.Tensor) -> torch.Tensor:
        """Embed `(B, L)` edit-program tokens: base SMILES via `writer.token`, anchors `<@a>` via `anchor_in(core_mem[a])`."""
        is_anc = tokens >= self.base_vocab_size
        base_ids = torch.where(is_anc, 0, tokens).clamp(0, self.base_vocab_size - 1)
        base_e = self.writer.token(base_ids)
        anc_idx = torch.where(is_anc, tokens - self.base_vocab_size, 0).clamp(0, self.max_core - 1)
        B, L = tokens.shape
        gathered = core_mem.gather(1, anc_idx[..., None].expand(B, L, core_mem.shape[-1]))
        anc_e = self.anchor_in(gathered) + self.anchor_type.to(gathered.dtype)
        return torch.where(is_anc[..., None], anc_e.to(base_e.dtype), base_e)

    def project_logits(self, h: torch.Tensor, core_mem: torch.Tensor, core_mask: torch.Tensor) -> torch.Tensor:
        """`(B, L, d)` decoder states -> `(B, L, base_vocab + max_core)` logits (base SMILES + equivariant atom pointer)."""
        base_logits = self.writer.output(h)  # (B, L, 52)
        q = self.ptr_q(h).float()
        k = self.ptr_k(core_mem).float()
        ptr_logits = torch.einsum("bld,bkd->blk", q, k) * (h.shape[-1] ** -0.5)
        ptr_logits = ptr_logits.masked_fill(~core_mask[:, None, :], -1e4).to(base_logits.dtype)
        return torch.cat([base_logits, ptr_logits], dim=-1)

    def decode_edit(
        self,
        tokens: torch.Tensor,
        remaining: torch.Tensor,
        memory: torch.Tensor,
        mask: torch.Tensor,
        core_mem: torch.Tensor,
        core_mask: torch.Tensor,
        ctx_mem: torch.Tensor | None = None,
        ctx_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = self.writer
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.embed_edit_tokens(tokens, core_mem) + self.edit_pos(positions) + w.remaining(count_features(remaining))
        for i, block in enumerate(w.decoder):
            x = block(x, block.project_memory(memory), mask)
            if ctx_mem is not None and i in w.ctx_layer_map:
                attn = w.ctx_attn[w.ctx_layer_map[i]]
                x = x + attn(x, ctx_mem, ctx_mask, None).to(x.dtype)
        return self.project_logits(w.decoder_norm(x), core_mem, core_mask)

    def forward(
        self,
        edit_tokens: torch.Tensor,
        formula_q: torch.Tensor,
        evidence: dict[str, torch.Tensor],
        core_formula: torch.Tensor,
        atom_z: torch.Tensor,
        atom_feat: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forced logits `(B, L-1, V_total)` for edit program `edit_tokens[:, :-1]`."""
        tokens = edit_tokens.long()
        memory, mask, core_mem, core_mask, ctx_mem, ctx_mask = self.encode_all(
            formula_q, evidence, core_formula, atom_z, atom_feat, adj,
        )
        rem_start = self.writer.heavy(formula_q - core_formula)
        remaining = rem_start[:, None, :] - self.dec_token_atoms[tokens].cumsum(1)
        return self.decode_edit(tokens, remaining, memory, mask, core_mem, core_mask, ctx_mem, ctx_mask)

    @torch.inference_mode()
    def sample_batch(
        self,
        formula_q: torch.Tensor,
        evidence: dict[str, torch.Tensor],
        core_formula: torch.Tensor,
        atom_z: torch.Tensor,
        atom_feat: torch.Tensor,
        adj: torch.Tensor,
        *,
        draws: int = 64,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact formula + monotonic-anchor + `free_valence` + paren & ring-balanced sampling for `(B,)` query-core
        pairs, returning `(ids (B, draws, L), logp (B, draws), done (B, draws))`."""
        device = formula_q.device
        B = formula_q.shape[0]
        N = B * draws
        L = self.dec_cfg.max_edit_len
        w = self.writer
        dvoc = self.dvoc

        memory, mask, core_mem, core_mask, ctx_mem, ctx_mask = self.encode_all(
            formula_q, evidence, core_formula, atom_z, atom_feat, adj,
        )
        mem_kv = [blk.project_cached_memory(memory) for blk in w.decoder]
        ctx_kv = [attn.project_context(ctx_mem) for attn in w.ctx_attn] if ctx_mem is not None else None
        ctx_some = ctx_mask.any(1) if ctx_mask is not None else None
        ctx_safe = (ctx_mask | ~ctx_some[:, None]) if ctx_mask is not None else None
        core_k = self.ptr_k(core_mem).float()  # (B, 64, d)

        n_layers = len(w.decoder)
        heads = w.config.heads
        hd = w.config.d // heads
        kv_dtype = mem_kv[0][1].dtype
        pos_steps = torch.arange(L, device=device)
        cache = DecodeCache(
            keys=[torch.zeros(N, heads, L, hd, device=device, dtype=kv_dtype) for _ in range(n_layers)],
            values=[torch.zeros(N, heads, L, hd, device=device, dtype=kv_dtype) for _ in range(n_layers)],
            cross=mem_kv,
            mask=mask,
            position=pos_steps[0],
            ctx=ctx_kv,
            ctx_mask=ctx_safe,
            ctx_some=ctx_some,
            cross_draws=draws,
            grouped_cross=True,
        )

        # Expand lightweight automaton state over `draws` per query-core pair
        owner = torch.arange(B, device=device).repeat_interleave(draws)
        rem = w.heavy(formula_q - core_formula).long()[owner].clone()  # (N, H)
        free_val = atom_feat[:, :, 3].long()[owner].clone()  # (N, 64)
        c_mask_n = core_mask[owner]  # (N, 64)
        last_anc = torch.full((N,), -1, dtype=torch.long, device=device)
        cur_anc = torch.full((N,), -1, dtype=torch.long, device=device)
        # state: 0=EXPECT_ANCHOR_OR_EOS, 1=EXPECT_FIRST_R_OR_BOND, 2=INSIDE_R
        state = torch.zeros(N, dtype=torch.int8, device=device)
        paren = torch.zeros(N, dtype=torch.int16, device=device)
        ring_open = torch.zeros(N, dtype=torch.int64, device=device)
        done = torch.zeros(N, dtype=torch.bool, device=device)

        # Precompute token class masks on device
        heavy_atoms = self.dec_token_atoms.long()  # (V, H)
        is_heavy = heavy_atoms.sum(-1) > 0
        lparen_id = dvoc.index["("]
        rparen_id = dvoc.index[")"]
        eq_id, hash_id = dvoc.eq_id, dvoc.hash_id
        bond_ids = [dvoc.index[b] for b in ("=", "#", "-", "/", "\\") if b in dvoc.index]
        is_bond_tok = torch.zeros(self.total_vocab, dtype=torch.bool, device=device)
        for bi in bond_ids:
            is_bond_tok[bi] = True

        # Ring-closure token bit table (supports `1..9` and `%10..%59` in base vocab)
        ring_tok_ids: list[int] = []
        ring_tok_bits: list[int] = []
        tok_ring_bit = torch.zeros(self.total_vocab, dtype=torch.int64, device=device)
        bit_idx = 0
        for tid, tok in enumerate(dvoc.base.tokens):
            if (len(tok) == 1 and tok.isdigit()) or (tok.startswith("%") and tok[1:].isdigit()):
                if bit_idx < 62:
                    bit = 1 << bit_idx
                    ring_tok_ids.append(tid)
                    ring_tok_bits.append(bit)
                    tok_ring_bit[tid] = bit
                    bit_idx += 1
        ring_ids_t = torch.tensor(ring_tok_ids, dtype=torch.long, device=device)
        ring_bits_t = torch.tensor(ring_tok_bits, dtype=torch.int64, device=device)

        first_r_allowed = is_heavy.clone()
        anc_arange = torch.arange(self.max_core, device=device)[None, :]  # (1, 64)
        row_idx = torch.arange(N, device=device)

        ids = torch.full((N, L), dvoc.pad, dtype=torch.uint8, device=device)
        ids[:, 0] = dvoc.bos
        logp = torch.zeros(N, dtype=torch.float32, device=device)
        gen = torch.Generator(device=device).manual_seed(seed)

        cur_tok = torch.full((N,), dvoc.bos, dtype=torch.long, device=device)
        core_mem_n = core_mem[owner]

        for t in range(L - 1):
            cache.position = pos_steps[t]
            is_anc_t = cur_tok >= self.base_vocab_size
            b_ids = torch.where(is_anc_t, 0, cur_tok).clamp(0, self.base_vocab_size - 1)
            b_e = w.token(b_ids)
            a_idx = torch.where(is_anc_t, cur_tok - self.base_vocab_size, 0).clamp(0, self.max_core - 1)
            g_e = core_mem_n[row_idx, a_idx]
            a_e = self.anchor_in(g_e) + self.anchor_type.to(g_e.dtype)
            tok_e = torch.where(is_anc_t[:, None], a_e.to(b_e.dtype), b_e)
            x = (tok_e + self.edit_pos.weight[t] + w.remaining(count_features(rem.float())))[:, None, :]

            for i, blk in enumerate(w.decoder):
                x = blk(x, cache.cross[i], cache.mask, cache, i)
                if cache.ctx is not None and i in w.ctx_layer_map:
                    j = w.ctx_layer_map[i]
                    attn = w.ctx_attn[j]
                    x = x + attn.step(
                        x, cache.ctx[j], cache.ctx_mask, cache.ctx_some, draws=draws, grouped=True,
                    ).to(x.dtype)

            h = w.decoder_norm(x)[:, 0]  # (N, d)
            b_logits = w.output(h).float()
            qh = self.ptr_q(h).float().view(B, draws, w.config.d)
            p_logits = torch.einsum("bwd,bkd->bwk", qh, core_k).reshape(N, self.max_core) * (w.config.d ** -0.5)
            logits = torch.cat([b_logits, p_logits], dim=-1)

            # Build exact chemical + monotonic + formula + syntax validity mask `(N, V)`
            rem_ok = (heavy_atoms[None] <= rem[:, None]).all(-1)  # (N, V)
            rem_zero = (rem == 0).all(-1)  # (N,)
            anc_ok = c_mask_n & (anc_arange >= last_anc[:, None]) & (free_val >= 1) & (~rem_zero[:, None])
            balanced = (paren == 0) & (ring_open == 0) & (~is_bond_tok[cur_tok])

            allowed = torch.zeros((N, self.total_vocab), dtype=torch.bool, device=device)
            s0 = state == 0
            s1 = state == 1
            s2 = state == 2

            # State 0: expect <@a> (if rem > 0) or <eos> (if rem == 0)
            allowed[:, self.base_vocab_size :] |= s0[:, None] & anc_ok
            allowed[:, dvoc.eos] |= s0 & rem_zero

            # State 1: right after `<@a>` (free_val was ALREADY decremented by 1 on `<@a>`!):
            # allow heavy atom fitting rem, or `=` (needs >=1 MORE free_val), or `#` (needs >=2 MORE free_val)
            cur_fv = free_val[row_idx, cur_anc.clamp(min=0)]
            s1_base = s1[:, None] & first_r_allowed[None, : self.base_vocab_size] & rem_ok[:, : self.base_vocab_size]
            allowed[:, : self.base_vocab_size] |= s1_base
            just_anc = s1 & is_anc_t
            allowed[:, eq_id] |= just_anc & (cur_fv >= 1)
            allowed[:, hash_id] |= just_anc & (cur_fv >= 2)

            # State 2: inside R_j
            s2_base = s2[:, None] & rem_ok[:, : self.base_vocab_size]
            s2_base[:, dvoc.pad] = False
            s2_base[:, dvoc.bos] = False
            s2_base[:, dvoc.eos] = False
            s2_base[:, lparen_id] &= (~rem_zero) & (~is_bond_tok[cur_tok])
            s2_base[:, rparen_id] &= (paren > 0) & (cur_tok != lparen_id) & (~is_bond_tok[cur_tok])
            # Forbid consecutive bonds; allow `(=O)` / `(#N)` after `(`; forbid starting a bond when rem_zero & no open ring
            for bi in bond_ids:
                s2_base[:, bi] &= (~is_bond_tok[cur_tok]) & ((~rem_zero) | (ring_open != 0))
            # When rem_zero, only allow closing an ALREADY-OPEN ring digit (never open a new ring with 0 atoms left)
            if ring_ids_t.numel() > 0:
                bit_is_open = (ring_open[:, None] & ring_bits_t[None, :]) != 0  # (N, n_ring)
                s2_base[:, ring_ids_t] &= (~rem_zero[:, None]) | bit_is_open
            allowed[:, : self.base_vocab_size] |= s2_base
            allowed[:, self.base_vocab_size :] |= (s2 & balanced)[:, None] & anc_ok
            allowed[:, dvoc.eos] |= s2 & balanced & rem_zero

            # Fallback for dead-ends or already-done sequences -> force EOS
            dead = (~allowed.any(-1)) | done
            logits = logits.masked_fill(~allowed | dead[:, None], -torch.inf)
            logits[:, dvoc.eos] = torch.where(dead, 0.0, logits[:, dvoc.eos])

            probs = F.softmax(logits / temperature, dim=-1) if temperature != 1.0 else F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=gen)[:, 0]
            step_lp = F.log_softmax(logits, dim=-1).gather(1, nxt[:, None])[:, 0]
            logp = logp + torch.where(done, 0.0, step_lp)
            ids[:, t + 1] = torch.where(done, dvoc.pad, nxt.to(torch.uint8))

            # Branchless automaton update (zero GPU->CPU syncs per step!)
            active = ~done
            hit_eos = active & (nxt == dvoc.eos)
            hit_anc = active & (nxt >= self.base_vocab_size)
            hit_eq = active & s1 & (nxt == eq_id)
            hit_hash = active & s1 & (nxt == hash_id)
            hit_first_atom = active & s1 & (nxt < self.base_vocab_size) & (nxt != eq_id) & (nxt != hash_id)

            ai = (nxt - self.base_vocab_size).clamp(0, self.max_core - 1)
            cur_a_safe = cur_anc.clamp(min=0)
            # Decrement free_val via scatter_add (no .any() host sync!)
            dec_anc = torch.where(hit_anc, -1, 0)
            free_val.scatter_add_(1, ai[:, None], dec_anc[:, None])
            dec_bo = torch.where(hit_eq, -1, 0) + torch.where(hit_hash, -2, 0)
            free_val.scatter_add_(1, cur_a_safe[:, None], dec_bo[:, None])
            free_val.clamp_(min=0)

            last_anc = torch.where(hit_anc, ai, last_anc)
            cur_anc = torch.where(hit_anc, ai, cur_anc)
            state = torch.where(hit_anc, torch.ones_like(state), state)
            state = torch.where(hit_first_atom, torch.full_like(state, 2), state)

            rem = (rem - torch.where(active[:, None], heavy_atoms[nxt], 0)).clamp(min=0)
            paren = paren + torch.where(active & (nxt == lparen_id), 1, 0) - torch.where(active & (nxt == rparen_id), 1, 0)
            ring_open = ring_open ^ torch.where(active, tok_ring_bit[nxt], 0)
            done = done | hit_eos
            cur_tok = torch.where(done, dvoc.eos, nxt)
            if (t & 7) == 7 and done.all():
                break

        return (
            ids.view(B, draws, L).cpu().numpy(),
            logp.view(B, draws).cpu().numpy(),
            done.view(B, draws).cpu().numpy(),
        )
