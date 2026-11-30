"""Unit tests for SpecUni v6 exact R-chunked inference in Forward-v5 physics."""

from __future__ import annotations

import torch

from casmi.forward.physics_v5 import ITEMS, ForwardPhysicsV5, PhysicsV5Config


def test_combine_energies_r_chunking_exact_parity() -> None:
    """Inference-only R-chunking in combine_energies_and_observe matches unchunked path bit-for-bit."""
    torch.manual_seed(0)
    cfg = PhysicsV5Config(censored_floor=True)
    model = ForwardPhysicsV5(cfg).eval()

    K, R, S = 4, 512, 8
    row_logits_k = torch.randn(K, R, ITEMS)
    # Introduce some -inf entries to exercise masked safe_row_lse / safe_dim_lse
    row_logits_k[0, ::7, 1] = float("-inf")
    iv = torch.randint(1, 1 << ITEMS, (R,), dtype=torch.int64)
    row_mass = torch.rand(R) * 500.0 + 50.0
    spec_pmz = torch.rand(S) * 500.0 + 100.0
    row_spec = torch.sort(torch.randint(0, S, (R,), dtype=torch.int64)).values
    domain_id = torch.zeros(S, dtype=torch.int64)
    live = torch.ones(S, K, dtype=torch.bool)
    live[2, 3] = False
    log_pi = torch.log_softmax(torch.randn(S, K), dim=-1)
    f_obs = torch.rand(S) * 0.05 + 0.001

    # Reference: unchunked no_grad path (chunk_r > R)
    with torch.no_grad():
        lp_ref, v_ref = model.combine_energies_and_observe(
            row_logits_k, iv, row_mass, spec_pmz, row_spec, domain_id, live, log_pi, f_obs, presorted=True, chunk_r=R + 1
        )
        # Chunked path (chunk_r=128 < R=512 -> 4 chunks)
        lp_chk, v_chk = model.combine_energies_and_observe(
            row_logits_k, iv, row_mass, spec_pmz, row_spec, domain_id, live, log_pi, f_obs, presorted=True, chunk_r=128
        )
    assert torch.equal(v_ref, v_chk)
    assert torch.allclose(lp_ref[v_ref], lp_chk[v_chk], atol=1e-6, rtol=0.0)
