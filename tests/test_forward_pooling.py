"""CUDA correctness contracts for fragment-conditioned pooling (run through mlq)."""

import json
from dataclasses import replace

import pytest
import torch
from test_forward import _collate, setup  # noqa: F401 -- shared molecule/collator fixture

from casmi.forward.model import INDEX_FIELDS, ForwardConfig, ForwardModel
from casmi.forward.pooling import fragment_attention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="pooling requires CUDA")


def _reference(q, k, v, base, member):
    scores = torch.einsum("cfpk,clpk->cfpl", q, k) / q.shape[-1] ** 0.5 + base.permute(0, 2, 1)[:, None]
    mask = member[:, :, None]
    scores = scores.masked_fill(~mask, -torch.inf)
    weights = torch.softmax(torch.where(mask.any(-1, keepdim=True), scores, 0), -1) * mask
    return torch.einsum("cfpl,clpv->cfpv", weights, v).flatten(-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_pool_matches_reference_and_gradients(dtype):
    device = "cuda"
    q = torch.randn(2, 9, 4, 32, device=device, dtype=dtype) * 0.3
    k = torch.randn(2, 16, 4, 32, device=device, dtype=dtype) * 0.3
    v = torch.randn(2, 16, 4, 64, device=device, dtype=dtype)
    base = torch.randn(2, 16, 4, device=device, dtype=dtype)
    member = torch.rand(2, 9, 16, device=device) > 0.5
    member[:, -1] = False
    inputs = [x.detach().requires_grad_() for x in (q, k, v, base)]
    fn = torch.compile(fragment_attention, fullgraph=True)
    result = fn(*inputs, member)
    cotangent = torch.randn_like(result)
    grads = torch.autograd.grad(result, inputs, cotangent)
    refs = [x.detach().clone().float().requires_grad_() for x in inputs]
    ref = _reference(*refs, member)
    ref_grads = torch.autograd.grad(ref, refs, cotangent.float())
    tolerance = 0.02 if dtype == torch.bfloat16 else 2e-5
    torch.testing.assert_close(result.float(), ref, atol=tolerance, rtol=tolerance)
    assert torch.count_nonzero(result[:, -1]) == 0
    for actual, expected in zip(grads, ref_grads, strict=True):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.float(), expected, atol=tolerance, rtol=tolerance)


def test_adaptive_pool_mask_and_atom_permutation():
    q = torch.zeros(1, 3, 4, 32, device="cuda")
    q[:, 0, :, 0], q[:, 1, :, 0] = 4, -4
    k = torch.zeros(1, 8, 4, 32, device="cuda")
    k[:, 0, :, 0], k[:, 1, :, 0] = 4, -4
    v = torch.zeros(1, 8, 4, 64, device="cuda")
    v[:, 0] = 1
    base = torch.zeros(1, 8, 4, device="cuda")
    mask = torch.zeros(1, 3, 8, device="cuda", dtype=torch.bool)
    mask[:, :2, :2] = True
    fn = torch.compile(fragment_attention, fullgraph=True)
    out = fn(q, k, v, base, mask)
    torch.testing.assert_close(out, _reference(q, k, v, base, mask))
    assert (out[:, 0] > 0.99).all() and (out[:, 1] < 0.01).all()
    permutation = torch.randperm(8, device="cuda")
    torch.testing.assert_close(out, fn(q, k[:, permutation], v[:, permutation], base[:, permutation], mask[:, :, permutation]))
    v[:, 2:] = 1000
    k[:, 2:] = -1000
    torch.testing.assert_close(out, fn(q, k, v, base, mask))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("global_nonzero", [False, True])
def test_zero_query_matches_baseline_shared_initialization_and_gradients(setup, dtype, global_nonzero):  # noqa: F811 -- pytest fixture injection
    store, spectra = setup
    cfg = ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32, n_adducts=len(spectra.adducts))
    torch.manual_seed(19)
    control = ForwardModel(cfg).cuda()
    control_rng = torch.get_rng_state()
    torch.manual_seed(19)
    treatment = ForwardModel(replace(cfg, fragment_query_pooling=True)).cuda()
    assert torch.equal(control_rng, torch.get_rng_state())
    for name, tensor in control.state_dict().items():
        assert torch.equal(tensor, treatment.state_dict()[name]), name
    if global_nonzero:
        with torch.no_grad():
            control.mol.global_tok.normal_(std=0.2)
            treatment.mol.global_tok.copy_(control.mol.global_tok)
    _, _, batch = _collate(store, spectra, [(0, [0, 1]), (1, [3]), (2, [6])])
    batch = {k: v.to("cuda").long() if k in INDEX_FIELDS else v.to("cuda") for k, v in batch.items()}
    # Whole fragment path tests the query construction and chunk packing as well
    # as the kernel; no spectra/likelihood needed for this invariant.
    outputs = []
    gradient_weight = None
    for model in (control, treatment):
        forward = torch.compile(model.fragment_states, fullgraph=True)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype == torch.bfloat16):
            output, _ = forward(batch)
        if gradient_weight is None:
            gradient_weight = torch.randn_like(output)
        (output * gradient_weight).sum().backward()
        outputs.append(output)
    tolerance = 0.03 if dtype == torch.bfloat16 else 2e-4
    torch.testing.assert_close(outputs[0], outputs[1], atol=tolerance, rtol=tolerance)
    other = dict(treatment.named_parameters())
    gradient_metrics = []
    for name, parameter in control.named_parameters():
        if parameter.grad is not None:
            difference = parameter.grad - other[name].grad
            gradient_metrics.append({"name": name, "norm": parameter.grad.norm().item(),
                                     "difference_norm": difference.norm().item(),
                                     "max_absolute": parameter.grad.abs().max().item(),
                                     "max_absolute_error": difference.abs().max().item()})
            assert torch.isfinite(other[name].grad).all(), name
            if dtype == torch.float32:
                torch.testing.assert_close(parameter.grad, other[name].grad, atol=0.003, rtol=0.003, msg=name)
                # Near-cancelled pool_q.bias has a ~0.05 gradient norm; measured
                # FP32 rearrangement error is 2.94e-5, below this absolute floor.
                assert difference.norm() <= 3e-4 * parameter.grad.norm() + 1e-4, name
    norm = sum(m["norm"] ** 2 for m in gradient_metrics) ** 0.5
    error = sum(m["difference_norm"] ** 2 for m in gradient_metrics) ** 0.5
    maximum = max(m["max_absolute"] for m in gradient_metrics)
    max_error = max(m["max_absolute_error"] for m in gradient_metrics)
    print(json.dumps({"dtype": str(dtype), "global_nonzero": global_nonzero,
                      "global_gradient_norm": norm, "global_error_norm": error,
                      "global_max_absolute": maximum, "global_max_absolute_error": max_error,
                      "per_parameter": gradient_metrics}))
    # BF16 changes the pooling arithmetic; judge the complete gradient vector,
    # rather than imposing a relative constraint on near-cancelled coordinates.
    # Freeze both limits before rerunning the precision diagnostic.
    if dtype == torch.bfloat16:
        assert error <= 0.03 * norm
        assert max_error <= 0.03 * maximum
    assert treatment.fragment_query[-1].weight.grad.norm() > 0
    assert torch.count_nonzero(treatment.fragment_key.weight.grad) == 0


def test_bf16_compiled_pool_cuda_graph():
    inputs = [torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True) for shape in
              ((2, 32, 4, 32), (2, 64, 4, 32), (2, 64, 4, 64), (2, 64, 4))]
    member = torch.rand(2, 32, 64, device="cuda") > 0.5
    member[:, -1] = False
    fn = torch.compile(fragment_attention, fullgraph=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            out = fn(*inputs, member)
            out.square().mean().backward()
            for x in inputs:
                x.grad = None
        del out  # do not retain a side-stream autograd graph across capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    counter = torch.zeros((), device="cuda")
    with torch.cuda.graph(graph):
        counter.add_(1)
        captured = fn(*inputs, member)
        captured.square().mean().backward()
    assert counter.item() == 0  # capture records operations; it does not execute a step
    graph.replay()
    assert counter.item() == 1
    expected = captured.clone()
    graph.replay()
    assert counter.item() == 2
    torch.testing.assert_close(captured, expected)
    assert all(torch.isfinite(x.grad).all() for x in inputs)


def test_full_model_bf16_compiled_capture(setup):  # noqa: F811 -- pytest fixture injection
    store, spectra = setup
    _, _, batch = _collate(store, spectra, [(0, [0, 1]), (1, [3]), (2, [6])])
    batch = {k: v.cuda() for k, v in batch.items()}
    model = ForwardModel(ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32,
                                      n_adducts=len(spectra.adducts), fragment_query_pooling=True)).cuda()
    compiled = torch.compile(model, fullgraph=True)
    control = ForwardModel(replace(model.cfg, fragment_query_pooling=False)).cuda()
    control.load_state_dict({k: v for k, v in model.state_dict().items() if k in control.state_dict()})
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        reference_ll = torch.compile(control, fullgraph=True)(batch)["spec_ll"].clone()

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = compiled(batch)
            loss = -result["spec_ll"].sum()
        loss.backward()
        return result["spec_ll"]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            expected = step().detach().clone()
            model.zero_grad(set_to_none=True)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = step()
    graph.replay()
    torch.testing.assert_close(output, expected, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(output, reference_ll, atol=0.01, rtol=0)
    assert torch.isfinite(output).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
