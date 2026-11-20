"""Measure the two continuation gradient terms on intact fit minibatches, on CPU."""

import json

import numpy as np
import torch

from casmi import usage
from casmi.aligned.pack import WriterPack
from casmi.receipt import file_digest

from scripts.c2rank.discriminative import LISTS, ORIGIN, PACK, ROOT, Cohort, load, read

BATCHES = (0, 31)
CHUNK = 4
OUT = ROOT / "result/loss_gradient_probe.json"


def read_cpu(model, cohort, ids, rivals):
    formula, evidence = cohort.batch(ids, model, "cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        memory, mask = model.encode(formula, **evidence)
    groups, owner, candidate, width, _ = cohort.paths(ids, model, "cpu", rivals)
    sums = read(model, groups, formula, memory, mask)
    return sums.unbind(1)[0], owner, candidate, width


def inspect_batch(model, cohort, ids):
    positive_rows = cohort.edges[ids]
    count = int(cohort.sizes[positive_rows].sum() - len(ids))
    parameters = tuple(model.parameters())
    accum = [[torch.zeros_like(p) for p in parameters] for _ in range(2)]
    losses = np.zeros(2)
    nontrivial = 0
    max_miss = 0.0
    for start in range(0, len(ids), CHUNK):
        selected = ids[start:start + CHUNK]
        positive, _, _, _ = read_cpu(model, cohort, selected, False)
        raw = positive.sum() / count
        losses[0] += raw.item()
        for g, buffer in zip(torch.autograd.grad(raw, parameters, allow_unused=True), accum[0], strict=True):
            if g is not None:
                buffer.add_(g)
        nll, owner, candidate, width = read_cpu(model, cohort, selected, True)
        logits = nll.new_full((len(selected), width), -torch.inf).index_put((owner, candidate), -nll)
        with torch.no_grad():
            truth_miss = 1 - (logits[:, 0] - logits.logsumexp(1)).exp()
            nontrivial += int((truth_miss > .01).sum())
            max_miss = max(max_miss, truth_miss.max().item())
        # Match the trained expression and denominator exactly.
        loss = (logits.logsumexp(1) - logits[:, 0]).sum() / count
        losses[1] += loss.item()
        for g, buffer in zip(torch.autograd.grad(loss, parameters, allow_unused=True), accum[1], strict=True):
            if g is not None:
                buffer.add_(g)
    norm = [float(torch.linalg.vector_norm(torch.stack([g.norm() for g in term]))) for term in accum]
    dot = sum(float(torch.dot(a.flatten(), b.flatten())) for a, b in zip(*accum, strict=True))
    return {"mle_loss": losses[0], "ce_loss": losses[1], "ce_loss_share": losses[1] / losses.sum(),
            "mle_grad_l2": norm[0], "ce_grad_l2": norm[1], "ce_to_mle_grad": norm[1] / norm[0],
            "grad_cosine": dot / (norm[0] * norm[1]) if norm[1] else None,
            "truth_softmax_below_99pct": nontrivial, "max_truth_probability_shortfall": max_miss,
            "truth_targets": count, "lists": len(ids)}


def run():
    audit = json.loads((ROOT / "embargo_audit.json").read_text())
    binding = ROOT / "fit_v1/binding.json"
    if file_digest(binding)["sha256"] != audit["fit_sha256"]:
        raise ValueError("Fit roster changed from the embargo audit")
    for name, expected in json.loads(binding.read_text())["files"].items():
        if file_digest(binding.with_name(name)) != expected:
            raise ValueError(f"Fit file changed: {name}")
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    pack = WriterPack(PACK)
    cohort = Cohort(binding.parent, pack)
    order = np.random.default_rng(0).permutation(len(cohort.bags)).reshape(-1, LISTS)
    rows, sources = [], {}
    for arm, checkpoint in (("origin", ORIGIN), ("listwise_final", ROOT / "listwise.pt")):
        digest = file_digest(checkpoint)
        expected = (audit["checkpoint_sha256"] if arm == "origin"
                    else json.loads((ROOT / "listwise.json").read_text())["checkpoint"]["sha256"])
        if digest["sha256"] != expected:
            raise ValueError(f"Checkpoint changed: {checkpoint}")
        sources[str(checkpoint)] = digest
        model, vocab = load("cpu", checkpoint)
        if model.config.dropout:
            raise ValueError("Exact chunk accumulation requires the zero-dropout checkpoint")
        if vocab != pack.vocab.tokens:
            raise ValueError("Vocab mismatch")
        model.train()
        for b in BATCHES:
            result = {"checkpoint": arm, "batch": b} | inspect_batch(model, cohort, order[b])
            rows.append(result)
            print(json.dumps(result), flush=True)
        del model
    return {"protocol": "Full parameter gradients on two intact 16-list batches at each saved checkpoint",
            "numeric_path": "CPU BF16 encoder and CPU FP32 decoder. Standalone backward, no optimizer.",
            "checkpoint_digests": sources, "fit_binding": audit["fit_sha256"], "batches": rows}


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result["usage"] = scope.report()
    with OUT.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
