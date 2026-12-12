"""Issue candidate-conditioned V5 spelling log probabilities on the frozen development roster.

This producer has no grade path. Run prepare on CPU. Issue on GPU with the
resulting preparation digest, then hand the independent grader the issue digest.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import _moved, usage
from casmi.eval.replay import require
from casmi.receipt import file_digest
from casmi.v34.receipt import authenticated
from scripts.discovery import sibling

ROOT = Path("data/tmp/discovery_density_20261211")
PREP = ROOT.with_name("discovery_density_inputs_20261211")
MANIFEST = "54727b31aa5a339bc1a372526a6482d998121e543257db9f3ddee8568bfeb51f"
FIT = "8bed6d3381a0c9372ab2792330ca34e14d4ce29db7ae7096719aef08c4cf108b"
SLOTS = "1cf1dad892570a00198bd3e2438dae51bab089320c4846d6294d7433569f224c"
ROSTER = "a3e26f59e7a3cf978eaf7d5e9309be54b4f668dc3b240e8fa14d3f60a30af051"
PROJECTION = {
    "owner": "aaf333de8a7e468e9189a6551124a330510cdf846685f8d168da760385a34192",
    "tokens": "12602d6f1241203ea5f0e5c04ff5e6df6ca0ca7f31f2722492cd837be8f56d76",
    "formula": "8725e635aba2aea66d8c01a215a5d29beb16cce2b5d30268022e1e9d3d30b27b",
    "length": "301e7a5c5157b1760f2d65e9ea78e039ddbfa332cf4ff78aaff752e4943bbeea",
}
CONDITIONS = ("prior", "free", "native", "repaired")
CONTEXT = ("c_tok", "c_formula", "c_feat", "p_analog")


def _binding():
    here = Path(__file__).resolve()
    aligned = here.parents[3] / "src/casmi/models/aligned"
    source = (
        here,
        sibling("density_inputs.py"),
        sibling("density_evidence.py"),
        aligned / "writer.py",
        aligned / "writer_breakdown.py",
        aligned / "wdata.py",
        aligned / "annotate.py",
        aligned / "analog_retrieval.py",
        aligned.parent / "denovo/model.py",
        aligned.parent / "denovo/tokens.py",
        aligned.parents[1] / "nn/transformer.py",
    )
    # Keyed and digested as before the layout, so receipts issued then still bind (`casmi._moved.recorded`).
    hashes = dict(_moved.recorded(p, file_digest(p)["sha256"]) for p in source)
    require(
        hashes["scripts/discovery/density_inputs.py"]
        == "b74ed9a2e41893f9bfe5c572af08990375e28efed8f1b2a231166708792048f7"
        and hashes["scripts/discovery/density_evidence.py"]
        == "645ab038440d25657cd8a8653530602b63960fa264cc274a8204f0a06e581e94",
        "different V5 adapters",
    )
    return dict(
        code=hashes["scripts/discovery/density.py"],
        sources=hashes,
        raw_manifest=MANIFEST,
        checkpoint=FIT,
        slots=SLOTS,
        owner_order=ROSTER,
        projection=PROJECTION,
        allow_promotion=False,
    )


def _groups(data):
    """Gather once per distinct hypothesis. Invalid slots have no memory address."""
    active = data.length > 0
    pairs, group = np.unique(
        np.column_stack((data.owner[active], data.formula[active])), axis=0, return_inverse=True
    )
    index = np.full(len(active), -1, np.int64)
    index[active] = group.reshape(-1)
    require(len(pairs) and np.array_equal(pairs[index[active], 1:], data.formula[active]), "hypothesis index")
    return dict(
        index=index,
        tokens=data.tokens,
        length=data.length,
        slot_owner=data.owner,
        owner=pairs[:, 0].copy(),
        formula=pairs[:, 1:].astype(np.int16),
    )


def _response_change(before, after):
    require(
        before.dtype == after.dtype and before.shape == after.shape and before.ndim == 3, "response layout"
    )
    different = before != after
    require(
        np.isfinite(after).all()
        and (before >= 0).all()
        and (before[different] == 0).all()
        and (after[different] > 0).all(),
        "non-additive response",
    )
    return different.sum((1, 2))


def _annotate(evidence, inputs, dest):
    """Verify matched interventions while writing a single copy of the common fields."""
    from casmi.aligned.writer import evidence_fields

    expected = {*evidence_fields(evidence.model.config), *CONTEXT}
    out = {}
    owner, formula = inputs["owner"], inputs["formula"]
    changes = np.empty(len(owner), np.int64)
    for start in range(0, len(owner), 256):
        ids = slice(start, start + 256)
        a = evidence.rows(owner[ids], formula[ids], repaired=False)
        b = evidence.rows(owner[ids], formula[ids], repaired=True)
        require(a.keys() == b.keys() == expected, "unexpected evidence fields")
        for k in expected - {"p_sw"}:
            require(
                a[k].shape == b[k].shape
                and a[k].dtype == b[k].dtype
                and np.array_equal(a[k].view(np.uint8), b[k].view(np.uint8)),
                f"changed {k}",
            )
        changes[ids] = _response_change(a["p_sw"], b["p_sw"])
        for k, v in (a | {"p_sw_repaired": b["p_sw"]}).items():
            if k not in out:
                out[k] = np.lib.format.open_memmap(
                    dest / f"{k}.npy", "w+", dtype=v.dtype, shape=(len(owner), *v.shape[1:])
                )
            require(out[k][ids].shape == v.shape and out[k].dtype == v.dtype, "batch layout changed")
            out[k][ids] = v
    for table in out.values():
        table.flush()
    # The same response edit is repeated when a query has multiple hypothesized formulas.
    roster, first, inverse = np.unique(owner, return_index=True, return_inverse=True)
    edits = changes[first]
    require(
        np.array_equal(roster, np.arange(len(evidence.ids)))
        and np.array_equal(edits[inverse.reshape(-1)], changes),
        "missing or inconsistent owners",
    )
    live = inputs["index"] >= 0
    changed = changes[inputs["index"][live]] > 0
    return dict(
        groups=len(owner),
        changed_groups=int((changes > 0).sum()),
        changed_owners=int((edits > 0).sum()),
        added_responses=int(edits.sum()),
        represented=int(live.sum()),
        changed_slots=int(changed.sum()),
        targets=int((inputs["length"][live] - 1).sum()),
        changed_targets=int((inputs["length"][live][changed] - 1).sum()),
    )


def _publish(path, doc):
    raw = (json.dumps(doc, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def prepare():
    from . import density_evidence, density_inputs

    require(not PREP.exists() and not ROOT.exists(), "density already prepared or published")
    started, binding = perf_counter(), _binding()
    with TemporaryDirectory(dir=PREP.parent, prefix=".density-inputs-") as tmp:
        path = Path(tmp)
        with usage.Scope() as scope, closing(density_evidence.load()) as evidence:
            data = density_inputs.inputs(evidence.vocab, evidence.model.config.max_len)
            roster = hashlib.sha256("\n".join(evidence.ids).encode()).hexdigest()
            require(data.slot_sha == SLOTS and data.uid_hash == roster == ROSTER, "owner alignment")
            for name, pin in PROJECTION.items():
                require(hashlib.sha256(getattr(data, name)).hexdigest() == pin, f"projection drift in {name}")
            inputs = _groups(data)
            stats = _annotate(evidence, inputs, path)
            require(stats["added_responses"] == 11217 and stats["changed_owners"] == 298, "unexpected repair")
            for name, a in inputs.items():
                np.save(path / name, a, allow_pickle=False)
            files = {p.name: file_digest(p) for p in sorted(path.glob("*.npy"))}
        cost = dict(wall_s=perf_counter() - started, process=usage.process(), scope=scope.report())
        require(_binding() == binding, "producer changed during preparation")
        sha = _publish(
            path / "prep.json",
            dict(
                schema="casmi.discovery.density.input.v1",
                binding=binding,
                stats=stats,
                files=files,
                cost=cost,
            ),
        )
        path.rename(PREP)
    print(json.dumps(dict(sha=sha, stats=stats, bytes=sum(v["bytes"] for v in files.values()), cost=cost)))


def _validated_inputs(sha):
    meta = json.loads(authenticated(PREP / "prep.json", sha))
    require(
        meta["schema"] == "casmi.discovery.density.input.v1" and meta["binding"] == _binding(),
        "preparation changed",
    )
    contents = {p.name for p in PREP.iterdir()}
    require(contents == {"prep.json", *meta["files"]}, "unexpected input files")
    arrays = {}
    for name, info in meta["files"].items():
        path = PREP / name
        require(
            path.suffix == ".npy" and not path.is_symlink() and file_digest(path) == info,
            f"unexpected payload {name}",
        )
        if path.stem not in ("slot_owner", "owner"):
            arrays[path.stem] = np.load(path, mmap_mode="c", allow_pickle=False)
    return arrays, meta


def _plan(index, length, changed, group_batch, row_batch):
    """Group by repair eligibility, then minimize decoder padding per block."""
    valid = np.flatnonzero(index >= 0)
    order = valid[np.argsort(index[valid], kind="stable")]
    ptr = np.r_[0, np.bincount(index[valid], minlength=len(changed)).cumsum()]
    require((np.diff(ptr) > 0).all(), "unused memory row")
    for edited in (False, True):
        group = np.flatnonzero(changed == edited)
        for start in range(0, len(group), group_batch):
            ids = group[start : start + group_batch]
            rows = np.concatenate([order[ptr[i] : ptr[i + 1]] for i in ids])
            rows = rows[np.argsort(length[rows], kind="stable")]
            positions = np.searchsorted(ids, index[rows])
            batches = []
            for lo in range(0, len(rows), row_batch):
                block = rows[lo : lo + row_batch]
                batches.append((block, positions[lo : lo + row_batch], int(length[block[-1]])))
            yield edited, ids, batches


def _encode(model, formula, evidence, context, condition):
    if condition == "prior":
        return model.encode_formula(formula)
    if condition == "free":
        return model.encode(formula, **evidence)
    present = (context["c_tok"] != model.config.pad).any(-1)
    memory, mask = model.encode(formula, **evidence, p_analog=context["p_analog"], c_present=present)
    peaks = memory[:, 1 + model.config.spectra :]
    return memory, mask, *model.encode_context(formula, peaks, **context, p_w=evidence["p_w"])


def _check(output, n):
    require(output.keys() == {"length", *CONDITIONS}, "wrong score fields")
    length = output["length"]
    require(
        length.shape == (n,) and length.dtype == np.int64 and ((length == 0) | (length >= 2)).all(),
        "invalid target count",
    )
    live = length > 0
    for condition in CONDITIONS:
        values = output[condition]
        require(
            values.shape == (n,)
            and values.dtype == np.float32
            and np.isnan(values[~live]).all()
            and np.isfinite(values[live]).all()
            and (values[live] <= 0).all(),
            f"invalid scores for {condition}",
        )
    return output


def score(model, arrays, *, group_batch=128, row_batch=192):
    """Return log p(spelling including EOS | formula, condition) at original slot positions."""
    import torch

    from casmi.aligned.writer import evidence_fields

    cfg, device = model.config, next(model.parameters()).device
    require(
        not model.training and cfg.lossless and cfg.context and group_batch > 0 and row_batch > 0,
        "need eval mode, context, per-scan responses and positive batches",
    )
    index, length, tokens = (arrays[k] for k in ("index", "length", "tokens"))
    n, g = len(length), len(arrays["formula"])
    fields = evidence_fields(cfg)
    per_group = (*fields, *CONTEXT, "formula", "p_sw_repaired")
    require(
        index.shape == length.shape == (n,)
        and index.dtype == length.dtype == np.int64
        and 0 < g <= n
        and ((index >= -1) & (index < g)).all()
        and all(len(arrays[k]) == g for k in per_group),
        "invalid group address",
    )
    valid = index >= 0
    require(
        tokens.ndim == 2
        and tokens.shape[0] == n
        and tokens.shape[1] <= cfg.max_len
        and (tokens < cfg.vocab).all()
        and (tokens >= 0).all()
        and (length[valid] >= 3).all()
        and np.array_equal(length, (tokens != cfg.pad).sum(1))
        and (length[~valid] == 0).all(),
        "invalid token table",
    )
    changed = _response_change(arrays["p_sw"], arrays["p_sw_repaired"]) > 0
    result = {"length": np.maximum(length - 1, 0)}
    with (
        torch.inference_mode(),
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
    ):
        table = torch.as_tensor(tokens, device=device, dtype=torch.long)
        output = torch.full((n, 4, 2), torch.nan, device=device, dtype=torch.float32)
        inputs = {k: torch.as_tensor(arrays[k], device=device) for k in per_group}
        for edited, ids, blocks in _plan(index, length, changed, group_batch, row_batch):
            group = torch.as_tensor(ids, device=device)
            formula = inputs["formula"][group]
            ev = {k: inputs[k][group] for k in fields}
            ctx = {k: inputs[k][group] for k in CONTEXT}
            batches = []
            for rows, local, width in blocks:
                slot = torch.as_tensor(rows, device=device)
                batches.append((slot, torch.as_tensor(local, device=device), table[slot, :width]))
            for col, condition in enumerate(CONDITIONS):
                if condition == "repaired" and not edited:
                    for slot, _, _ in batches:
                        output[slot, col] = output[slot, col - 1]
                    continue
                if condition == "repaired":
                    ev["p_sw"] = inputs["p_sw_repaired"][group]
                encoded = _encode(model, formula, ev, ctx, condition)
                for slot, addr, spell in batches:
                    output[slot, col] = model.read(spell, addr, formula, *encoded)
        raw = output.cpu().numpy()
    require((raw[valid, :, 1] == result["length"][valid, None]).all(), "teacher target count mismatch")
    for i, k in enumerate(CONDITIONS):
        result[k] = -raw[:, i, 0]
    return _check(result, n)


def load(sha):
    """Read only an explicitly authorized release from this exact implementation."""
    meta = json.loads(authenticated(ROOT / "receipt.json", sha))
    binding = _binding()
    require(
        meta["schema"] == "casmi.discovery.density.v1"
        and meta["allow_promotion"] is False
        and all(meta.get(k) == v for k, v in binding.items()),
        "release binding changed",
    )
    with np.load(io.BytesIO(authenticated(ROOT / "scores.npz", meta["scores"])), allow_pickle=False) as src:
        require(len(src.files) == len(set(src.files)), "duplicate score field")
        return _check(dict(src), 34615)


def issue(sha):
    import torch

    from . import density_evidence

    require(not ROOT.exists(), "density already published")
    started = perf_counter()
    with usage.Scope() as scope:
        arrays, meta = _validated_inputs(sha)
        model = density_evidence.load_model().requires_grad_(False).to("cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        ready = perf_counter()
        output = score(model, arrays)
        finished = perf_counter()
        require(np.array_equal(output["length"], np.maximum(0, arrays["length"] - 1)), "length mismatch")
        changed = output["native"] != output["repaired"]
        valid = output["length"] > 0
        differences = int((changed & valid).sum())
        require(differences <= meta["stats"]["changed_slots"], "ineligible score changed")
    cost = dict(
        wall_s=finished - started,
        preparation_s=ready - started,
        score_s=finished - ready,
        cuda_allocated=torch.cuda.max_memory_allocated(),
        cuda_reserved=torch.cuda.max_memory_reserved(),
        process=usage.process(),
        scope=scope.report(),
    )
    require(meta["binding"] == _binding(), "producer changed during issue")
    with TemporaryDirectory(dir=ROOT.parent, prefix=".density-output-") as tmp:
        path = Path(tmp)
        np.savez(path / "scores.npz", **output)
        doc = dict(
            schema="casmi.discovery.density.v1",
            **meta["binding"],
            prep_sha=sha,
            preparation=meta,
            changed_scores=differences,
            scores=file_digest(path / "scores.npz")["sha256"],
            precision="bf16-autocast / fp32 summed log probabilities",
            cost=cost,
        )
        release = _publish(path / "receipt.json", doc)
        path.rename(ROOT)
    load(release)
    print(json.dumps(dict(sha=release, changed_scores=differences, cost=cost)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(required=True, dest="command")
    command.add_parser("prepare")
    command.add_parser("issue").add_argument("--sha", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        issue(args.sha)


if __name__ == "__main__":
    main()
