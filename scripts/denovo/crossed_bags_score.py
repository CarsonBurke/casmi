"""Compare spectral interactions for A and F on identical fixed drawings and scan pairs."""

import argparse
import json
import struct
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.decoder_law import allowed_tokens
from scripts.denovo.td_decode import A_HASH, HOLDOUT_HASH, digest

KEY_SHIFT = 32


def mapped_member(path, name):
    with ZipFile(path) as zipf, path.open("rb") as raw:
        info = zipf.getinfo(f"{name}.npy")
        if info.compress_type != ZIP_STORED:
            raise ValueError(f"Expected mmap-able archive member in {path}")
        raw.seek(info.header_offset)
        local = struct.unpack("<IHHHHHIIIHH", raw.read(30))
        if local[0] != 0x04034B50:
            raise ValueError(f"Invalid local ZIP header in {path}")
        bound = info.header_offset + 30 + local[-2] + local[-1]
        with zipf.open(info) as member:
            version = np.lib.format.read_magic(member)
            header = { (1, 0): np.lib.format.read_array_header_1_0,
                       (2, 0): np.lib.format.read_array_header_2_0 }[version]
            shape, fortran, dtype = header(member)
            return np.memmap(path, mode="r", dtype=dtype, shape=shape, offset=bound + member.tell(),
                             order="F" if fortran else "C")


def encoded(graph, spectrum):
    return (np.asarray(graph, dtype=np.int64) << KEY_SHIFT) | np.asarray(spectrum, dtype=np.int64)


def read_archive(path, wanted, values):
    if not len(wanted):
        return
    graph = mapped_member(path / "instances.npz", "row")
    spec = mapped_member(path / "instances.npz", "spec")
    parts = [(mapped_member(p, "mine"), mapped_member(p, "ll")) for p in sorted(path.glob("ll_*.npz"))]
    if not parts or any(mine.shape != graph.shape or ll.shape != graph.shape for mine, ll in parts):
        raise ValueError(f"Likelihood shards do not match the physical instance index in {path}")
    for start in range(0, len(graph), 1 << 18):
        end = min(start + (1 << 18), len(graph))
        key = encoded(graph[start:end], spec[start:end])
        dst = np.minimum(np.searchsorted(wanted, key), len(wanted) - 1)
        hit = np.flatnonzero(wanted[dst] == key)
        if len(hit):
            indices = hit + start
            for mine, ll in parts:
                has = mine[indices] & np.isfinite(ll[indices])
                values[dst[hit[has]]] = ll[indices[has]]


def forward(data, runs, drawings, pairs):
    tc = data / "tmp/frigid_audit_20261119/tc"
    views = drawings.select("qid", "ik14", "graph").join(pairs.select("qid", "own", "donor"), on="qid")
    own = encoded(views["graph"], views["own"])
    donor = encoded(views["graph"], views["donor"])
    wanted, inverse = np.unique(own, return_inverse=True)
    own_values = np.full(len(wanted), np.nan)
    for path in (data / "tmp/basin_20261119/l2/fread", runs / "one/forward/f0/holdout_bucket"):
        read_archive(path, wanted, own_values)
    instances = np.load(tc / "instances.npz")
    all_donor = encoded(instances["row"], instances["spec"])
    ll = np.load(tc / "ll.npz")["ll"]
    if len(ll) != len(all_donor):
        raise ValueError("T-C scores and index do not match")
    order = np.argsort(all_donor)
    sorted_donor = all_donor[order]
    pos = np.minimum(np.searchsorted(sorted_donor, donor), len(order) - 1)
    donor_values = np.where(sorted_donor[pos] == donor, ll[order[pos]], np.nan)
    return views.with_columns(
        pl.Series("f_own_view", own_values[inverse]), pl.Series("f_donor_view", donor_values),
    )


def writer(data, checkpoint, drawings, pairs, device_name='cpu', report=None):
    import torch
    from casmi.aligned.pack import WriterPack
    from casmi.aligned.wdata import evidence_rows
    from casmi.aligned.writer import Writer, config_of

    from casmi.device import amp_dtype
    from casmi.inverse.annotate import formula_counts

    if digest(checkpoint) != A_HASH:
        raise ValueError("Wrong A checkpoint")
    device = torch.device(device_name)
    pack = WriterPack(data / "aligned/wpack2")
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if state["holdout"] != HOLDOUT_HASH or state["step"] != 15000 or tuple(state["vocab"]) != pack.vocab.tokens:
        raise ValueError("Wrong writer binding")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = Writer(config_of(state["config"]), pack.vocab).eval()
    model.load_state_dict(state["model"])
    del state
    model = model.to(device)
    q = pairs.group_by("qid").agg(pl.col("formula").first(), pl.col("pack_own"), pl.col("pack_donor")).sort("qid")
    if max(q["pack_own"].list.len()) > model.config.spectra:
        raise ValueError("Paired bag exceeds writer scan capacity")
    qgroups = drawings.partition_by("qid", as_dict=True)
    rows = []
    dtype = amp_dtype(device) if device.type == "cuda" else torch.bfloat16
    scheduled = 0
    with torch.inference_mode(), torch.autocast(device.type, dtype=dtype):
        for offset in range(0, len(q), 16):
            part = q.slice(offset, 16)
            n = len(part)
            evidence = part["pack_own"].to_list() + part["pack_donor"].to_list()
            counts = torch.as_tensor(formula_counts(part["formula"].to_list()), device=device).repeat(2, 1)
            obs = {k: torch.as_tensor(v, device=device) for k, v in evidence_rows(pack, model.config, evidence).items()}
            memory, mask = model.encode(counts, **obs)
            records, ids, sources = [], [], []
            for owner, qid in enumerate(part["qid"]):
                for key, path in qgroups[(qid,)].select("ik14", "tokens").iter_rows():
                    records.append((qid, key))
                    ids.append(np.frombuffer(path, dtype=np.uint8))
                    sources.append(owner)
            cols = max(map(len, ids))
            tokens = np.full((len(ids), cols), pack.vocab.pad, dtype=np.uint8)
            for i, token in enumerate(ids):
                tokens[i, :len(token)] = token
            paths = torch.as_tensor(tokens, device=device, dtype=torch.long).repeat(2, 1)
            owner = torch.tensor([*sources, *(i + n for i in sources)], device=device)
            scheduled += (cols - 1) * len(paths)
            inputs, targets = paths[:, :-1], paths[:, 1:]
            remaining = model.heavy(counts)[owner, None] - model.token_atoms[inputs].cumsum(1)
            logits = model.decode(inputs, remaining, memory[owner], mask[owner]).float()
            allowed = allowed_tokens(remaining, model.token_atoms, pack.vocab)
            valid = targets != pack.vocab.pad
            terms = [logits, logits.masked_fill(~allowed, -torch.inf)]
            totals = []
            for vector in terms:
                logp = vector.log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)
                totals.append(logp.masked_fill(~valid, 0).sum(1).reshape(2, -1))
            totals = torch.stack(totals).cpu().numpy()
            rows.extend((*r, float(own), float(don), float(mown), float(mdon)) for r, own, don, mown, mdon in
                        zip(records, *totals[0], *totals[1], strict=True))
    if report is not None:
        report["scheduled_positions"] = scheduled
        if device.type == "cuda":
            report["device_peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
    return pl.DataFrame(rows, orient="row", schema={"qid": pl.UInt32, "ik14": pl.String,
                        "a_own": pl.Float64, "a_donor": pl.Float64, "masked_own": pl.Float64, "masked_donor": pl.Float64})


def probability(q, names):
    cells = {}
    for name in names:
        for view in ("own", "donor"):
            col = f"{name}_{view}"
            truth = q.filter(pl.col("role") == "truth")[col].item()
            rivals = q.filter(pl.col("role") != "truth")[col]
            cells[col] = float(((rivals < truth).sum() + .5 * (rivals == truth).sum()) / len(rivals))
        cells[f"interaction_{name}"] = cells[f"{name}_own"] - cells[f"{name}_donor"]
    cells["surplus"] = cells["interaction_f"] - cells["interaction_a"]
    return cells


def interval(rows):
    block = rows.group_by("formula").agg(value=pl.col("surplus").sum(), count=pl.len()).sort("formula")
    if not len(block):
        return None
    rng = np.random.default_rng(20261120)
    sample = rng.integers(len(block), size=(2000, len(block)))
    simulated = block["value"].to_numpy()[sample].sum(1) / block["count"].to_numpy()[sample].sum(1)
    return np.quantile(simulated, [.025, .975]).tolist()


def reduce(physical, teacher, drawings, pairs):
    scores = physical.group_by("qid", "ik14").agg(
        f_own=pl.col("f_own_view").sum(), f_donor=pl.col("f_donor_view").sum(),
        views=(pl.col("f_own_view").is_finite() & pl.col("f_donor_view").is_finite()).sum(),
        n_views=pl.len(),
    ).join(teacher, on=["qid", "ik14"], validate="1:1").join(
        drawings.select("qid", "ik14", "role"), on=["qid", "ik14"], validate="1:1",
    )
    names = ("f", "a", "masked")
    clean = pl.col("views") == pl.col("n_views")
    for model in names[1:]:
        clean &= pl.col(f"{model}_own").is_finite() & pl.col(f"{model}_donor").is_finite()
    q = pl.DataFrame([{"qid": qid, **probability(t, names)} for (qid,), t in scores.group_by("qid") if t.filter(clean).height == len(t)])
    q = q.with_columns(pl.col("qid").cast(pl.UInt32))
    universe = pairs.select("qid", "pool", "near", "readable", "formula").unique("qid")
    complete = universe.join(q, on="qid", how="left", validate="1:1")
    result = {}
    for label, rows in (("all", complete), ("readable", complete.filter("readable")),
                        ("np", complete.filter(pl.col("pool") == "z_np")), ("far", complete.filter(~pl.col("near")))):
        s = rows.drop_nulls("surplus")
        result[label] = {"planned": len(rows), "complete": len(s), "surplus_95": interval(s),
                         **s.select(pl.col("surplus", *[f"interaction_{m}" for m in names]).mean()).row(0, named=True)}
    return scores, complete, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "runs", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads((args.out / "plan.json").read_text())
    for name, sha in plan["inputs"].items():
        if digest(args.out / name) != sha:
            raise ValueError(f"Replaced frozen input {name}")
    with Scope(.1, whole=True) as scope:
        pairs = pl.read_parquet(args.out / "pairs.parquet")
        drawings = pl.read_parquet(args.out / "drawings.parquet")
        physical = forward(args.data, args.runs, drawings, pairs)
        teacher = writer(args.data, args.runs / "aligned/ab/novel-z/best.pt", drawings, pairs)
        scores, queries, summary = reduce(physical, teacher, drawings, pairs)
        for name, t in (("f_views", physical), ("scores", scores), ("queries", queries)):
            t.write_parquet(args.out / f"{name}.parquet")
    all_rows = summary["all"]
    gate = all_rows["surplus"] >= .08 and all_rows["surplus_95"][0] > 0 and summary["readable"]["surplus"] > 0
    receipt = {"summary": summary, "fit_gate": gate, "scope": scope.report(), "process": process(), "gpu_s": 0}
    (args.out / "result.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
