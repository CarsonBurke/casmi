"""Complete projection-head adaptation on freshly encoded, frozen inverse features.

All commands are queued through mlq. The cache stores the original spectrum 384-d
and molecule 256-d projection inputs, not normalized embeddings. Four independent
head fits share their initialization, cohort, negative roster and completed exposure.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from casmi.batchbuf import layout, views
from casmi.checkpoint import save_atomic
from casmi.cuda_graph import GraphedForward, GraphedStep, StaticBatch, use_expandable_segments
from casmi.inverse.annotate import formula_counts
from casmi.inverse.data import InverseShape, key_hash
from casmi.inverse.provenance import negative_exclusion_masks, verify_corrected_splits
from casmi.inverse.score import load_inverse
from casmi.molgraph import GraphStore, graph_cache
from casmi.spectra import SpectrumStore
from casmi.training import device_lrs, eligible_spectra, param_groups

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "data/tmp/refactor_20261106/sigreg_probe"
CKPT = ROOT / "runs/inverse/v3_mined8x/best.pt"
AUDIT = ROOT / "data/tmp/inverse_architecture/negative_identity_audit.json"
ARMS = {
    "global": (0.0, 0.0, 0, 0.0),
    "iso": (1.0, 0.0, 0, 0),
    "csls": (1.0, 1.0, 32, 0.0),
    "sigreg": (1.0, 1.0, 32, 0.05),
}
C = 16


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_adaptation(
    path, binding, results, arm, heads, optimizer, position, history, arm_seconds, job_seconds
):
    save_atomic(
        {
            "binding": binding,
            "results": results,
            "arm": arm,
            "heads": heads.state_dict(),
            "opt": optimizer.state_dict(),
            "position": position,
            "history": history,
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state(),
            "arm_seconds": arm_seconds,
            "job_seconds": job_seconds,
        },
        path,
    )


def select_negatives(
    owner_key: str, hard: list[int], random_pool: np.ndarray, keys: np.ndarray, owner: int, count: int = C - 1
) -> list[int]:
    """A fixed, identity-distinct roster: up to three hard, then same-formula decoys."""
    chosen, seen = [], {owner_key}
    for row in hard[:3]:
        if len(chosen) >= count:
            break
        if keys[row] not in seen:
            chosen.append(int(row))
            seen.add(keys[row])
    rng = np.random.default_rng((0, owner))
    sampled = rng.choice(len(random_pool), min(len(random_pool), count * 3 + 1), replace=False)
    order = random_pool[sampled]
    for row in order:
        if len(chosen) >= count:
            break
        if keys[row] not in seen:
            chosen.append(int(row))
            seen.add(keys[row])
    if len(chosen) < count:
        for row in random_pool:
            if len(chosen) >= count:
                break
            if keys[row] not in seen:
                chosen.append(int(row))
                seen.add(keys[row])
    return chosen


def source_bindings(ckpt: Path) -> dict:
    files = [
        ckpt,
        ckpt.parent / "config.json",
        AUDIT,
        *(
            ROOT / "data/splits" / n
            for n in (
                "queries.parquet",
                "val_spectra.npy",
                "train_excluded_mols.npy",
                "train_excluded_spectra.npy",
            )
        ),
        *(
            ROOT / "data" / p
            for p in ("corpus/structures.parquet", "decoys/decoys.parquet", "decoys/hard.parquet")
        ),
    ]
    files += [
        ROOT / "data/corpus/spectra_store" / n
        for n in ("meta.parquet", "ce.npy", "adducts.txt", "peak_off.npy", "mz.npy", "intensity.npy")
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def file_stat(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino}


def prepare(args) -> None:
    started = time.monotonic()
    cfg = json.loads((args.ckpt.parent / "config.json").read_text())
    spectra = SpectrumStore()
    structures = pl.read_parquet(
        ROOT / "data/corpus/structures.parquet", columns=["mol_id", "key", "smiles", "formula"]
    )
    if not np.array_equal(structures["mol_id"].to_numpy(), np.arange(len(structures))):
        raise ValueError("corpus mol_id must index its source rows")
    excluded = np.load(ROOT / "data/splits/train_excluded_mols.npy")
    verify_corrected_splits(ROOT, AUDIT, ROOT / "data/splits")
    ok = eligible_spectra(spectra, None, SimpleNamespace(**cfg))
    train_ok = ok & ~np.isin(spectra.mol_id, excluded)
    train_ok[np.load(ROOT / "data/splits/train_excluded_spectra.npy")] = False
    graph_rows = graph_cache().rows(structures["smiles"], workers=args.workers)
    usable = GraphStore.cached(graph_cache()).atoms(graph_rows) > 0
    train_ok &= usable[spectra.mol_id]
    tr = (
        pl.DataFrame({"spec": np.flatnonzero(train_ok), "mol_id": spectra.mol_id[train_ok]})
        .with_columns(h=pl.col("spec").hash(7))
        .sort("mol_id", "h")
        .group_by("mol_id", maintain_order=True)
        .head(args.spectra_per_owner)
    )
    val = np.load(ROOT / "data/splits/val_spectra.npy")
    val = val[ok[val] & usable[spectra.mol_id[val]]]
    val_groups = {}
    for m, ids in (
        pl.DataFrame({"mol_id": spectra.mol_id[val], "spec": val})
        .group_by("mol_id")
        .agg("spec")
        .sort("mol_id")
        .iter_rows()
    ):
        val_groups[m] = np.asarray(ids, np.int64)
    decoys = pl.read_parquet(
        ROOT / "data/decoys/decoys.parquet", columns=["key", "smiles", "formula"]
    ).with_row_index("source_row")
    hard = pl.read_parquet(
        ROOT / "data/decoys/hard.parquet", columns=["mol_id", "key", "smiles", "formula", "tanimoto"]
    ).with_row_index("source_row")
    masks = negative_exclusion_masks(
        ROOT,
        AUDIT,
        excluded,
        {"decoys": len(decoys), "hard": len(hard)},
        {"decoys": "data/decoys/decoys.parquet", "hard": "data/decoys/hard.parquet"},
    )
    n0, n1 = len(structures), len(decoys)
    sources = pl.concat(
        [
            structures.select("key", "smiles", "formula").with_row_index("ref"),
            decoys.select("key", "smiles", "formula").with_row_index("ref", offset=n0),
            hard.select("key", "smiles", "formula").with_row_index("ref", offset=n0 + n1),
        ]
    )
    keys = sources["key"].to_numpy()
    owner_keys, owner_formula = structures["key"].to_numpy(), structures["formula"].to_numpy()
    d_allowed = decoys.filter(pl.Series(~masks["decoys"]))
    dmap = {
        f: np.asarray(rows, np.int64) + n0
        for f, rows in d_allowed.group_by("formula").agg("source_row").iter_rows()
    }
    d_all = {
        f: np.asarray(rows, np.int64) + n0
        for f, rows in decoys.group_by("formula").agg("source_row").iter_rows()
    }
    h_allowed = (
        hard.filter(pl.Series(~masks["hard"]))
        .join(structures.select("mol_id", pl.col("formula").alias("owner_formula")), on="mol_id")
        .filter(pl.col("formula") == pl.col("owner_formula"))
        .sort(["mol_id", "tanimoto", "key"], descending=[False, True, False])
        .group_by("mol_id", maintain_order=True)
        .head(3)
    )
    hmap = {
        m: (np.asarray(rows, np.int64) + n0 + n1).tolist()
        for m, rows in h_allowed.group_by("mol_id").agg("source_row").iter_rows()
    }
    owners = tr["mol_id"].unique().sort().to_numpy()
    rosters = np.full((len(owners), C), -1, np.int64)
    for i, owner in enumerate(owners):
        negatives = select_negatives(
            owner_keys[owner],
            hmap.get(owner, []),
            dmap.get(owner_formula[owner], np.zeros(0, np.int64)),
            keys,
            int(owner),
        )
        rosters[i, : 1 + len(negatives)] = [owner, *negatives]
    # Original validation source sets: all DECOY, plus HARD not already represented.
    hval = hard.filter(pl.col("mol_id").is_in(list(val_groups)))
    hvmap = {
        m: np.asarray(rows, np.int64) + n0 + n1
        for m, rows in hval.group_by("mol_id").agg("source_row").iter_rows()
    }
    val_owners, candidates, kinds, offsets = [], [], [], [0]
    raw_val_counts = {
        "decoy_rows": 0,
        "hard_rows": 0,
        "queries_without_decoys": 0,
        "metric_equivalent_decoy_rows_excluded": 0,
    }
    for owner in sorted(val_groups):
        ds = d_all.get(owner_formula[owner], np.zeros(0, np.int64))
        equivalent = keys[ds] == owner_keys[owner]
        raw_val_counts["metric_equivalent_decoy_rows_excluded"] += int(equivalent.sum())
        ds = ds[~equivalent]
        if not len(ds):
            raw_val_counts["queries_without_decoys"] += 1
            continue
        raw_val_counts["decoy_rows"] += len(ds)
        raw_val_counts["hard_rows"] += len(hvmap.get(owner, []))
        seen, chosen, role = {owner_keys[owner]}, [owner], [0]
        for typ, rows in ((1, ds), (3, hvmap.get(owner, []))):
            for row in rows:
                if keys[row] not in seen:
                    chosen.append(int(row))
                    role.append(typ)
                    seen.add(keys[row])
        val_owners.append(owner)
        candidates.extend(chosen)
        kinds.extend(role)
        offsets.append(len(candidates))
    selected = np.unique(np.r_[rosters[rosters >= 0], candidates])
    molecules = (
        sources.filter(pl.col("ref").is_in(selected))
        .unique("key", maintain_order=True)
        .with_row_index("mol_row")
    )
    rowmap = (
        sources.filter(pl.col("ref").is_in(selected))
        .select("ref", "key")
        .join(molecules.select("key", "mol_row"), on="key")
    )
    remap = np.full(len(sources), -1, np.int64)
    remap[rowmap["ref"].to_numpy()] = rowmap["mol_row"].to_numpy()
    rosters[rosters >= 0] = remap[rosters[rosters >= 0]]
    candidates = remap[np.asarray(candidates)]
    mol_graph = graph_cache().rows(molecules["smiles"], workers=args.workers)
    mol_usable = GraphStore.cached(graph_cache()).atoms(mol_graph) > 0
    if not mol_usable[rosters[:, 0]].all():
        raise ValueError(
            "metric identity collapse changed a usable training positive to an unusable representation"
        )
    train_specs = tr["spec"].to_numpy()
    # Match isomer_candidates: exclude owners with no non-equivalent DECOY
    # before consuming the single deterministic acquisition-sampling RNG stream.
    rng = np.random.default_rng(0)
    val = np.concatenate(
        [rng.choice(val_groups[m], min(4, len(val_groups[m])), replace=False) for m in val_owners]
    )
    spec_ids = np.unique(np.r_[train_specs, val])
    spec_owner = spectra.mol_id[spec_ids]
    ref_order = np.argsort(pl.Series(train_specs).hash(19).to_numpy(), kind="stable")[:16384]
    arrays = {
        "spec_ids": spec_ids,
        "spec_hash": np.array([key_hash(k) for k in owner_keys[spec_owner]], np.int64),
        "train_spec_rows": np.searchsorted(spec_ids, train_specs),
        "train_owner_idx": np.searchsorted(owners, tr["mol_id"].to_numpy()),
        "train_candidates": rosters,
        "mol_usable": mol_usable,
        "mol_hash": np.array([key_hash(k) for k in molecules["key"]], np.int64),
        "mol_formula": formula_counts(molecules["formula"].to_list()).astype(np.int16),
        "val_spec_rows": np.searchsorted(spec_ids, val),
        "val_owner_idx": np.searchsorted(val_owners, spectra.mol_id[val]),
        "val_candidates": candidates,
        "val_kind": np.asarray(kinds, np.uint8),
        "val_offsets": np.asarray(offsets, np.int64),
        "ref_spec_rows": np.searchsorted(spec_ids, train_specs[ref_order]),
    }
    # Wrong spectra match formula, library/instrument, adduct and a 10-unit CE bin.
    ce = np.where(np.isfinite(spectra.ce), spectra.ce, 0).sum(1) / np.maximum(
        np.isfinite(spectra.ce).sum(1), 1
    )

    def acquisition(spec):
        return (
            owner_formula[spectra.mol_id[spec]],
            int(spectra.lib_id[spec]),
            int(spectra.domain_id[spec]),
            int(spectra.adduct_id[spec]),
            int(round(ce[spec] / 10)),
        )

    swap = {}
    for spec in train_specs:
        swap.setdefault(acquisition(spec), []).append(int(spec))
    pairs = []
    for spec, oi in zip(val, arrays["val_owner_idx"], strict=True):
        a, b = offsets[oi : oi + 2]
        for role in (1, 3):
            choices = np.flatnonzero(np.asarray(kinds[a:b]) == role)
            if not len(choices):
                continue
            true, rival = int(candidates[a]), int(candidates[a + choices[0]])
            excluded_keys = {int(arrays["mol_hash"][true]), int(arrays["mol_hash"][rival])}
            for other in swap.get(acquisition(spec), []):
                if key_hash(owner_keys[spectra.mol_id[other]]) not in excluded_keys:
                    pairs.append((np.searchsorted(spec_ids, other), true, rival, role))
                    break
    arrays["mismatch_pairs"] = np.asarray(pairs, np.int64).reshape(-1, 4)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "plan.npz", **arrays)
    molecules.write_parquet(args.out / "molecules.parquet")
    pl.DataFrame({"spec": spec_ids, "mol_id": spec_owner}).write_parquet(args.out / "spectra.parquet")
    recipe = {
        "spectra_per_owner": args.spectra_per_owner,
        "C": C,
        "hard_requested": 3,
        "seed": 0,
        "train_conditioning": "own trained libraries; dropout disabled for frozen encoder extraction",
        "validation_metric": "original val_spectra, up to4/owner; OWNER+DECOY and +HARD; metric-key dedup expected ties",
        "scope": "projection heads only; fixed backbone features; complete selected eligible-owner cohort",
    }
    report = {
        "inputs": source_bindings(args.ckpt),
        "preparation_code": hashlib.sha256(
            (inspect.getsource(prepare) + inspect.getsource(select_negatives)).encode()
        ).hexdigest(),
        "recipe": recipe,
        "counts": {
            "eligible_train_spectra": int(train_ok.sum()),
            "train_owners": len(owners),
            "train_examples": len(train_specs),
            "spectrum_features": len(spec_ids),
            "molecule_features": len(molecules),
            "unsupported_molecules": int((~mol_usable).sum()),
            "val_owners": len(val_owners),
            "val_spectra": len(val),
            "val_candidate_pairs": len(candidates),
            "mismatch_pairs": len(pairs),
            "mean_train_negative_count": float((rosters >= 0).sum(1).mean() - 1),
            "original_validation_source_rows": raw_val_counts,
        },
        "payloads": {
            name: digest(args.out / name) for name in ("plan.npz", "molecules.parquet", "spectra.parquet")
        },
        "prepare_seconds": time.monotonic() - started,
    }
    report["input_stats"] = {name: file_stat(ROOT / name) for name in report["inputs"]}
    atomic_json(args.out / "plan.json", report)
    print(json.dumps(report, indent=2), flush=True)


def read_plan(out: Path) -> tuple[dict, dict]:
    manifest = json.loads((out / "plan.json").read_text())
    for name, value in manifest["payloads"].items():
        if digest(out / name) != value:
            raise ValueError(f"frozen probe payload changed: {name}")
    for name, frozen in manifest.get("input_stats", {}).items():
        if file_stat(ROOT / name) != frozen and digest(ROOT / name) != manifest["inputs"][name]:
            raise ValueError(f"frozen source changed: {name}")
    return dict(np.load(out / "plan.npz")), manifest


def extraction_binding(args, manifest, kind):
    sources = [ROOT / "src/casmi/inverse" / f"{n}.py" for n in ("model", "data", "score")]
    sources += [
        ROOT / "src/casmi" / n for n in ("forward/model.py", "transformer.py", "cuda_graph.py", "molgraph.py")
    ]
    return {
        "plan": digest(args.out / "plan.json"),
        "checkpoint": digest(args.ckpt),
        "kind": kind,
        "code": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        "extractor": hashlib.sha256(
            (inspect.getsource(extract) + inspect.getsource(InputFeatures)).encode()
        ).hexdigest(),
        "precision": "native BF16 encoder; original projection inputs rounded to BF16 and exactly stored as float32",
    }


class InputFeatures(nn.Module):
    def __init__(self, model, kind, mols=0):
        super().__init__()
        self.model, self.kind, self.mols = model, kind, mols

    def forward(self, batch):
        if self.kind == "spec":
            _, tokens = self.model.spec.encode(batch)
            value = tokens[batch["spec_tok"].long()]
        else:
            _, value = self.model.mol.tokens(batch, self.mols)
        return {"features": value.to(torch.bfloat16)}


def feature_array(path, shape, previous):
    if previous is not None:
        if not path.exists():
            raise ValueError("saved feature progress has no payload")
        array = np.load(path, mmap_mode="r+")
        if array.shape != shape or array.dtype != np.float32:
            raise ValueError("saved feature cache shape/dtype differs")
        if previous.get("complete") and digest(path) != previous["sha256"]:
            raise ValueError("completed feature cache payload changed")
        return array
    # Without published progress no row is trusted. Recreate every row, including
    # an orphan payload from a process killed before its first progress write.
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)


@torch.inference_mode()
def extract(args, kind):
    started = time.monotonic()
    from casmi.forward.reductions import require_native_bf16
    from casmi.studies.csls import MoleculeBatches

    use_expandable_segments()
    require_native_bf16()
    plan, manifest = read_plan(args.out)
    binding = extraction_binding(args, manifest, kind)
    marker = args.out / f"{kind}_features.json"
    path = args.out / f"{kind}_features.npy"
    previous = None
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous["binding"] != binding:
            raise ValueError("raw feature extraction recipe changed")
        if previous.get("complete"):
            expected_rows = len(plan["spec_ids"]) if kind == "spec" else len(plan["mol_hash"])
            feature_array(path, (expected_rows, previous["width"]), previous)
            return
    model, cfg = load_inverse(args.ckpt, "cuda", own_library=True)
    size = len(plan["spec_ids"]) if kind == "spec" else len(plan["mol_hash"])
    width = model.cfg.d_model if kind == "spec" else model.cfg.graph_d
    result = feature_array(path, (size, width), previous)
    if kind == "spec":
        shape = InverseShape(spectra=1024, rows=1024, row_len=136, peaks=128, mols=2, entries=1, ce_values=6)
        spectra = SpectrumStore()
        total = math.ceil(size / 1024)

        def batches():
            for i in range(total):
                ids = plan["spec_ids"][i * 1024 : (i + 1) * 1024]
                buf, _ = shape.collate(spectra, ids.tolist(), None)
                yield i, np.arange(i * 1024, i * 1024 + len(ids)), buf
    else:
        molecules = pl.read_parquet(args.out / "molecules.parquet")
        usable = np.flatnonzero(plan["mol_usable"])
        ds = MoleculeBatches(molecules["smiles"].gather(usable), args.workers)
        shape, total = ds.shape, len(ds)
        loader = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True)

        def batches():
            for i, (rows, buf) in enumerate(loader):
                yield i, usable[rows.numpy()], buf

    wrapper = InputFeatures(model, kind, shape.mols).eval()
    forward = GraphedForward(
        wrapper,
        torch.compile(wrapper, dynamic=False, fullgraph=True),
        StaticBatch(shape, torch.device("cuda")),
        torch.bfloat16,
    )
    completed = json.loads(marker.read_text()).get("completed", []) if marker.exists() else []
    done = set(completed)
    for index, rows, buf in batches():
        if index in done:
            continue
        features = forward(buf)["features"][: len(rows)]
        result[rows] = features.float().cpu().numpy()
        done.add(index)
        if len(done) % 25 == 0:
            print(f"{kind} {len(done)}/{total} batches {time.monotonic() - started:.1f}s", flush=True)
            result.flush()
            atomic_json(marker, {"binding": binding, "complete": False, "completed": sorted(done)})
        if time.monotonic() - started > args.session_minutes * 60:
            result.flush()
            atomic_json(marker, {"binding": binding, "complete": False, "completed": sorted(done)})
            return
    if kind == "mol":
        result[~plan["mol_usable"]] = 0
    result.flush()
    if not np.isfinite(result).all():
        raise ValueError("nonfinite raw head inputs")
    atomic_json(
        marker,
        {
            "binding": binding,
            "complete": True,
            "completed": sorted(done),
            "rows": size,
            "width": width,
            "seconds": time.monotonic() - started,
            "sha256": digest(path),
        },
    )


class Heads(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.spec_out = nn.Linear(state["spec.out.weight"].shape[1], state["spec.out.weight"].shape[0])
        self.mol_out = nn.Linear(state["mol.out.weight"].shape[1], state["mol.out.weight"].shape[0])
        self.spec_out.load_state_dict({k: state[f"spec.out.{k}"] for k in ("weight", "bias")})
        self.mol_out.load_state_dict({k: state[f"mol.out.{k}"] for k in ("weight", "bias")})
        self.log_scale = nn.Parameter(state["log_scale"].clone())

    def scale(self):
        return self.log_scale.exp().clamp(max=100.0)

    def forward(self, spec, mol, raw=False):
        s, m = self.spec_out(spec), self.mol_out(mol)
        out = {"spec": F.normalize(s, dim=-1), "mol": F.normalize(m, dim=-1)}
        if raw:
            out |= {"spec_raw": s.float(), "mol_raw": m.float()}
        return out


@dataclass(frozen=True)
class ProbeShape:
    batch: int

    def layout(self):
        return layout({"spec_row": (np.int64, (self.batch,)), "owner_row": (np.int64, (self.batch,))})

    def views(self, buf):
        return views(buf, self.layout()[0])

    def collate(self, spec, owner):
        if len(spec) != len(owner) or len(spec) > self.batch:
            raise ValueError("head batches need matching spectrum/owner rows within capacity")
        buf = np.zeros(self.layout()[1], np.uint8)
        fields = self.views(buf)
        for name, values in (("spec_row", spec), ("owner_row", owner)):
            fields[name][:] = -1
            fields[name][: len(values)] = values
        return torch.from_numpy(buf)


def epoch_batches(identity, batch, epoch):
    """Use every selected acquisition once, with distinct positive identities per batch.

    Acquisition-number subpasses avoid exposing an anchor's second acquisition
    as an off-anchor reference for its own decoys. The stream is replayable from
    epoch/index without preserving a mutable sampler RNG.
    """
    _, inverse = np.unique(identity, return_inverse=True)
    seen = np.zeros(int(inverse.max()) + 1, np.int64)
    rank = np.empty(len(identity), np.int64)
    for i, owner in enumerate(inverse):
        rank[i] = seen[owner]
        seen[owner] += 1
    result = []
    for occurrence in range(int(rank.max()) + 1):
        rows = np.flatnonzero(rank == occurrence)
        order = np.random.default_rng((0, epoch, occurrence)).permutation(rows)
        result.extend(order[a : a + batch] for a in range(0, len(order), batch))
    return result


class HeadStep(GraphedStep):
    def __init__(self, heads, feature_spec, feature_mol, plan, arm, shape, lr):
        from casmi.inverse.objectives import SIGReg
        from casmi.inverse.train import contrastive_loss, stats_names

        super().__init__(StaticBatch(shape, torch.device("cuda")), 3)
        self.heads, self.features, self.plan = heads, (feature_spec, feature_mol), plan
        self.arm = ARMS[arm]
        self.forward = torch.compile(heads, dynamic=False, fullgraph=True)
        reg = SIGReg(256).cuda() if self.arm[3] else None
        self.loss = torch.compile(
            lambda out, scale, batch: contrastive_loss(
                out,
                scale,
                batch,
                0.0,
                iso_infonce_weight=self.arm[0],
                csls_alpha=self.arm[1],
                csls_topk=self.arm[2],
                sigreg_weight=self.arm[3],
                sigreg=reg,
            ),
            dynamic=False,
            fullgraph=True,
        )
        self.names = stats_names(False, supervised=any(self.arm))
        groups = param_groups(list(heads.parameters()), heads, 0.05)
        for group in groups:
            group["lr"] = torch.tensor(lr, device="cuda")
        self.opt = torch.optim.AdamW(groups, lr=lr, fused=True, capturable=True)
        self.stats = torch.zeros(len(self.names), device="cuda")
        self.gradient = torch.zeros((), device="cuda")

    def _prepare(self):
        self.opt.zero_grad(set_to_none=True)

    def inputs(self):
        sr, owner = self.batch.views["spec_row"], self.batch.views["owner_row"]
        roster = self.plan["train_candidates"][owner.clamp(min=0)]
        roster = torch.where(owner[:, None] >= 0, roster, -1).flatten()
        mr = torch.cat([roster, roster.new_full((1,), -1)])
        mv = (mr >= 0) & self.plan["mol_usable"][mr.clamp(min=0)]
        batch = {
            "spec_valid": sr >= 0,
            "mol_valid": mv,
            "mol_hash": self.plan["mol_hash"][mr.clamp(min=0)],
            "target_hash": self.plan["spec_hash"][sr.clamp(min=0)],
            "mol_formula": self.plan["mol_formula"][mr.clamp(min=0)],
        }
        return self.features[0][sr.clamp(min=0)], self.features[1][mr.clamp(min=0)], batch

    def _body(self):
        s, m, batch = self.inputs()
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.forward(s, m, bool(self.arm[3]))
        loss, stats = self.loss(out, self.heads.scale(), batch)
        loss.backward()
        with torch.no_grad():
            self.gradient.copy_(
                torch.nn.utils.clip_grad_norm_(list(self.heads.parameters()), 1.0, foreach=True)
            )
            self.opt.step()
            self.stats.copy_(stats)


def gradient_audit(step, buf):
    """Initial full-batch loss gradients; no update or quality claim from this check."""
    from casmi.inverse.objectives import adjusted_logits, negative_probability_mass

    params = list(step.heads.parameters())
    with torch.random.fork_rng(devices=[torch.device("cuda")]):
        step.batch.load(buf)
        s, m, batch = step.inputs()
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        terms = {"global_loss": 1.0, "total_loss": 1.0}
        for name, coefficient in (
            ("iso_loss", step.arm[0]),
            ("sigreg_spec", step.arm[3] / 3),
            ("sigreg_mol", step.arm[3] / 3),
            ("sigreg_residual", step.arm[3] / 3),
        ):
            if name in step.names:
                terms[name] = coefficient
        report = {}
        for name, coefficient in terms.items():
            # Compiled backward donates its saved buffers. Each component gets a
            # fresh graph, with identical SIGReg directions for fair comparison.
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                out = step.forward(s, m, bool(step.arm[3]))
            loss, stats = step.loss(out, step.heads.scale(), batch)
            term = (
                loss
                if name == "total_loss"
                else stats[0 if name == "global_loss" else step.names.index(name)]
            )
            gradients = torch.autograd.grad(term, params, retain_graph=False, allow_unused=True)
            lengths = [g.float().norm() for g in gradients if g is not None]
            norm = float(torch.stack(lengths).norm().item()) if lengths else 0.0
            report[name] = {
                "value": float(term.detach().item()),
                "coefficient": coefficient,
                "gradient_norm": norm,
                "weighted_gradient_norm": norm * coefficient,
            }
        with torch.no_grad():
            logits = step.heads.scale() * out["spec"].float() @ out["mol"].float().T
            corrected, _, _ = adjusted_logits(logits, batch, step.arm[1], step.arm[2])
        report["negative_probability_mass_raw"] = {
            k: float(v.item()) for k, v in negative_probability_mass(logits, batch).items()
        }
        report["negative_probability_mass_corrected"] = {
            k: float(v.item()) for k, v in negative_probability_mass(corrected, batch).items()
        }
        report["scope"] = (
            "one complete initial static batch; fresh compiled graph/component with identical RNG; no parameter update; RNG restored; norms are not capacity attribution"
        )
        return report


def run(args):
    started = time.monotonic()
    from casmi.forward.reductions import require_native_bf16
    from casmi.studies._sigreg_probe_eval import evaluate

    use_expandable_segments()
    require_native_bf16()
    plan, manifest = read_plan(args.out)
    for kind in ("spec", "mol"):
        marker = json.loads((args.out / f"{kind}_features.json").read_text())
        if not marker["complete"] or marker["binding"] != extraction_binding(args, manifest, kind):
            raise ValueError("raw feature cache incomplete or stale")
        if digest(args.out / f"{kind}_features.npy") != marker["sha256"]:
            raise ValueError("raw feature payload changed")
    spec = np.load(args.out / "spec_features.npy", mmap_mode="r")
    mol = np.load(args.out / "mol_features.npy", mmap_mode="r")
    device = torch.device("cuda")
    features = (torch.tensor(np.asarray(spec), device=device), torch.tensor(np.asarray(mol), device=device))
    tensors = {
        k: torch.tensor(plan[k], device=device)
        for k in ("train_candidates", "mol_usable", "mol_hash", "spec_hash", "mol_formula")
    }
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)["model"]
    shape = ProbeShape(args.batch)
    n = len(plan["train_spec_rows"])
    identities = plan["spec_hash"][plan["train_spec_rows"]]
    per_epoch = len(epoch_batches(identities, args.batch, 0))
    total = args.epochs * per_epoch
    binding = {
        "plan": digest(args.out / "plan.json"),
        "spec": digest(args.out / "spec_features.json"),
        "mol": digest(args.out / "mol_features.json"),
        "source": digest(Path(__file__)),
        "objective": digest(ROOT / "src/casmi/inverse/objectives.py"),
        "loss": digest(ROOT / "src/casmi/inverse/train.py"),
        "evaluation": digest(ROOT / "src/casmi/studies/_sigreg_probe_eval.py"),
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "total_updates_per_arm": total,
    }
    checkpoint = args.out / "head_resume.pt"
    saved = (
        torch.load(checkpoint, map_location="cpu", weights_only=False)
        if checkpoint.exists() and not args.audit_only
        else None
    )
    if saved and saved["binding"] != binding:
        raise ValueError("head adaptation resume recipe changed")
    results = saved["results"] if saved else {}
    timing_audit = {}
    for arm in ARMS:
        if arm in results:
            continue
        torch.manual_seed(0)
        heads = Heads(state).to(device)
        step = HeadStep(heads, *features, tensors, arm, shape, args.lr)
        if args.audit_only:
            rows = epoch_batches(identities, args.batch, 0)[0]
            buf = shape.collate(plan["train_spec_rows"][rows], plan["train_owner_idx"][rows])
            torch.cuda.synchronize()
            timing_start = time.monotonic()
            for _ in range(4):
                step(buf)
            torch.cuda.synchronize()
            compilation = time.monotonic() - timing_start
            timing_start = time.monotonic()
            before_rng = torch.cuda.get_rng_state()
            for _ in range(16):
                step(buf)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - timing_start
            values = step.stats.tolist()
            rng_advanced = not torch.equal(before_rng, torch.cuda.get_rng_state())
            if (
                not all(math.isfinite(v) for v in values)
                or not math.isfinite(step.gradient.item())
                or not all(bool(torch.isfinite(p).all()) for p in heads.parameters())
                or step.graph is None
                or (ARMS[arm][3] and not rng_advanced)
            ):
                raise ValueError("compiled head CUDA-graph admission failed")
            timing_audit[arm] = {
                "first_four_calls_seconds": compilation,
                "steady_seconds_per_update": elapsed / 16,
                "estimated_complete_training_seconds": compilation + total * elapsed / 16,
                "planned_complete_updates": total,
                "planned_epochs": args.epochs,
                "cuda_graph_captured": True,
                "cuda_rng_advanced_on_replay": rng_advanced,
                "scope": "timing/finite-gradient admission on discarded heads; no quality scores or retained weights",
            }
            del step, heads
            torch.cuda.empty_cache()
            continue
        position, history, arm_seconds = 0, [], 0.0
        if saved and saved["arm"] == arm:
            heads.load_state_dict(saved["heads"])
            step.opt.load_state_dict(saved["opt"])
            device_lrs([step.opt])
            position, history = saved["position"], saved["history"]
            arm_seconds = saved.get("arm_seconds", 0.0)
            torch.set_rng_state(saved["rng_cpu"])
            torch.cuda.set_rng_state(saved["rng_cuda"])

        epoch_order, epoch = None, -1
        arm_started = time.monotonic()
        if position == 0 and not history:
            first = epoch_batches(identities, args.batch, 0)[0]
            audit = gradient_audit(
                step, shape.collate(plan["train_spec_rows"][first], plan["train_owner_idx"][first])
            )
            history.append({"update": 0, "gradient_audit": audit})
        while position < total:
            e, b = divmod(position, per_epoch)
            if e != epoch:
                epoch_order, epoch = epoch_batches(identities, args.batch, e), e
            rows = epoch_order[b]
            progress = position / max(total - 1, 1)
            lr = (
                args.lr
                * min((position + 1) / max(1, total // 20), 1.0)
                * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))
            )
            for group in step.opt.param_groups:
                group["lr"].fill_(lr)
            step(shape.collate(plan["train_spec_rows"][rows], plan["train_owner_idx"][rows]))
            position += 1
            if position % 100 == 0 or position == total:
                values = step.stats.tolist()
                if not all(math.isfinite(x) for x in values) or not math.isfinite(step.gradient.item()):
                    raise ValueError("nonfinite head adaptation loss/gradient")
                history.append(
                    {
                        "update": position,
                        **dict(zip(step.names, values, strict=True)),
                        "gradient_norm": step.gradient.item(),
                        "lr": lr,
                    }
                )
                print(
                    f"{arm} {position}/{total} {time.monotonic() - arm_started:.1f}s {history[-1]}",
                    flush=True,
                )
                save_adaptation(
                    checkpoint,
                    binding,
                    results,
                    arm,
                    heads,
                    step.opt,
                    position,
                    history,
                    arm_seconds + time.monotonic() - arm_started,
                    (saved.get("job_seconds", 0.0) if saved else 0.0) + time.monotonic() - started,
                )
            if time.monotonic() - started >= args.session_minutes * 60:
                save_adaptation(
                    checkpoint,
                    binding,
                    results,
                    arm,
                    heads,
                    step.opt,
                    position,
                    history,
                    arm_seconds + time.monotonic() - arm_started,
                    (saved.get("job_seconds", 0.0) if saved else 0.0) + time.monotonic() - started,
                )
                return
        weights_path = args.out / f"heads_{arm}.pt"
        save_atomic({"model": heads.state_dict(), "binding": binding, "arm": arm}, weights_path)
        if time.monotonic() - started + args.eval_reserve_minutes * 60 >= args.session_minutes * 60:
            save_adaptation(
                checkpoint,
                binding,
                results,
                arm,
                heads,
                step.opt,
                position,
                history,
                arm_seconds + time.monotonic() - arm_started,
                (saved.get("job_seconds", 0.0) if saved else 0.0) + time.monotonic() - started,
            )
            return
        # Evaluation is independently resumable from the completed head weights.
        results[arm] = {
            "configuration": ARMS[arm],
            "updates": position,
            "examples_per_epoch": n,
            "training_seconds": arm_seconds + time.monotonic() - arm_started,
            "history": history,
            "cuda_graph_captured": step.graph is not None,
            "gradient_audit": history[0].get("gradient_audit") if history else None,
            "evaluation": evaluate(heads.eval(), spec, mol, plan, device),
        }
        atomic_json(args.out / f"{arm}_report.json", results[arm])
        save_adaptation(
            checkpoint,
            binding,
            results,
            arm,
            heads,
            step.opt,
            position,
            history,
            arm_seconds + time.monotonic() - arm_started,
            (saved.get("job_seconds", 0.0) if saved else 0.0) + time.monotonic() - started,
        )
        del step, heads
        torch.cuda.empty_cache()
    if args.audit_only:
        atomic_json(
            args.out / "head_budget_audit.json",
            {
                "binding": binding,
                "counts": manifest["counts"],
                "arms": timing_audit,
                "seconds": time.monotonic() - started,
                "estimated_complete_training_seconds": sum(
                    v["estimated_complete_training_seconds"] for v in timing_audit.values()
                ),
                "note": "excludes final full validation/CSLS readouts; freeze completed exposure before quality training",
            },
        )
        return
    report = {
        "scope": manifest["recipe"]["scope"],
        "manifest": manifest,
        "binding": binding,
        "complete": True,
        "total_head_job_seconds": (saved.get("job_seconds", 0.0) if saved else 0.0)
        + time.monotonic()
        - started,
        "arms": results,
        "head_architecture": "original384→512spectrum/256→512molecule projections+sharedtemperature",
        "training_claim": "complete fixed-feature head adaptation; not backbone fine-tuning or full inverse training",
    }
    atomic_json(args.out.parent / "sigreg_infonce_report.json", report)
    print(
        json.dumps(
            {
                k: {"updates": v["updates"], "training_seconds": v["training_seconds"]}
                for k, v in results.items()
            }
        ),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "extract-spec", "extract-mol", "run"])
    ap.add_argument("--out", type=Path, default=DEFAULT)
    ap.add_argument("--ckpt", type=Path, default=CKPT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--spectra-per-owner", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--session-minutes", type=float, default=11.0)
    ap.add_argument("--eval-reserve-minutes", type=float, default=2.0)
    ap.add_argument(
        "--audit-only",
        action="store_true",
        help="time full static head updates on discarded weights before exposure freeze",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not 0 < args.session_minutes <= 13 or min(args.epochs, args.batch, args.spectra_per_owner) <= 0:
        ap.error("positive counts and session_minutes<=13 required")
    if args.mode == "prepare":
        prepare(args)
    elif args.mode.startswith("extract-"):
        extract(args, args.mode.split("-")[1])
    else:
        run(args)


if __name__ == "__main__":
    main()
