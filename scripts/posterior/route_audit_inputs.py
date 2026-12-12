"""Judge-only reconstruction of documented IsoRefine eligibility and copy intersections.

This is deliberately separate from model fitting, candidate generation and inference.
The original pair arrays are no longer retained. A pool intersection gives possible
exposure. The SpecUni 10x census is a same-source reconstruction, not a sample log.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import chem
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.discovery.prepare_blind import RAW, RAW_SHA, REF, REF_PINS, REF_SHA, outside_copies, read
from scripts.posterior import prepare as prep
from scripts.posterior.protocol import verify_inputs
from scripts.posterior.quarantine import training_order
from scripts.posterior.repair import ROOT, checked_owners
from scripts.v33.masked_policy import opaque

ISO = Path("runs/isorefine/v11_distill_real_ls0")
INIT = Path("runs/isorefine/v11_distill_ls0")
V4 = Path("runs/specgen/v4_analog_maxrl")
TRUNK = Path("runs/specuni/data10x_v1_c1rag/ema_stage2b.pt")
WPACK = Path("data/tmp/writer_analog_20261124/wpack2_p128_guarded")
DISTILL = Path("data/cache/distill_coconut_lotus_fwd5_v4clean")
DONOR = Path("data/cache/specgen_v4_donor_store_v4clean")
SPECUNI = Path("data/cache/specuni_tanimoto_hard_v4_k24")
PAIRS = Path("data/tmp/distill_20261203/isomer_pairs")
PINS = {
    "runs/isorefine/v11_distill_real_ls0/best.pt": "e81a1332357ec20efe85d7c70ccb4f858cefab44d0857f4b3c37ec3dc973b624",
    "runs/isorefine/v11_distill_real_ls0/v4_clean_filter.npz": "1ad0029d6cbdbf642be237c7405adb9a75c80fec97b5b1f061e53d6b722bf38d",
    "runs/isorefine/v11_distill_real_ls0/v4_clean_audit.json": "17f51e04cc7df87f1bd0279fff325d2d2b2d0444e2156983d44e2d122f55fd7b",
    "runs/isorefine/v11_distill_real_ls0/train_summary.json": "0c1405bde7358918a93661c087742d16c139eb1a4324d8d3001b789bb063a65f",
    "runs/isorefine/v11_distill_ls0/best.pt": "244ec6f61b722fcffc4b3546667362521070cab0d48877a334330b33f6430a5e",
    "runs/isorefine/v11_distill_ls0/train_summary.json": "5dee386ed5118ec80cffa3e0d931ac76d7b903c92a73cc4ae13124cacef2bf1b",
    "runs/specgen/v4_analog_maxrl/manifest.json": "7643c0cef0326ef027d0f8bb502481340b5fb1b10d96363d85433a591216e00f",
    "runs/specgen/v4_analog_maxrl/best.pt": "c0a0fe481784cffdf590e11892d0fdbc28f001b09a2406175d857b8e26f4aed5",
    "runs/specuni/data10x_v1_c1rag/ema_stage2b.pt": "1dbe2e2ad4d193c210ae078ec6be111957cc12be9dc155b705df9fac60d40381",
    "data/tmp/writer_analog_20261124/wpack2_p128_guarded/molecules.parquet": "be4d0c12e5cba93f3a6bd68bc6a7d413844e3a9f979df506758038f838e653cf",
    "data/tmp/writer_analog_20261124/wpack2_p128_guarded/spectra.parquet": "a18bf04b0770e562317480c4f08c7bc56ebeb9ab37381b137589e64090f4715c",
    "data/corpus/structures.parquet": "487733202f37cf89ad7abd87a7c412099667f231774ea04e5d59abd653775aab",
    "data/cache/specgen_v4_donor_store_v4clean/donor_keys.parquet": "7150a8c5655e132ff0a05165663eb3ea287eeefe3dd18e8ef4c402bf66f263cb",
    "data/cache/specgen_v4_donor_store_v4clean/train_wpack_to_se.npy": "e9030c1e23f665385f8412c60507998809434bb1035c7b251949520c7f73ea1e",
    "data/cache/specgen_v4_donor_store_v4clean/meta.json": "01ea03bd7e666b9baa66d63428fdc7fee60c51c4a91b7fa0a681056dfe7232c5",
    "data/cache/specuni_tanimoto_hard_v4_k24/owner_mol_id.npy": "56f28119c6cf4e55ff1ac6b0f0fd002087077267319c4b3aa983132e617b15a6",
    "data/cache/specuni_tanimoto_hard_v4_k24/meta.json": "3c6d939eb722edfc1eed55bc1f2a76c2b73387cf80b771fe4f8c7507f504487d",
    "data/cache/distill_coconut_lotus_fwd5_v4clean/meta.parquet": "00a458e6b5dd45370370a02ee004f348113b92c6343782ad0bee2da7ab85ea49",
    "data/tmp/distill_20261203/isomer_pairs/build_report.json": "29120ef1720baab7d5d48b3ea00aebf132cd6db31f1403f8442e4819102bf394",
    "data/tmp/v32_full_run_20261211/run_v32_full_pack_and_audit_v2.py": "fdc5a8af529bf695241cb031364985e869bb257bab6b89069d7adeac6469d820",
    "data/tmp/v32_full_run_20261211/run_p2_gpu_pack_lean.py": "a3ec5c5e6a43af485b3914990a4372a25ba9ae7c04a9c2d6098f1b192cffff0b",
    "data/tmp/v33_joint_stage_20261211/dataset/reflib_v2/build.json": "da7c7045a8e3c16e761dd71e4e40323cc93bfcd94784cda1bba276f9443a2d2f",
    "data/corpus/spectra_store/meta.parquet": "c3c4efe11b37fd783266cbc938a57c30d4c829d1bd8497a46c7d2c20e17f6790",
    "src/casmi/models/retrieval/reflib_v2.py": "be7e1ca11b88069b8f9962f3a40d4944a1e7197593cc4a83bc1dd9e5b8d4f4fb",
    "scripts/discovery/prepare/prepare_blind.py": "e1752dffe1a9747f74e60d99578c6e8d11146d49118e8e4e6482932c22fdbe44",
    "scripts/writer/train_isorefine_v1.py": "dc72a879bd5c103e80326b1769695f95ccbdddd4eae741c6907f0ee08d0f13cd",
    "src/casmi/models/writer/isorefine.py": "7bd73529079fc0cedaeea5fafb725e0c29a6a71b4e8185c47d1b2360e8ea2ab9",
    "src/casmi/models/c3gen/isorefine_serve.py": "71ca4b47467d132dcc0c7e48ea38031bdac2d80a59d76d56ed4c371301d258f3",
    "src/casmi/models/writer/specgen.py": "70902dc3a33581bb6635d882223edf191b0e5080bafce5553abcc93670b0412b",
}


def checkpoint_chain():
    import torch

    chain = {}
    for folder, init in ((ISO, INIT), (INIT, V4)):
        state = torch.load(folder / "best.pt", mmap=True, weights_only=True, map_location="cpu")
        train = json.loads((folder / "train_summary.json").read_bytes())
        require(
            state["init_ckpt"].endswith(str(init / "best.pt"))
            and state["specuni_ckpt"].endswith(str(TRUNK))
            and state["mode"] == train["mode"]
            and state["metrics"]["med_nll_real_seed"] == train["best_med_nll_real_seed"],
            "changed decoder provenance",
        )
        chain[str(folder)] = dict(init=str(init), step=state["step"], mode=state["mode"])
    manifest = json.loads((V4 / "manifest.json").read_bytes())
    require(
        manifest["sha256"] == PINS[str(V4 / "best.pt")]
        and manifest["donor_store"] == str(DONOR)
        and manifest["specuni_trunk_ckpt"] == str(TRUNK),
        "different SpecGen ancestry",
    )
    build = json.loads((PAIRS / "build_report.json").read_bytes())
    return dict(
        chain=chain,
        specuni=str(TRUNK),
        synthetic_source=build["distill"]["n_mols"],
        original_pair_stores={k: (PAIRS / k).is_dir() for k in ("real_pairs", "distill_pairs")},
        route_caches={
            s: (Path("data/tmp") / prep.RUN / f"_tmp_p2_{s}/isorefine.pt").is_file()
            for s in (prep.TRAIN, prep.TEST)
        },
        historical_selection="Legacy z_np model selection recorded, membership not opened.",
    )


def panel_rows():
    _, receipt = verify_inputs(ROOT)
    plan = checked_owners(ROOT, receipt)
    source = Path("data/tmp")
    for name, sha in prep.INPUTS.items():
        checked(source / name, sha)
    train, _ = training_order(source, ROOT)
    require(
        hashlib.sha256(json.dumps(train).encode()).hexdigest() == plan["uids_sha256"], "unbound train IDs"
    )
    ordered = pl.DataFrame({"uid": [u for i, u in enumerate(train) if i not in plan["dropped"]]})
    extra = pl.read_parquet(
        source / prep.EXTRA,
        columns=["eval_uid", "mol_id", "truth_key", "truth_ik14", "smiles", "is_c3_query"],
    )
    train = ordered.join(
        extra, left_on="uid", right_on="eval_uid", how="left", validate="1:1", maintain_order="left"
    )
    require(
        train.height == plan["n_train"] and train["truth_key"].null_count() == 0, "wrong train population"
    )
    meta = json.loads((source / prep.SPLIT / prep.TRAIN / "panel_meta.json").read_bytes())
    train = train.with_columns(masked_c3=pl.Series([meta["uid_is_c3_query"][u] for u in train["uid"]]))
    dev = pl.read_parquet(
        source / prep.PANEL,
        columns=["uid", "key", "truth_key", "truth_ik14", "smiles", "masked_c3", "v13_cls"],
    ).sort("uid")
    dev = dev.with_columns(mol_id=pl.col("uid").str.extract(r"^w1:(\d+)(?::c3)?$", 1).cast(pl.Int64))
    require(
        dev.height == 1012 and dev["masked_c3"].sum() == 238 and dev["mol_id"].null_count() == 0,
        "wrong development population",
    )
    return train, dev


def alias_graph(*edges):
    """Build undirected raw-to-canonical aliases, retaining conflicts."""
    adj = defaultdict(set)
    for a, b in edges:
        require(len(a) == len(b), "unaligned alias data")
        rows = pl.DataFrame({"a": a, "b": b})
        changed = rows.filter(
            (pl.col("a") != pl.col("b")) & (pl.col("a") != "") & (pl.col("b") != "")
        ).unique()
        for u, v in changed.iter_rows():
            require(len(u) == len(v) == 14, "invalid source key")
            adj[u].add(v)
            adj[v].add(u)
    return adj


def expand(graph, seeds):
    reached = set(seeds)
    queue = list(reached)
    while queue:
        for key in graph.get(queue.pop(), ()):
            if key not in reached:
                reached.add(key)
                queue.append(key)
    return reached


def eligible(train, dev, real, pack):
    """Target and donor supersets. No query features or fitted scores."""
    corpus = pl.read_parquet("data/corpus/structures.parquet", columns=["mol_id", "key", "train_ik14s"])
    lookup = dict(corpus.select("mol_id", "key").iter_rows())
    require([lookup[i] for i in pack["mol_id"]] == pack["key"].to_list(), "different writer pack indexing")
    aliases = corpus.select("key", "train_ik14s").explode("train_ik14s", empty_as_null=False)
    ref = [
        pl.Series(np.load(checked(REF / f"{k}.npy", REF_PINS[k])), dtype=pl.Binary).cast(pl.String)
        for k in ("mol_ik14", "mol_metric_key")
    ]
    distill = pl.read_parquet(DISTILL / "meta.parquet", columns=["ik14", "smiles"])
    require(distill.height == 406094, "unexpected synthetic census")
    targets = pl.concat([train["smiles"], dev["smiles"]]).unique()
    matched = chem.keys_sharing(distill["smiles"], targets, workers=3)
    canonical = pl.Series(matched, dtype=pl.Binary).cast(pl.String)
    graph = alias_graph(
        (aliases["key"], aliases["train_ik14s"]),
        tuple(ref),
        (distill["ik14"], canonical),
        (dev["truth_key"], dev["truth_ik14"]),
        (dev["truth_key"], dev["key"]),
        (train["truth_key"], train["truth_ik14"]),
    )
    owners = read(SPECUNI, "owner_mol_id")
    lookup_meta = json.loads((SPECUNI / "meta.json").read_bytes())
    require(
        len(owners) == lookup_meta["n_owners"] == 235183 and lookup_meta["n_blocked_keys"] == 77019,
        "different SpecUni source",
    )
    donor = pl.read_parquet(DONOR / "donor_keys.parquet", columns=["key"])["key"]
    mapped = read(DONOR, "train_wpack_to_se")
    require(
        len(donor) == 379638 and np.array_equal(np.flatnonzero(mapped >= 0), real),
        "different SpecGen owner filter",
    )
    keys = {
        "real": set(pack["key"].gather(real)),
        "synthetic": set(distill["ik14"]) | (set(canonical) - {""}),
        "trunk_proxy": {lookup[i] for i in owners},
        "donor_inventory": set(donor),
    }
    keys["direct"] = keys["real"] | keys["synthetic"]
    keys["broad"] = keys["direct"] | keys["trunk_proxy"] | keys["donor_inventory"]

    def mask(rows):
        identities = [
            expand(graph, [k, ik, lookup[mid]])
            for k, ik, mid in rows.select("truth_key", "truth_ik14", "mol_id").iter_rows()
        ]
        result = {
            name: np.array([not pool.isdisjoint(ids) for ids in identities]) for name, pool in keys.items()
        }
        result["identity_only"] = np.array([key in keys["direct"] for key in rows["truth_key"]])
        return result

    fit = mask(train)
    validation = mask(dev)
    return dict(
        train={
            key: dict(all=int(p.sum()), masked=int(p[train["masked_c3"].to_numpy()].sum()))
            for key, p in fit.items()
        },
        n_train=train.height,
        n_masked_train=int(train["masked_c3"].sum()),
        n_development=dev.height,
        sources={k: len(v) for k, v in keys.items()},
        alias_nodes=len(graph),
        identities={key: dev.filter(pl.Series(v))["uid"].to_list() for key, v in validation.items()},
    )


def copy_intersections(dev, pack, scan_ids, owner_idx):
    """Use the shared copy predicate and raw 845 release on the actual saved row filter."""
    from casmi.retrieval.reflib_v2 import COPY_PREC, Reflib, is_query_copy_mask, prepare
    from casmi.v32.input import load_test_bags
    from casmi.v32.retrieval import bag_to_reflib_scans

    sign = json.loads(checked(RAW / "references.json", REF_SHA).read_bytes())
    raw = load_test_bags(checked(RAW / "test.parquet", RAW_SHA))
    exact = dev.filter(pl.col("masked_c3") | (pl.col("v13_cls") != "C3"))
    uids = {opaque(uid): uid for uid in exact["uid"]}
    require(
        len(uids) == 845 and sorted(uids) == sign["roster"] == [q.molecule_id for q in raw],
        "different raw queries",
    )
    orig = np.load(checked(REF / "spec_orig_row.npy", REF_PINS["spec_orig_row"]))
    blocked = np.array(sign["global_rows"], dtype=np.int64)
    global_hits = blocked[np.isin(orig[blocked], scan_ids)]
    extra = np.setdiff1d(scan_ids, orig)
    outside = outside_copies(extra, scan_ids, pack["mol_id"].to_numpy()[owner_idx])
    library = SimpleNamespace(
        **{k: read(REF, k) for k in ("precursor_mz", "is_neg", "peak_off", "peak_mz", "peak_in")}
    )
    corpus = Path("data/corpus/spectra_store")
    meta = pl.read_parquet(corpus / "meta.parquet", columns=["precursor_mz", "mode"])
    ext = SimpleNamespace(
        precursor_mz=meta["precursor_mz"].to_numpy(),
        is_neg=(meta["mode"] == "negative").to_numpy(),
        peak_off=read(corpus, "peak_off"),
        peak_mz=read(corpus, "mz"),
        peak_in=read(corpus, "intensity"),
    )
    scans = [bag_to_reflib_scans(q) for q in raw]
    query = prepare([s for group in scans for s in group])
    owner = np.repeat([uids[q.molecule_id] for q in raw], [len(g) for g in scans])
    require(len(owner) == len(query.pmz) == 2053, "changed acquisition population")
    matches = []
    for source, bank, ids in (("reference", library, global_hits), ("outside", ext, outside)):
        bank._sims = Reflib._sims.__get__(bank)
        for i in range(len(query.pmz)):
            rows = ids[is_query_copy_mask(bank, query, ids, scan_idx=i)]
            if not len(rows):
                continue
            full, frag, n = bank._sims(query, np.full(len(rows), i), rows)
            for j, row in enumerate(rows):
                matches.append(
                    dict(
                        uid=str(owner[i]),
                        bank=source,
                        direct=bool(abs(bank.precursor_mz[row] - query.pmz[i]) <= COPY_PREC),
                        full=float(full[j]),
                        frag=float(frag[j]),
                        matched=int(n[j]),
                    )
                )
    return dict(
        registered_queries=len(raw),
        scans=len(scan_ids),
        global_intersections=len(global_hits),
        outside_checked=len(extra),
        outside_hits=len(outside),
        matches=matches,
    )


def run():
    for k, v in PINS.items():
        checked(Path(k), v)
    lineage = checkpoint_chain()
    train, dev = panel_rows()
    pack = pl.read_parquet(WPACK / "molecules.parquet", columns=["key", "mol_id"])
    spectra = pl.read_parquet(WPACK / "spectra.parquet", columns=["spec_id", "mol"])
    with np.load(ISO / "v4_clean_filter.npz", allow_pickle=False) as z:
        real, rows, off = z["mols"], z["rows"], z["off"]
    require(
        len(real) == 237795
        and len(rows) == 1557350
        and np.array_equal(spectra["mol"].to_numpy()[rows], np.repeat(real, np.diff(off))),
        "changed owner or scan indices",
    )
    owners = eligible(train, dev, real, pack)
    copies = copy_intersections(
        dev, pack, spectra["spec_id"].to_numpy()[rows], spectra["mol"].to_numpy()[rows]
    )
    return dict(
        lineage=lineage,
        owners=owners,
        copies=copies,
        files=PINS,
        source_sha256=prep.digest(Path(__file__)),
        usage=process(),
        allow_promotion=False,
    )


if __name__ == "__main__":
    out = run()
    with (ROOT / "route_owners.json").open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(out["lineage"], out["usage"])
    print(out["owners"]["train"], {k: len(v) for k, v in out["owners"]["identities"].items()})
    print("copy pairs", len(out["copies"]["matches"]))
