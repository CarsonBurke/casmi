"""Custody and reader for signed historical, pre-truncation retrieval support.

Only fold-one input shards and physically released fit projections qualify.
The archived analog, template and label-dependent routing fields are excluded.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.eval.transfer import checked
from casmi.oof_folds import oof_fold_for_skel_or_ik14
from scripts.v34.slate_physics import digest, require
from scripts.v35 import choices

TMP = Path("data/tmp")
SOURCE = TMP / "pretrain_slates_20261211"
ROOT = TMP / "v35_retrieved_fit_20261211"
SCHEMA = "casmi.v35.retrieved-fit.v1"
PLAN = "aaa18c64b1e0dbd3c739c22eea7fa38763ba823e95fc2a54d041ac4769f756c5"
SHARDS = {
    "queries": "ed468d80477d621990b6f8d902331a61180a5cfdf47270bdd937473709457ef1",
    "slates": "52b6ffdf54a2a57db357dab5a52dea4d47fb9b1306e6d106156c18d974d94b3a",
}
OPEN = Path("data/library_open_v2/structures.parquet")
CORRECTED = TMP / "inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet"
FAR = TMP / "discovery_far_panel_20261211/frozen/fit/owners.parquet"
GUARD = TMP / "v33_augment_acquisitions_20261211/quarantine.json"
PAIR = TMP / "v33_energy_roles_20261211/fit.parquet"
PINS = {
    OPEN: "d2f5772f5af56ee992b1450f08f6d3145355da446da659790b0fb83dca5b59cc",
    CORRECTED: "9e194dab95839da17b5dd011f35d22fc2cf996489b19d719cf7b31c77e0a5ca5",
    FAR: "662dcfa751061f3bbe64f4f47ed46f999bcb988f32759f81ac22a3f883ccf215",
    GUARD: "61a05afa6246aae0b265a18095d6ccc13542f6f74a5ffba76ddc4433ea446582",
    PAIR: "1ad91f7ff24f8cc4afd88d4b4dcd3523cacb791686eada841cbcb977e67cacf0",
}
NAMES = ("s_ret", "log_p_ppm", "log_p_iso", "is_c3", "exact_mass")
KEYS = ("ik14", "metric_key", "issued_key")
ALIAS_FIELDS = ("alias_relabelled", "alias_dropped_dup", "alias_dropped_c3_db")
QUESTIONS = (
    "query_id",
    "owner_id",
    "family_id",
    "fold_id",
    "truth_key",
    "truth_ik14",
    "truth_formula",
    "truth_smiles",
    "truth_aliases",
    "regime",
    "sample_weight",
    "bag_adduct",
    "scan_ids",
    "scan_adduct",
    "spec2fp_ckpt",
    "spec2fp_step",
    *ALIAS_FIELDS,
)
SLOTS = ("query_id", "owner_id", "family_id", "fold_id", "ik14", "metric_key", "formula", "smiles", *NAMES)


def shards(kind):
    files = sorted((SOURCE / kind).glob("*-f1.parquet"))
    h = hashlib.sha256()
    hashes = {}
    for path in files:
        hashes[path.name] = digest(path)
        h.update(path.name.encode() + b"\0" + bytes.fromhex(hashes[path.name]))
    require(len(files) == 92 and h.hexdigest() == SHARDS[kind], "changed fold-one archive")
    return hashes


def far_id(owner):
    raw = hashlib.sha256(f"v33.raw.1/train-f1/{owner}".encode()).hexdigest()[:20]
    return hashlib.sha256(f"prospective-np-v1/{raw}".encode()).hexdigest()[:20]


def components():
    """Read only the physically separate V35 training-role projection."""
    p = (
        pl.read_parquet(
            checked(PAIR, PINS[PAIR]),
            columns=["pair", "formula", "component", "owner_x", "owner_y", "fold", "selected"],
        )
        .filter("selected")
        .sort("pair")
    )
    ids = p.select("owner_x", "owner_y").to_numpy().ravel()
    require(
        len(ids) == 27292
        and np.array_equal(np.bincount(p["fold"]), [0, 3591, 3266, 3274, 3515])
        and hashlib.sha256(np.ascontiguousarray(ids)).hexdigest() == choices._contract()[2],
        "changed local fit role",
    )
    pairs = p.select(truth_formula="formula", component="component").unique()
    require(
        pairs["truth_formula"].is_unique().all() and all(int(c, 16) % 5 for c in pairs["component"]),
        "invalid formula domain",
    )
    links = (
        p.select("formula", "component", "owner_x", "owner_y")
        .unpivot(index=["formula", "component"], on=["owner_x", "owner_y"], value_name="owner_id")
        .select(pl.col("owner_id").cast(pl.Int64), truth_formula="formula", component="component")
    )
    require(links["owner_id"].is_unique().all(), "nonunique local ownership")
    return links


def source():
    manifests = {k: shards(k) for k in SHARDS}
    require(manifests["queries"].keys() == manifests["slates"].keys(), "unpaired shards")
    q = pl.concat(
        [
            pl.read_parquet(SOURCE / "queries" / name, columns=QUESTIONS)
            .with_row_index("source_row")
            .with_columns(shard=pl.lit(name))
            for name in manifests["queries"]
        ]
    )
    guard = json.loads(checked(GUARD, PINS[GUARD]).read_bytes())
    excluded = set(map(int, guard["excluded"]))
    require(
        guard["plan_sha256"] == PLAN
        and guard["allow_promotion"] is False
        and len(excluded) == 121
        and len(q) == guard["n_owners"] == 6810
        and set(q["owner_id"]) > excluded
        and q["fold_id"].eq(1).all()
        and q["owner_id"].is_unique().all()
        and q["query_id"].is_unique().all()
        and q["scan_ids"].explode(empty_as_null=False).is_unique().all(),
        "invalid acquisition role",
    )
    allowed = pl.read_parquet(checked(FAR, PINS[FAR]))
    q = q.with_columns(pl.Series("molecule_id", [far_id(i) for i in q["owner_id"]]))
    q = q.join(
        allowed,
        on=["molecule_id", "truth_key", "truth_formula"],
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    require(
        len(allowed) == 4492
        and q["smiles"].is_not_null().sum() == 4492
        and q.filter(pl.col("smiles").is_not_null())["owner_id"].is_in(excluded).sum() == 0
        and q.filter(pl.col("smiles").is_not_null())
        .select((pl.col("smiles") == pl.col("truth_smiles")).all())
        .item(),
        "changed compact fit role",
    )
    pub = pl.read_parquet(checked(OPEN, PINS[OPEN]), columns=["mol_id", "key", "train_ik14s"])
    q = q.join(
        pub.with_columns(pl.col("mol_id").cast(pl.Int64)),
        left_on="owner_id",
        right_on="mol_id",
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    require(q["key"].equals(q["truth_key"]), "mismatched public key")
    q = q.join(
        components(), on=["truth_formula", "owner_id"], how="left", validate="m:1", maintain_order="left"
    )
    q = q.with_columns(
        aliases=pl.concat_list("truth_key", "truth_ik14", "truth_aliases", "train_ik14s")
        .list.drop_nulls()
        .list.unique()
        .list.sort(),
        approved=~pl.col("owner_id").is_in(excluded),
        far=pl.col("smiles").is_not_null(),
        local=pl.col("component").is_not_null(),
        skeleton=pl.col("family_id").str.starts_with("skel:"),
        plain=pl.all_horizontal(pl.col(k) == 0 for k in ALIAS_FIELDS),
    )
    require(q["aliases"].explode(empty_as_null=False).str.contains("^[A-Z]{14}$").all(), "malformed aliases")
    q = q.with_columns(admitted=pl.all_horizontal("approved", "far", "local", "skeleton", "plain"))
    require(
        all(
            oof_fold_for_skel_or_ik14(key, int(sk[5:]), 4) == 1
            for key, sk in q.filter("skeleton").select("truth_key", "family_id").iter_rows()
        ),
        "foreign skeleton",
    )
    return q, pub, manifests


def quarantine(questions, raw):
    """Check every DB row before support filtering, including other queries' masked owners."""
    masked = questions.filter(pl.col("regime") == "C3")["aliases"].explode(empty_as_null=False)
    require(raw["is_c3"].is_in([0, 1]).fill_null(False).all(), "unknown proposal type")
    collision = pl.any_horizontal(pl.col(k).is_in(masked.implode()) for k in KEYS)
    return set(raw.filter((pl.col("is_c3") == 0) & collision)["owner_id"])


def read_part(names):
    return pl.concat(
        [
            pl.read_parquet(SOURCE / "slates" / name, columns=SLOTS)
            .with_row_index("source_row")
            .with_columns(shard=pl.lit(name))
            for name in names
        ]
    )


def keyed(raw):
    # No backfill. Never compute requested molecules, or select using an answer.
    value = chem._held_keys(raw["smiles"])
    return raw.with_columns(issued_key=pl.Series(value, dtype=pl.Binary).cast(pl.String))


def census():
    q, _, manifest = source()
    print(q.select("approved", "far", "local", "skeleton", "plain", "admitted").sum(), flush=True)
    print(q.filter("admitted")["regime"].value_counts(), flush=True)
    print(q["sample_weight"].min(), q["sample_weight"].max(), flush=True)
    names = list(manifest["queries"])
    raw = read_part(names[:5])
    allowed = q.filter("admitted")
    rows = raw.filter(pl.col("owner_id").is_in(allowed["owner_id"].implode()))
    k = keyed(rows)
    print(
        "five shards",
        len(raw),
        len(k),
        k["issued_key"].ne("").sum(),
        "db",
        len(k.filter(pl.col("is_c3") == 0)),
        k.filter(pl.col("is_c3") == 0)["issued_key"].ne("").sum(),
    )
    print(k.select([pl.col(c).is_finite().sum() for c in NAMES]))
    print(
        k.select([pl.col(c).null_count() for c in (*KEYS, "formula")]),
        "owners",
        k["owner_id"].n_unique(),
        "masked",
        len(quarantine(q, k)),
        usage.process(),
    )


def edge_table(a, b):
    if isinstance(a, np.ndarray):
        take = (a != b) & (a != b"") & (b != b"")
        return pl.DataFrame(
            {
                "a": pl.Series(a[take], dtype=pl.Binary).cast(pl.String),
                "b": pl.Series(b[take], dtype=pl.Binary).cast(pl.String),
            }
        )
    return pl.DataFrame({"a": a, "b": b}).filter(
        (pl.col("a") != pl.col("b")) & (pl.col("a") != "") & (pl.col("b") != "")
    )


def catalogue():
    """Signed, public raw↔metric edges, plus blocked training-catalogue drawings."""
    home = TMP / "v33_training_slates_20261211"
    plan = json.loads(checked(home / "plan.json", PLAN).read_bytes())
    meta = json.loads(
        checked(
            home / "inputs/catalogue.json", plan["provenance"]["catalogue_exclusions_sha256"]
        ).read_bytes()
    )
    pins = meta["sha256"]
    dataset = TMP / "v33_joint_stage_20261211/dataset"

    def arr(which, name):
        root = Path("data/e2s/isomers") if which == "isomers" else dataset / "reflib_v2"
        return np.load(
            checked(root / f"{name}.npy", pins[f"{which}/{name}.npy"]), mmap_mode="r", allow_pickle=False
        )

    db = arr("isomers", "ik14")
    sparse = arr("isomers", "key_rows")
    key = arr("isomers", "key")
    edges = [
        edge_table(db[sparse], key),
        edge_table(arr("reflib", "mol_ik14"), arr("reflib", "mol_metric_key")),
    ]
    blocked = {x.decode() for x in db[meta["isomer_rows"]]}
    for tag, file in (
        ("curated_prior", "curated_prior_v2.parquet"),
        ("curated_missing", "curated_missing_structures_v2.parquet"),
    ):
        table = pl.read_parquet(checked(dataset / file, pins[tag]), columns=["ik14", "metric_key"])
        edges.append(edge_table(table["ik14"], table["metric_key"]))
        for c in table.columns:
            blocked.update(table[c].gather(meta[tag + "_rows"]).drop_nulls())
    return edges, blocked - {""}


def public_edges(pub, allowed):
    changed = pl.read_parquet(checked(CORRECTED, PINS[CORRECTED]), columns=["mol_id", "key", "metric_key"])
    require(changed["key"].equals(pub["key"].gather(changed["mol_id"])), "misaligned corpus lineage")
    linked = pub.select("mol_id", "key", "train_ik14s").explode("train_ik14s", empty_as_null=False)
    deny = pub.filter(~pl.col("mol_id").is_in(allowed))["key"]
    return [
        edge_table(linked["key"], linked["train_ik14s"]),
        edge_table(changed["key"], changed["metric_key"]),
    ], set(deny)


def expand(edges, initial):
    """Close raw keys, alternative spellings and recorded canonical keys in both directions."""
    require(all(k and len(k) == 14 for k in initial), "invalid alias root")
    seen = set(initial)
    frontier = initial
    while frontier:
        match = pl.Series(sorted(frontier), dtype=pl.String).implode()
        more = set(edges.filter(pl.col("a").is_in(match))["b"])
        more.update(edges.filter(pl.col("b").is_in(match))["a"])
        frontier = more - seen
        seen.update(frontier)
    return seen


def top128(raw):
    """Exact legacy admission before any supervision, never injecting an answer."""
    from scripts.v33.build_joint_bags_from_slates import select_topk_candidates

    slim = raw.select("query_id", "metric_key", "s_ret", "is_c3", "formula").with_row_index("row")
    chosen = select_topk_candidates(slim, top_k=128)
    out = np.zeros(len(raw), dtype=bool)
    out[chosen["row"].to_numpy()] = True
    return out


def accounting(q, raw):
    """Left join. Empty lists and misses count on the same question denominator."""
    keys = q.select("query_id", "owner_id", "truth_key")
    rows = raw.join(keys, on=["query_id", "owner_id"], how="left", validate="m:1", maintain_order="left")
    require(not rows["truth_key"].null_count(), "unbound proposal")
    hit = pl.col("metric_key") == pl.col("truth_key")
    counts = rows.group_by("owner_id").agg(
        full_width=pl.len().cast(pl.Int64),
        full_present=hit.any(),
        k128_present=(hit & pl.col("top128")).any(),
        generated=pl.col("is_c3").sum(),
    )
    return q.join(counts, on="owner_id", how="left", validate="1:1", maintain_order="left").with_columns(
        pl.col("full_width", "generated").fill_null(0),
        pl.col("full_present", "k128_present").fill_null(False),
    )


def summarize(q):
    n = len(q)
    stats = dict(
        questions=n,
        slots=int(q["full_width"].sum()),
        empty=int((q["full_width"] == 0).sum()),
        generated=int(q["generated"].sum()),
    )
    w = q["sample_weight"].to_numpy()
    require(np.isfinite(w).all() and (w > 0).all(), "invalid archived weights")
    for k in ("full", "k128"):
        present = q[k + "_present"].to_numpy()
        stats[k] = dict(
            present=int(present.sum()),
            absent=int(n - present.sum()),
            reach=float(present.mean()) if n else None,
            weighted=float(np.average(present, weights=w)) if n else None,
        )
    return stats


def extract(q, manifest):
    """Release nothing from unqualified questions. Count historical support before filtering."""
    names = list(manifest["slates"])
    pieces = []
    accounting_rows = []
    for i in range(0, len(names), 8):
        files = names[i : i + 8]
        group = q.filter(pl.col("shard").is_in(files))
        raw = read_part(files)
        require(
            raw["fold_id"].eq(1).all()
            and not raw["is_c3"].null_count()
            and raw["is_c3"].is_in([0, 1]).all()
            and raw.select("query_id", "owner_id", "family_id", "shard")
            .unique()
            .join(group, on=["query_id", "owner_id", "family_id", "shard"], how="anti")
            .is_empty(),
            "unbound source rows",
        )
        raw = raw.with_columns(pl.Series("top128", top128(raw)))
        accounting_rows.append(accounting(group, raw))
        keep = raw.filter(pl.col("owner_id").is_in(group.filter("admitted")["owner_id"].implode()))
        if len(keep):
            pieces.append(keyed(keep).drop("smiles", "family_id", "fold_id", "top128"))
    return pl.concat(accounting_rows), pl.concat(pieces)


def release_questions(q, raw, masked):
    """Reject entire exposed questions, even when the exposing row would later disappear."""
    hidden = q.filter(pl.col("regime") == "C3")["aliases"].explode(empty_as_null=False)
    blocked = quarantine(q, raw)
    db = raw.filter(pl.col("is_c3") == 0)
    collision = pl.any_horizontal(pl.col(k).is_in(masked) for k in KEYS)
    blocked.update(db.filter(collision)["owner_id"])
    require(set(hidden) <= masked, "incomplete masked identity closure")
    # A historical alias is not an independently verified answer.
    spelling = raw.join(
        q.select("owner_id", "truth_key", "aliases"), on="owner_id", how="left", validate="m:1"
    )
    ambiguous = pl.any_horizontal(pl.col("aliases").list.contains(pl.col(k)) for k in KEYS) & (
        (pl.col("metric_key") != pl.col("truth_key"))
        | (
            pl.col("issued_key").is_not_null()
            & (pl.col("issued_key") != "")
            & (pl.col("issued_key") != pl.col("truth_key"))
        )
    )
    alias = set(spelling.filter(ambiguous)["owner_id"])
    keep = q.filter(pl.col("admitted") & ~pl.col("owner_id").is_in(blocked | alias))
    return keep, dict(masked_db_owner=len(blocked), alias_owner=len(alias), union=len(blocked | alias))


def certify(raw, denied, formulas):
    """The same global whitelist applies to every query. There is no target-dependent override."""
    named = pl.all_horizontal(pl.col(k).str.contains("^[A-Z]{14}$").fill_null(False) for k in KEYS)
    ok = named & (pl.col("issued_key") == pl.col("metric_key"))
    domain = pl.col("formula").is_in(formulas).fill_null(False)
    overlap = pl.any_horizontal(pl.col(k).is_in(denied) for k in KEYS)
    finite = pl.all_horizontal(pl.col(k).is_finite().fill_null(False) for k in NAMES)
    audit = raw.select(
        db=(pl.col("is_c3") == 0).sum(),
        generated=pl.col("is_c3").sum(),
        no_canonical=(~named).sum(),
        db_no_canonical=((~named) & (pl.col("is_c3") == 0)).sum(),
        wrong_key=(named & ~ok).sum(),
        outside_formula=(~domain).sum(),
        forbidden=overlap.sum(),
        nonfinite=(~finite).sum(),
    ).row(0, named=True)
    kept = raw.filter(ok & domain & (~overlap) & finite)
    # Alias deduplication uses observed retrieval, then label-independent drawing keys.
    kept = kept.sort(
        ["query_id", "s_ret", "issued_key", "ik14", "shard", "source_row"],
        descending=[False, True, False, False, False, False],
    ).unique(["query_id", "issued_key"], keep="first", maintain_order=True)
    return kept.with_columns(pl.Series("top128", top128(kept))), audit


def contacts(questions, rows):
    """Foreign identity or formula as a candidate is an embargo on that training query."""
    links = []
    for source, dest in [(k, "aliases") for k in KEYS] + [("formula", "truth_formula")]:
        left = rows.select("owner_id", pl.col(source).alias("key")).unique()
        right = questions.select(peer="owner_id", key=dest)
        if dest == "aliases":
            right = right.explode("key", empty_as_null=False)
        links.append(left.join(right, on="key", how="inner").select("owner_id", "peer"))
    hits = (
        pl.concat(links)
        .filter(pl.col("owner_id") != pl.col("peer"))
        .group_by("owner_id")
        .agg(foreign_owner_ids=pl.col("peer").unique().sort())
    )
    return questions.join(hits, on="owner_id", how="left", maintain_order="left").with_columns(
        pl.col("foreign_owner_ids").fill_null([])
    )


def ragged(questions, raw):
    ordered = questions.with_row_index("_q")
    rows = raw.join(ordered.select("owner_id", "_q", "truth_key"), on="owner_id", how="left", validate="m:1")
    require(not rows["_q"].null_count(), "unbound candidate")
    rows = rows.with_columns(_salt=pl.col("issued_key").hash(seed=332901)).sort("_q", "_salt", "issued_key")
    qidx = rows["_q"].to_numpy()
    off = np.r_[0, np.bincount(qidx, minlength=len(questions)).cumsum()].astype(np.int64)
    hit = np.flatnonzero((rows["issued_key"] == rows["truth_key"]).to_numpy())
    y = np.full(len(questions), -1, dtype=np.int64)
    require(len(np.unique(qidx[hit])) == len(hit), "duplicate released answer")
    y[qidx[hit]] = hit - off[qidx[hit]]
    return rows.drop("_q", "_salt", "truth_key"), off, y


CUSTODY = (
    "query_id",
    "owner_id",
    "fold_id",
    "family_id",
    "component",
    "aliases",
    "truth_key",
    "truth_formula",
    "regime",
    "sample_weight",
    "scan_ids",
    "scan_adduct",
    "bag_adduct",
    "source_row",
    "shard",
    "full_present",
    "full_width",
    "k128_present",
    "generated",
)
FILES = ("questions.parquet", "candidates.parquet", "start.npy", "target.npy")


def reader(questions, rows, start, target):
    q = questions
    require(
        len(start) == len(q) + 1
        and len(target) == len(q)
        and start[0] == 0
        and start[-1] == len(rows)
        and start.dtype == target.dtype == np.int64
        and (np.diff(start) >= 0).all()
        and ((target >= -1) & (target < np.diff(start))).all(),
        "unsupported choices",
    )
    width = q["full_width"].to_numpy()
    present = q["full_present"].to_numpy()
    require(
        (width >= np.diff(start)).all()
        and (~(target >= 0) | present).all()
        and ((width != np.diff(start)) | ((target >= 0) == present)).all(),
        "historical support conflict",
    )
    x = rows.select(NAMES).to_numpy(order="c").astype(np.float32)
    top = rows["top128"].to_numpy()
    require(
        np.isfinite(x).all()
        and top.dtype == bool
        and q["fold_id"].eq(1).all()
        and rows["issued_key"].equals(rows["metric_key"])
        and rows["owner_id"].to_list() == np.repeat(q["owner_id"].to_numpy(), np.diff(start)).tolist(),
        "invalid slot layout",
    )
    actual = np.flatnonzero(
        rows["issued_key"].to_numpy() == np.repeat(q["truth_key"].to_numpy(), np.diff(start))
    )
    require(np.array_equal(actual, (start[:-1] + target)[target >= 0]), "unsupported target")
    keep = np.r_[0, top.cumsum()]
    require(np.array_equal(np.diff(keep[start]), np.minimum(np.diff(start), 128)), "incorrect admission")
    return dict(
        start=start,
        target=target,
        full_width=width,
        full_present=present,
        top128=top,
        questions=q,
        keys=rows.select(*KEYS, "formula", "shard", "source_row"),
        x=x,
        names=NAMES,
        sample_weight=q["sample_weight"].to_numpy().astype(float),
    )


def load(sha, root=ROOT):
    """Read only frozen fit artefacts. Only x goes into a model. Other fields govern custody and grading."""
    meta = json.loads(checked(root / "receipt.json", sha).read_bytes())
    require(
        meta["schema"] == SCHEMA
        and meta["training_role"] == "fit"
        and meta["allow_promotion"] is False
        and meta["shards"] == SHARDS
        and meta["plan"] == PLAN
        and meta["pins"] == {str(k): v for k, v in PINS.items()}
        and tuple(meta["names"]) == NAMES
        and set(meta["files"]) == set(FILES),
        "unregistered role or feature set",
    )
    q, rows, start, target = (checked(root / name, meta["files"][name]) for name in FILES)
    return reader(
        pl.read_parquet(q),
        pl.read_parquet(rows),
        np.load(start, allow_pickle=False),
        np.load(target, allow_pickle=False),
    )


def build():
    from scripts.v35 import retrieved_difficulty

    if ROOT.exists():
        raise FileExistsError(ROOT)
    q, pub, manifest = source()
    print(
        "sources",
        q.select("approved", "far", "local", "skeleton", "plain", "admitted").sum().row(0, named=True),
        usage.process(),
        flush=True,
    )
    require(q["admitted"].any(), "no licensed training questions")
    edges, mask = catalogue()
    public, deny = public_edges(pub, set(q.filter("admitted")["owner_id"]))
    edges = pl.concat(edges + public)
    del pub, public
    print("authorized public links", len(edges), usage.process(), flush=True)
    q, raw = extract(q, manifest)
    print("historical", summarize(q), len(raw), usage.process(), flush=True)
    aliases = pl.concat(
        [
            edges,
            edge_table(raw["ik14"], raw["metric_key"]),
            edge_table(raw["metric_key"], raw["issued_key"]),
        ]
    ).unique()
    del edges
    identity = expand(aliases, deny)
    c3 = expand(
        aliases, mask | set(q.filter(pl.col("regime") == "C3")["aliases"].explode(empty_as_null=False))
    )
    del aliases
    # Any identity shared with a non-fit public record vetoes the whole query.
    blocked_owner = set(
        q.select("owner_id", "aliases")
        .explode("aliases", empty_as_null=False)
        .filter(pl.col("aliases").is_in(identity))["owner_id"]
    )
    chosen, failures = release_questions(q, raw, c3)
    chosen = chosen.filter(~pl.col("owner_id").is_in(blocked_owner)).sort("query_id")
    raw = raw.filter(pl.col("owner_id").is_in(chosen["owner_id"].implode()))
    require(len(raw) == chosen["full_width"].sum(), "missing source slots")
    print("eligible", summarize(chosen), failures, usage.process(), flush=True)
    domain = set(q.filter("local")["truth_formula"])
    kept, audit = certify(raw, identity, domain)
    require(len(kept) > 0, "no certified retrieval support")
    new = accounting(chosen.drop("full_width", "full_present", "generated", "k128_present"), kept)
    original = chosen.select(CUSTODY)
    questions = contacts(original, kept)
    rows, start, y = ragged(questions, kept)
    require(
        rows["formula"].is_in(domain).all() and all(not rows[k].is_in(identity).any() for k in KEYS),
        "unapproved rival",
    )
    complete = np.diff(start) == chosen["full_width"].to_numpy()
    lost = chosen["full_present"].to_numpy() & (y < 0)
    require(np.array_equal(y >= 0, new["full_present"].to_numpy()), "certification support drift")
    traces = {
        key: summarize(frame)
        for key, frame in (
            ("all", q),
            ("acquisition", q.filter("approved")),
            ("far", q.filter("far")),
            ("guards", q.filter("admitted")),
            ("before", chosen),
            ("released", new),
            ("complete", new.filter(complete)),
        )
    }
    groups = {
        kind: dict(
            before=summarize(chosen.filter(pl.col("regime") == kind)),
            after=summarize(new.filter(pl.col("regime") == kind)),
        )
        for kind in sorted(set(chosen["regime"]))
    }
    stats = dict(
        masked=failures,
        shared_public_owner=len(set(q.filter("admitted")["owner_id"]) & blocked_owner),
        domain=len(domain),
        alias_veto=len(identity),
        unknown_and_denied=audit,
        removed_hit=int(lost.sum()),
        partial=int((~complete).sum()),
        unresolved_db_owners=raw.filter((pl.col("is_c3") == 0) & (pl.col("issued_key") == ""))[
            "owner_id"
        ].n_unique(),
        multi_scan=int((chosen["scan_ids"].list.len() > 1).sum()),
        scans=int(chosen["scan_ids"].list.len().sum()),
        source_queries=len(q),
        checkpoints=q.select("spec2fp_ckpt", "spec2fp_step").unique().to_dicts(),
    )
    print("release", traces["released"], stats, usage.process(), flush=True)
    receipt = dict(
        schema=SCHEMA,
        training_role="fit",
        allow_promotion=False,
        plan=PLAN,
        shards=SHARDS,
        files_by_part=manifest,
        pins={str(k): v for k, v in PINS.items()},
        code=digest(Path(__file__)),
        names=NAMES,
        scoring="historical retrieved inputs only",
        units=["legacy Spec2FP score", "bag mass log score", "bag isotope log score", "generated flag", "Da"],
        certification="Cached canonical and emitted agreement. Nonfit open public alias and corrected corpus veto. Global formula in signed fold one and uniform fit.",
        ambiguity=retrieved_difficulty.unavailable(
            "No per-acquisition FoldA raw likelihood. Archived retrieval and mass terms have different semantics."
        ),
        traces=traces,
        by_regime=groups,
        stats=stats,
    )
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        questions.write_parquet(stage / FILES[0])
        rows.write_parquet(stage / FILES[1])
        np.save(stage / FILES[2], start)
        np.save(stage / FILES[3], y)
        receipt["files"] = {name: digest(stage / name) for name in FILES}
        receipt["usage"] = usage.process()
        path = stage / "receipt.json"
        path.write_text(json.dumps(receipt, allow_nan=False, indent=2) + "\n")
        sha = digest(path)
        load(sha, stage)
        stage.rename(ROOT)
        print("signed", sha, usage.process(), flush=True)


if __name__ == "__main__":
    build()
