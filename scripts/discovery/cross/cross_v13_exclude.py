"""Withhold measured donors before ranking. Keep independent catalogue and edit offers."""

import argparse
import json
from unittest.mock import patch

import polars as pl

from casmi import usage

from ..v13.v13_domain_data import check, publish, sha
from .cross_v13_source import ROOT

MASKED = ROOT / "masked"
KEYS = ["qid", "ik14"]
DRAW = [*KEYS, "smiles", "formula"]
MEMBER = pl.any_horizontal("in_pubchem", "in_coconut", "in_lotus")


def read(root, name, field="pool"):
    file = root / f"{name}.parquet"
    certificate = file.with_suffix(".json")
    return pl.read_parquet(check(file, json.loads(certificate.read_text())[field]))


def clear(pool, excluded):
    """The exclusion roster is closed under shared train IKs. No surviving donor can take the same alias."""
    removal = excluded.select("qid", "lib_mol_id").unique().with_columns(veto=pl.lit(True))
    flagged = pool.join(
        removal, on=["qid", "lib_mol_id"], how="left", maintain_order="left", validate="m:1"
    ).with_columns(pl.col("veto").fill_null(False))
    drop = pl.col("veto") & ~MEMBER & ~pl.col("generated")
    redraw = flagged.filter(pl.col("veto") & ~MEMBER & pl.col("generated")).select(DRAW)
    kept = (
        flagged.filter(~drop)
        .with_columns(
            in_library=pl.col("in_library") & ~pl.col("veto"),
            lib_mol_id=pl.when(~pl.col("veto")).then("lib_mol_id"),
        )
        .drop("veto")
    )
    assert kept["lib_mol_id"].is_not_null().equals(kept["in_library"])
    return kept, redraw


def restore_generated(block, redraw):
    """A generated nonmember could have been suppressed by a library-only drawing of the same key."""
    if not len(redraw):
        return block
    from casmi.eval.pool import generated_structures
    from casmi.generate import pipeline

    from .cross_v13_pool import tables

    _, masses = tables()
    keep = pl.col("qid").is_in(redraw["qid"].unique().implode())
    seeds = pl.scan_parquet(ROOT / "seeds.parquet").filter(keep).collect()
    with patch.object(pipeline, "find_seeds", return_value=seeds):
        gen = generated_structures(pipeline.generate(masses.filter(keep), 10, 4))
    replace = gen.join(redraw.select(KEYS), on=KEYS, how="semi").select(*DRAW, "mono")
    assert len(replace) == len(redraw)
    return block.update(replace, on=KEYS, maintain_order="left")


def differential(block, kind, start, scope, ref, **extras):
    """Bind immutable old prices only to the same literal molecule and measurement."""
    from . import cross_v13_pool as original

    name = f"{kind}-{start:03d}"
    old = read(ROOT, name)
    values = read(ROOT, "inverse-" + name, "features")
    assert old.select(KEYS).equals(values.select(KEYS))
    priced = old.select(DRAW).hstack(values.drop(KEYS))
    same = priced.join(block.select(DRAW), on=DRAW, how="semi", nulls_equal=True)
    delta = block.join(same.select(KEYS), on=KEYS, how="anti").sort(KEYS)
    assert len(same) + len(delta) == len(block)
    file = MASKED / f"{name}.parquet"
    block.write_parquet(file)
    held = MASKED / f"held-{name}.parquet"
    same.drop("smiles", "formula").write_parquet(held)
    publish(
        file.with_suffix(".json"),
        scope,
        source=original.SOURCE,
        code=sha(__file__),
        pool=sha(file),
        rows=len(block),
        references=ref,
        old=sha(ROOT / f"{name}.json"),
        inverse=sha(ROOT / f"inverse-{name}.json"),
        held=sha(held),
        missing=len(delta),
        **extras,
    )
    if len(delta):
        with patch.object(original, "ROOT", MASKED):
            original.emit(delta, start, "delta-" + kind, scope, parent=sha(file.with_suffix(".json")))
    else:
        combine(kind, start, scope)


def combine(kind, start, scope):
    name = f"{kind}-{start:03d}"
    doc = json.loads((MASKED / f"{name}.json").read_text())
    same = pl.read_parquet(check(MASKED / f"held-{name}.parquet", doc["held"]))
    if doc["missing"]:
        new = read(MASKED, "inverse-delta-" + name, "features")
        same = pl.concat([same, new]).sort(KEYS)
    assert same.select(KEYS).equals(read(MASKED, name).select(KEYS))
    dest = MASKED / f"inverse-{name}.parquet"
    same.write_parquet(dest)
    publish(
        dest.with_suffix(".json"),
        scope,
        features=sha(dest),
        pool=doc["pool"],
        rows=len(same),
        code=sha(__file__),
        added=doc["missing"],
        unchanged=len(same) - doc["missing"],
    )


def project(starts, pin, scope):
    from .cross_v13_pool import SOURCE

    r = json.loads(check(MASKED / "masked-references.json", pin).read_text())
    assert r["source"] == SOURCE
    exclusion = pl.read_parquet(check(MASKED / "masked-references.parquet", r["references"]))
    for f in ("query.parquet", "source.json"):
        dest = MASKED / f
        if not dest.exists():
            dest.symlink_to("../" + f)
        assert dest.resolve() == (ROOT / f).resolve()
    for start in starts:
        raw = read(ROOT, f"pool-{start:03d}")
        block, redraw = clear(raw, exclusion)
        out = restore_generated(block, redraw)
        assert out.filter(MEMBER).select(DRAW).equals(raw.filter(MEMBER).select(DRAW))
        assert out["qid"].is_sorted()
        differential(
            out,
            "pool",
            start,
            scope,
            pin,
            drops=len(raw) - len(out),
            collisions=len(redraw),
            removed=raw["in_library"].sum() - out["in_library"].sum(),
        )


def guided(starts, scope):
    from casmi.generate import guided as native

    from . import cross_v13_guided as expansion

    pin = sha(MASKED / "masked-references.json")

    def offer(block, start, kind, scope, **extras):
        differential(block, kind, start, scope, pin, **extras)

    lookup = native.catalogue_fingerprints(native.ISOMERS)
    assert lookup is not None
    with (
        patch.object(expansion, "ROOT", MASKED),
        patch.object(expansion, "emit", offer),
        patch.object(native, "catalogue_fingerprints", return_value=lookup),
    ):
        for start in starts:
            expansion.grow(start, scope)


def inverse(kind, starts, scope):
    from . import cross_v13_inverse as issuer

    selected = [s for s in starts if json.loads((MASKED / f"{kind}-{s:03d}.json").read_text())["missing"]]
    if not selected:
        raise ValueError("all prices already available")
    with patch.object(issuer, "ROOT", MASKED), patch.object(issuer, "scope", scope, create=True):
        issuer.process("delta-" + kind, selected)
    for start in selected:
        combine(kind, start, scope)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("project", "rank", "guided", "inverse"))
    parser.add_argument("starts", nargs="+", type=int)
    parser.add_argument("--kind", choices=("pool", "grown", "new"), default="pool")
    parser.add_argument("--pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.action == "project":
            project(args.starts, args.pin, scope)
        elif args.action == "rank":
            from . import cross_v13_rank as ranker

            with patch.object(ranker, "ROOT", MASKED):
                ranker.run(args.kind, args.starts, scope)
        elif args.action == "guided":
            guided(args.starts, scope)
        else:
            inverse(args.kind, args.starts, scope)
    print(scope.report(), usage.process())
