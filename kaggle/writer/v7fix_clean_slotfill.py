"""Append clean K16 hypotheses to the released v7-fix slot fill.

Run under the pinned writer bundle's source. The prepared offers must already
be disjoint by metric key from the full native ranking. Neither the original
C2 draws nor their interleave positions change. New hypotheses read the
native C2, A-prime and F0 models, with missing C2 sample-only inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import polars as pl

KEYS = ("qid", "ik14")
METRIC = ("qid", "metric_key")
DRAWING = (*KEYS, "smiles", "formula")
OFFER = (*DRAWING, "metric_key")
SPECTRUM_FILES = ("adducts.txt", "ce.npy", "intensity.npy", "meta.parquet", "mz.npy", "peak_off.npy")
POLICY = {"policy": "slot_fill", "weight": 2.0, "top": 500, "draws": "512", "insert": "50", "bias": "-0.5",
          "aprime": "aprime", "slot-fill": "slot_fill.json", "f0": "f0/f0.pt"}
MODEL_PINS = {
    "run/best.pt": "b8aab786911d20930f236941958a4992419df46c017e1fb8c333fdb831e65450",
    "aprime/best.pt": "dc71f712d64c059911d204ec4c58d8fb72032a80814e9127e55b2c7a7e709864",
    "f0/f0.pt": "83a3c71ccda7ba2d6e428c5e20804314f57b3d730e7f39f3aec82feb754c199d",
    "slot_fill.json": "89f1e23321ab52cb7f454b64804f45d6ee74008eed909866cdbdde671e41f7c7",
}


def digest(path: Path) -> dict:
    with path.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"sha256": sha, "bytes": path.stat().st_size}


def _bind_release(bundle: Path) -> tuple[dict, dict]:
    from casmi import chem, submit
    from casmi.absent import slotfill
    from casmi.aligned import serve

    release_path = bundle / "casmi-release.json"
    released = json.loads(release_path.read_text())["files"]
    sources = {
        "src/casmi/absent/slotfill.py": Path(slotfill.__file__),
        "src/casmi/aligned/serve.py": Path(serve.__file__),
        "src/casmi/chem.py": Path(chem.__file__),
        "src/casmi/submit.py": Path(submit.__file__),
    }
    proofs = {}
    for name in (*MODEL_PINS, *sources, "casmi-writer.json"):
        actual = digest(bundle / name)
        if (actual != released[name]
                or (name in MODEL_PINS and actual["sha256"] != MODEL_PINS[name])
                or (name in sources and digest(sources[name]) != actual)):
            raise ValueError(f"frozen v7-fix writer runtime or asset changed: {name}")
        proofs[name] = actual
    arguments = json.loads((bundle / "casmi-writer.json").read_text())["arguments"]
    if arguments != POLICY:
        raise ValueError("the v7-fix bundle does not carry the released slot-fill arguments")
    slotfill.check_stage(slotfill.Weights.load(bundle / arguments["slot-fill"]), arguments)
    return arguments, {"release": digest(release_path), "files": proofs}


def _offers(path: Path, ranked: pl.DataFrame, workers: int) -> pl.DataFrame:
    from casmi.aligned import serve
    from casmi.chem import metric_key

    columns = (*OFFER, *(("source_rank",) if "source_rank" in pl.read_parquet_schema(path) else ()))
    rows = pl.read_parquet(path, columns=columns).cast({"qid": ranked.schema["qid"]})
    if "source_rank" not in rows.columns:
        rows = rows.with_columns(source_rank=pl.col("ik14").cum_count().over("qid"))
    if (any(rows.null_count().row(0))
            or rows.select(KEYS).is_duplicated().any() or rows.select(METRIC).is_duplicated().any()
            or rows.select("qid", "source_rank").is_duplicated().any()
            or rows.filter(~pl.col("source_rank").is_between(1, 16)).height
            or rows.join(ranked.select("qid").unique(), on="qid", how="anti").height
            or rows.join(ranked.select(*KEYS), on=KEYS, how="semi").height):
        raise ValueError("expected a label-free, full-pool-novel K16 offer tape with exact literal identity")
    if rows.height:
        checked = (rows.join(serve.keyed(rows["smiles"].to_list(), metric_key, workers),
                             on="smiles", how="left", validate="m:1"))
        if checked.filter((pl.col("key") != pl.col("metric_key")).fill_null(True)).height:
            raise ValueError("a clean proposal metric key differs under the frozen writer's canonicalizer")
    return rows.sort(KEYS)


def _novel_to_stock(offers: pl.DataFrame, stock: pl.DataFrame, workers: int) -> pl.DataFrame:
    from casmi.aligned import serve
    from casmi.chem import metric_key, parse_formula

    if not offers.height:
        return offers
    live = offers.join(stock.select(KEYS), on=KEYS, how="anti", maintain_order="left")
    if not live.height:
        return live
    formulas = sorted(set(live["formula"]) | set(stock["formula"]))
    # Tautomeric or protonation variants cannot change the heavy-atom inventory.
    def heavy(formula: str) -> str | None:
        try:
            return json.dumps({name: count for name, count in parse_formula(formula).items()
                               if name not in ("H", "D", "T") and count}, sort_keys=True)
        except ValueError:
            return None

    mapping = pl.DataFrame({"formula": formulas, "heavy": [heavy(f) for f in formulas]})
    context = live.select("qid", "formula").unique().join(mapping, on="formula").select("qid", "heavy")
    stock = stock.join(context.select("qid").unique(), on="qid", how="semi").join(mapping, on="formula")
    near = stock.join(context.drop_nulls("heavy"), on=("qid", "heavy"), how="semi")
    unknown = stock.filter(pl.col("heavy").is_null()).vstack(
        stock.join(context.filter(pl.col("heavy").is_null()).select("qid").unique(), on="qid", how="semi"),
    )
    all_stock = pl.concat([near, unknown]).select("qid", "smiles").unique()
    if not all_stock.height:
        return live
    stock_keys = all_stock.join(serve.keyed(all_stock["smiles"].to_list(), metric_key, workers),
                                on="smiles", validate="m:1")
    return live.join(stock_keys.select("qid", metric_key="key").drop_nulls().unique(),
                     on=METRIC, how="anti", maintain_order="left")


def _append_rows(
    original: pl.DataFrame,
    raw: pl.DataFrame,
    offers: pl.DataFrame,
    c2: pl.DataFrame,
    aprime: pl.DataFrame,
    f0: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if not offers.height:
        return original, raw
    new = (offers.select(*KEYS, "smiles", "source_rank")
           .join(c2.select(*KEYS, q="writer", prior="prior"), on=KEYS, how="left", validate="1:1")
           .join(aprime.select(*KEYS, a="writer"), on=KEYS, how="left", validate="1:1")
           .join(f0.select(*KEYS, "f0"), on=KEYS, how="left", validate="1:1")
           .sort("qid", "source_rank", "ik14")
           .join(original.group_by("qid").agg(end=pl.col("score").min()), on="qid",
                 how="left", maintain_order="left", validate="m:1")
           .with_columns(
               release=pl.col("end") - pl.col("ik14").cum_count().over("qid"),
               written=pl.lit(True), member=pl.lit(False), generated=pl.lit(False),
               s=pl.lit(None, pl.Float64), sampled=pl.lit(None, pl.Float64), w_rank=pl.lit(None, pl.Float64),
           )
           .select(raw.columns).cast(raw.schema))
    if (new["release"].null_count() or not new["release"].is_finite().all()
            or new.select("qid", "release").is_duplicated().any()
            or new.join(original.select(KEYS), on=KEYS, how="semi").height):
        raise ValueError("the new hypotheses must occupy unique slots below the native output")
    return (
        pl.concat([original, new.select(*KEYS, "smiles", score="release")]),
        pl.concat([raw, new]),
    )


def _check_member_slots(raw: pl.DataFrame, base: pl.DataFrame, append: pl.DataFrame) -> None:
    members = raw.filter(pl.col("member") & ~pl.col("written")).select(*KEYS, "release")
    checked = (members.join(base.select(*KEYS, base="score"), on=KEYS, how="left", validate="1:1")
               .join(append.select(*KEYS, append="score"), on=KEYS, how="left", validate="1:1"))
    if checked.filter(
        ((pl.col("base") != pl.col("release")) | (pl.col("append") != pl.col("release"))).fill_null(True),
    ).height:
        raise ValueError("the appended slot fill moved a frozen member position")


def run(
    ranked: Path,
    queries: Path,
    spectra: Path,
    offers: Path,
    bundle: Path,
    out: Path,
    workers: int,
    *,
    offers_sha256: str,
    native_rows: Path | None = None,
    native_rows_sha256: str | None = None,
    defer_issue: bool = False,
) -> dict:
    from casmi import usage
    from casmi.aligned import serve
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore
    from casmi.submit import top_answers

    if not 1 <= workers <= min(8, len(os.sched_getaffinity(0))):
        raise ValueError("workers must fit the admitted CPU affinity and the native cap")
    if (native_rows is None) != (native_rows_sha256 is None):
        raise ValueError("both the archived native likelihood tape and its hash are required for reuse")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    policy, release = _bind_release(bundle)
    inputs = {
        "ranked": digest(ranked), "queries": digest(queries), "offers": digest(offers),
        "spectra": {name: digest(spectra / name) for name in SPECTRUM_FILES},
        "writer": release, "native_rows": digest(native_rows) if native_rows else None,
    }
    if inputs["offers"]["sha256"] != offers_sha256:
        raise ValueError("the prepared full-pool novelty tape changed")
    if native_rows and inputs["native_rows"]["sha256"] != native_rows_sha256:
        raise ValueError("the archived native writer likelihoods changed")
    frame = pl.read_parquet(ranked, columns=[*serve.RANKING, *serve.FLAGS])
    roster = read_queries(queries).cast({"qid": frame.schema["qid"]})
    query_store = SpectrumStore(spectra)
    if (roster["qid"].null_count() or roster["qid"].n_unique() != roster.height
            or frame.select("qid").unique().join(roster.select("qid"), on="qid", how="anti").height):
        raise ValueError("native ranking and physical query identities disagree")
    scans = roster["spectra"].explode().drop_nulls()
    if len(scans) and (scans.min() < 0 or scans.max() >= len(query_store)):
        raise ValueError("the physical query tape addresses spectra outside the store")
    candidates = _offers(offers, frame, workers)
    cached = None if native_rows is None else pl.read_parquet(native_rows, columns=[*KEYS, "writer", "prior"])
    if cached is not None and cached.select(KEYS).is_duplicated().any():
        raise ValueError("native cached likelihoods repeat a drawing")
    fill = serve.SlotFill(bundle / policy["aprime"], bundle / policy["slot-fill"], bundle / policy["f0"])

    native_likelihoods = serve.likelihoods
    native_written = serve.written
    native_f0 = serve.served_f0
    native_slot = serve.served_slot_fill
    extra: dict = {}
    cache_parts = []
    started = perf_counter()

    def free_readers(served) -> None:
        # The native reader registry holds its model and graphs beyond the
        # object lifetime. Those graphs are never used after these phases.
        for prior in (False, True):
            serve._READERS.pop((id(served.model), prior), None)

    with usage.Scope() as scope, TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temporary:
        work = Path(temporary) / "legacy"
        extra_work = Path(temporary) / "clean"
        ready = Path(temporary) / "ready"
        ready.mkdir()
        extra_work.mkdir()

        def likelihoods(served, rows, path, workers, spelled=False, prior=False):
            if cached is not None and path.parent == work and path.name in ("cands", "cands_formula"):
                columns = [*KEYS, "writer", *(("prior",) if prior else ())]
                selected = rows.select(KEYS).join(cached, on=KEYS, how="inner", maintain_order="left", validate="1:1")
                if not selected.select(KEYS).equals(rows.select(KEYS)):
                    raise ValueError("archived C2 likelihoods cover a different native shortlist")
                cache_parts.append(rows.select(KEYS))
                return selected.select(columns), {"cached_exact_rows": selected.height}
            result = native_likelihoods(served, rows, path, workers, spelled=spelled, prior=prior)
            novel = extra.get("offers")
            if path.parent == work and path.name == "aprime_written" and novel is not None and novel.height:
                extra["aprime"], extra["aprime_report"] = native_likelihoods(
                    served, novel, extra_work / "aprime", workers, spelled=True,
                )
            if path.parent == work and path.name == "aprime_written":
                free_readers(served)
            return result

        def written(served, formulas, draws, path, workers):
            stock, report = native_written(served, formulas, draws, path, workers)
            novel = _novel_to_stock(candidates, stock, workers)
            extra["offers"] = novel
            if novel.height:
                extra["c2"], extra["c2_report"] = native_likelihoods(
                    served, novel, extra_work / "c2", workers, spelled=True, prior=True,
                )
            free_readers(served)
            return stock, report

        def served_f0(weights, rows, q, store, device, path, workers):
            base_result = native_f0(weights, rows, q, store, device, path, workers)
            novel = extra["offers"]
            if novel.height:
                extra["f0"], extra["f0_report"] = native_f0(
                    weights, novel, q, store, device, extra_work / "f0", workers,
                )
            return base_result

        def served_slot(fill, q, store, stage, short, original, scores, formulas, path, workers):
            base, report = native_slot(fill, q, store, stage, short, original, scores, formulas, path, workers)
            raw = pl.read_parquet(path / "slot_fill.parquet")
            novel = extra["offers"]
            if novel.height:
                kept = original.join(base.select(KEYS), on=KEYS, how="semi", maintain_order="left")
                combined, extended = _append_rows(kept, raw, novel, extra["c2"], extra["aprime"], extra["f0"])
                append, extra["slot_fill_report"] = serve.slot_filled(combined, extended, fill.weights)
                _check_member_slots(raw, base, append)
            else:
                append, extended = base, raw
            for arm, answers, slots in (("base", base, raw), ("append", append, extended)):
                answers.write_parquet(ready / f"{arm}-answers.parquet")
                slots.write_parquet(ready / f"{arm}-slots.parquet")
                if not defer_issue:
                    top_answers(answers, "score", workers).write_parquet(ready / f"{arm}-top25.parquet")
            return base, report

        with (
            patch.object(serve, "likelihoods", likelihoods), patch.object(serve, "written", written),
            patch.object(serve, "served_f0", served_f0), patch.object(serve, "served_slot_fill", served_slot),
        ):
            _, base_report = serve.served_answers(
                frame, roster, query_store, bundle / "run", policy["policy"], policy["weight"], policy["top"],
                int(policy["draws"]), int(policy["insert"]), float(policy["bias"]), work, workers, fill=fill,
            )
        if cached is not None and (len(cache_parts) != 2
                                   or not pl.concat(cache_parts).sort(KEYS).equals(cached.select(KEYS).sort(KEYS))):
            raise ValueError("archived C2 likelihoods cover extra rows outside the native shortlist")
        manifest = {
            "format": "casmi-v7fix-clean-slotfill-v1",
            "policy": "unchanged native interleave and weights; append at the bottom of the hypothesis slots",
            "sampled_and_w_rank": "missing for cross-writer additions",
            "queries": roster.height, "ranked_rows": frame.height, "clean_offers": candidates.height,
            "appended": extra["offers"].height, "inputs": inputs, "source": digest(Path(__file__)),
            "base": base_report,
            "append": {name: value for name, value in extra.items() if name.endswith("_report")},
            "outputs": {path.name: digest(path) for path in sorted(ready.iterdir())},
            "usage": scope.report(), "wall_s": perf_counter() - started,
        }
        (ready / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        ready.rename(out)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ranked", "queries", "spectra", "offers", "bundle", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--offers-sha256", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--native-rows", type=Path)
    parser.add_argument("--native-rows-sha256")
    parser.add_argument("--defer-issue", action="store_true", help="Leave final issuance to the frozen ranking overlay")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2), flush=True)


if __name__ == "__main__":
    main()
