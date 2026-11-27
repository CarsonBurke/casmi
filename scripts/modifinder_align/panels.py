"""Bind ModiFinder queries, candidates, and comparator scores to the frozen protocol."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi.forward.refit import signed
from casmi.forward.resident_data import sealed_stamp
from scripts.iso_unified.evaluate import apply_2q
from scripts.subspec.library import PEAK_WITNESS, PEAK_WITNESS_SHA, _signed_digest
from scripts.subspec.panels import (
    DRAW, H1_SPECTRA, ISO, MODEL_ROW, NP, NP_SPECTRA, WIDE, Z_SPECTRA, Panel, _k64_panel,
    _read, _require_same, _wide_panel,
)
from scripts.w1_autopsy.inputs import AutopsyInputs, load as w1_archive

S1P = Path("tmp/inverse2_20261121/s1b/np500/s1-p")
S1P_GUARD = Path("tmp/inverse2_20261121/refit/s1-novel-z/inverse-prepared/manifest.json")
NP_K64_SCORE_DIGESTS = {
    "table": (
        "c487898fe8ec7f5a2590f4b452052def66dd20716608ce86d9c22e47e67ff352",
        "f2d32dc3683f4e5b1fe6951b2b56e4fe2eb4032b71f58e9bf4b45742d398e6b4",
    ),
    "table_perm": (
        "722b8fe0ecd318efad9d599faab1ac89f076d450e8621f7b9a5e19f08273e2e3",
        "5e73aaf8a95021a05413427b647a38e2cb6d74d1624eb553e178f3de2b5ba757",
    ),
}
ROSTER = ("bag_id", "qid", "ik14", "key", "formula", "ok")
W1_BASES = ("full", "noprov", "full_2q", "noprov_2q")


@dataclass(frozen=True)
class AlignmentPanel(Panel):
    """Native structural rows, with the untrimmed W1 comparator shelf if present."""

    shelf: pl.DataFrame | None = None


def _check(panel: Panel, shelf: pl.DataFrame | None = None) -> AlignmentPanel:
    queries, rows = panel.queries, panel.rows
    if (rows is None or queries["qid"].n_unique() != len(queries) or queries["family"].null_count()
            or queries["truth_key"].null_count() or queries["spectra"].null_count()
            or rows.select(DRAW).is_duplicated().any()):
        raise ValueError(f"{panel.name}: invalid frozen query or candidate identity")
    binding = rows.select("qid", "key", "is_true").join(queries.select("qid", "truth_key"), on="qid",
                                                         how="left", validate="m:1")
    if binding["truth_key"].null_count() or not (
        (binding["key"] == binding["truth_key"]).fill_null(False).equals(binding["is_true"], check_names=False)
    ):
        raise ValueError(f"{panel.name}: candidate labels differ from the competition metric key")
    return AlignmentPanel(panel.name, queries.sort("qid"), panel.spectra, rows.sort(DRAW), panel.inputs, shelf)


def _read_np500(data: Path) -> Iterator[AlignmentPanel]:
    np = _wide_panel(data, "np500-k128", 500, data / NP_SPECTRA)
    for lane, (e2e_sha, s1p_sha) in NP_K64_SCORE_DIGESTS.items():
        v7 = _signed_digest(data / ISO / f"np500-{lane}-k64.parquet", e2e_sha)
        permutation = "_perm" if lane == "table_perm" else ""
        query_file = f"queries{permutation}.parquet"
        if (data / S1P / query_file).resolve() != (data / NP / query_file).resolve():
            raise ValueError("NP500 inverse score archive points at a different spectrum lane")
        inverse = _signed_digest(data / S1P / f"inverse{permutation}.parquet", s1p_sha)
        panel = _k64_panel(data, np, lane)
        xe = (pl.scan_parquet(inverse).select(*DRAW, s1p_xe="xe_mean")
              .join(panel.rows.select(DRAW).lazy(), on=DRAW, how="semi").collect())
        _require_same(panel.rows, xe, DRAW, f"{lane} S1-P acquisition lane")
        rows = panel.rows.join(xe, on=DRAW, validate="1:1")
        yield _check(replace(panel, rows=rows, inputs=[*panel.inputs, v7, inverse, data / S1P_GUARD]))


def _w1_parent(archive: AutopsyInputs, queries: pl.DataFrame, native: pl.DataFrame, writer_file: Path) -> pl.DataFrame:
    """Replay archived full/noprov logits and +2q on every original W1 candidate."""
    source = pl.read_parquet(archive.sources["ranker_rows"], columns=[*DRAW, "mkey", "formula"])
    keep = (source.with_row_index("_physical")
            .join(queries.select("qid", "bag_id", "truth_key"), on="qid", how="inner", validate="m:1",
                  maintain_order="left")
            .with_columns(key=pl.col("mkey").cast(pl.String))
            .with_columns(is_true=(pl.col("key") == pl.col("truth_key")).fill_null(False)))
    writer = pl.read_parquet(writer_file, columns=[*DRAW, "c2_q"])
    if not writer.select(DRAW).equals(source.select(DRAW)):
        raise ValueError("archived W1 writer order differs from the full OOF shelf")
    ordinals = keep["_physical"].to_numpy()
    keep = keep.with_columns(pl.Series("c2_q", writer["c2_q"].to_numpy()[ordinals]))
    for name in ("full", "noprov"):
        model = _read(archive.sources[f"{name}_fit"])
        oof = np.load(archive.sources[f"{name}_oof"], mmap_mode="r", allow_pickle=False)
        if oof.shape != (len(model["ladder"]), len(source)):
            raise ValueError(f"archived W1 {name} scores do not bind the full shelf")
        keep = keep.with_columns(pl.Series(name, oof[model["ladder"].index(300), ordinals].astype(np.float64)))
        keep = keep.with_columns(apply_2q(keep, name, "c2_q", f"{name}_2q"))
    keep = keep.select(*MODEL_ROW, "key", "formula", "is_true", *W1_BASES)
    shared = native.select(*MODEL_ROW, "key", "formula", "is_true", *W1_BASES)
    identity = [*MODEL_ROW, "key", "formula", "is_true"]
    replay = shared.select(identity).join(keep, on=identity, validate="1:1", nulls_equal=True, maintain_order="left")
    if len(replay) != len(shared) or not np.allclose(replay.select(W1_BASES).to_numpy(),
                                                     shared.select(W1_BASES).to_numpy(), rtol=0., atol=1e-7,
                                                     equal_nan=True):
        raise ValueError("full shelf replay does not reproduce its archived W1 K128 projection")
    return keep


def _w1(data: Path) -> AlignmentPanel:
    archive = w1_archive(data)
    guarded = archive.queries.filter("guarded")
    q = guarded.filter(~pl.col("any_candidate_identity_donor"))
    if (len(guarded), len(q)) != (2736, 1713):
        raise ValueError("the archived W1 strict/disjoint roster changed")
    wide_path = data / WIDE / "w1-input/input.json"
    wide = _read(wide_path)
    if wide["format"] != "iso-rag-input-v1":
        raise ValueError("unrecognized W1 drawing/acquisition archive")
    paths = [wide_path]

    def table(role: str, columns: list[str]) -> pl.DataFrame:
        source = wide["tables"][role]
        path = signed(wide_path.parent / source["path"], source["digest"])
        paths.append(path)
        return pl.read_parquet(path, columns=columns)

    acquisitions = table("bags", ["bag_id", "spectra"])
    roster = pl.read_parquet(archive.sources["bags"], columns=["bag_id", "spectra"])
    _require_same(acquisitions, roster, ["bag_id", "spectra"], "W1 physical acquisition")
    q = q.join(acquisitions, on="bag_id", validate="1:1").with_columns(
        cell=pl.concat_str("pool", pl.col("cls").str.to_lowercase(), pl.lit("disj"), separator="_"),
    )

    cells = dict(q.group_by("cell").len().iter_rows())
    if (cells.get("np_c2_disj"), cells.get("pub_c2_disj")) != (39, 435):
        raise ValueError("the W1 C2 disjoint populations changed")

    candidates = table("candidates", [*ROSTER, "row"])
    _require_same(archive.rows, candidates, list(ROSTER), "W1 archived candidate ledger")
    drawings = table("drawings", ["row", "smiles"])
    rows = (candidates.join(q.select("bag_id"), on="bag_id", how="semi")
            .join(drawings, on="row", how="left", validate="m:1"))
    if rows.filter(pl.col("ok") & pl.col("smiles").is_null()).height:
        raise ValueError("a readable W1 candidate has no exact drawing")
    rows = rows.join(archive.rows.select(*ROSTER, "is_true", *W1_BASES), on=ROSTER, validate="1:1", nulls_equal=True)

    iso = data / ISO / "w1.parquet"
    model_proof = iso.with_suffix(".receipt.json")
    raw_proof = _read(model_proof)
    summary = data / ISO / "e2e-v7-summary.json"
    if (raw_proof["inputs"]["candidates"] != wide["tables"]["candidates"]["digest"]
            or raw_proof["inputs"]["bags"] != wide["tables"]["bags"]["digest"]
            or raw_proof["inputs"]["checkpoint"] != _read(summary)["checkpoint"]
            or raw_proof["config"]["library_ablated"]):
        raise ValueError("W1 E2E v7 comparator differs from the archived physical slate")
    model = pl.read_parquet(signed(iso, raw_proof["output"]), columns=[*MODEL_ROW, "score"])
    _require_same(candidates, model, MODEL_ROW, "W1 E2E v7 scores")
    rows = rows.join(model.rename({"score": "e2e"}), on=MODEL_ROW, validate="1:1")

    # The 3.3 GB shared mmap is already sealed by inode/stat metadata in the
    # measured Forward-v3 manifest; bind the identical store without rehashing it.
    spectra = data / Z_SPECTRA
    peak_path = _signed_digest(data / PEAK_WITNESS, PEAK_WITNESS_SHA)
    peak = _read(peak_path)
    condition = wide["stores"]["query_store"]
    if (Path(condition["path"]).resolve() != spectra.resolve()
            or Path(peak["raw_path"]).resolve() != spectra.resolve()
            or any(sealed_stamp(spectra / name) != stamp for name, stamp in peak["raw"].items())):
        raise ValueError("the W1 raw peaks are outside the signed acquisition store")
    for filename in ("adducts.txt", "ce.npy", "meta.parquet"):
        paths.append(signed(spectra / filename, condition["files"][filename]))
    shelf = _w1_parent(archive, q, rows, archive.sources["writer_scores"])
    return _check(Panel("w1-disjoint", q, spectra, rows, [
        *archive.sources.values(), *paths, iso, model_proof, summary, peak_path,
    ]), shelf=shelf)


def panels(data: Path) -> Iterator[AlignmentPanel]:
    """Read the exact frozen NP500, W1 disjoint, and H1 acquisitions and slates."""
    yield from _read_np500(data)
    yield _w1(data)
    yield _check(_wide_panel(data, "h1-k128", 154, data / H1_SPECTRA))
