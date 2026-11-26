"""Replay the historical W1 OOF forward readout on a sealed pair roster."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage

KEYS = ("qid", "ik14")
ROLES = ("truth", "rival")
LEGACY_PEAKS = Path("data/eval_v2g/peaks/fwd_v2")
LEGACY_SHORTLIST = Path("data/eval_v2g/shortlist_v3_frag_nosid_f.parquet")
LEGACY_LL = Path("data/eval_v2g/scores/fwd_v2_pk.parquet")
LEGACY_READOUT = Path("data/eval_v2g/scores/fwd_v2_readout.parquet")
CHECKPOINT = Path("data/models/readout_fwd_v2_g.pt")
OBSERVED = Path("data/splits/queries.parquet")
WIDE = Path("data/tmp/iso_rag_20261125/wide-donors/w1-input")
# Historical control is <.001 per centered score in parts_coupling/admit.py.
PAIR_PARITY = .002
ARMS = (
    "correction", "common_only", "support_only", "flat_relative", "flat_reach", "no_context",
    "uniform_weights", "flat_intensity_descriptor", "uniform_intensity",
)


def signed_inputs():
    manifest = json.loads((WIDE / "input.json").read_text())
    if manifest["format"] != "iso-rag-input-v1":
        raise ValueError("unknown W1 drawing and acquisition manifest format")

    def table(name, columns):
        item = manifest["tables"][name]
        path = WIDE / item["path"]
        if receipt.file_digest(path) != item["digest"]:
            raise ValueError(f"signed {name} changed")
        return pl.read_parquet(path, columns=columns)

    declared = manifest["stores"]["query_store"]
    raw = WIDE / declared["path"]
    for field in ("meta.parquet", "peak_off.npy"):
        if receipt.file_digest(raw / field) != declared["files"][field]:
            raise ValueError(f"signed acquisition {field} changed")
    bags = table("bags", ["bag_id", "spectra"])
    rows = table("candidates", ["bag_id", "qid", "row", "ok", "ik14", "key", "formula"])
    drawings = table("drawings", ["row", "smiles"])
    return raw, bags, rows.filter("ok").join(drawings, on="row", validate="m:1")


def check_roster(pairs, bags, signed):
    """Verify the predeclared acquisitions and each exact drawing before accessing scores."""
    if not pairs.height or pairs["bag_id"].n_unique() != pairs.height or pairs["qid"].n_unique() != pairs.height:
        raise ValueError("W1 must have one sealed pair per bag and query")
    j = pairs.join(bags.rename({"spectra": "signed_spectra"}), on="bag_id", how="left", validate="1:1")
    if (j["signed_spectra"].null_count()
            or not j.select(pl.col("signed_spectra").eq_missing(pl.col("spectra")).all()).item()):
        raise ValueError("pair spectra differ from the signed bag")
    columns = ["bag_id", "qid", "truth_formula", "spectra"]
    endpoints = pl.concat([
        pairs.select(*columns, role=pl.lit(role), ik14=pl.col(f"{role}_ik14"),
                     row=pl.col(f"{role}_row"), key=pl.col(f"{role}_key"))
        for role in ROLES
    ]).join(
        signed.rename({"formula": "truth_formula"}), on=["bag_id", "qid", "ik14", "row", "key", "truth_formula"],
        how="left", validate="m:1",
    )
    if endpoints["smiles"].null_count():
        raise ValueError("pair endpoints differ from the signed formula, metric key, or physical drawing")
    return endpoints


def physical_peak_layout(scan_ids, spectra, collator):
    """Recompute only the archived peak descriptors and per-scan weights."""
    from casmi.forward.transfer import peak_descriptors

    descriptors, weights, uniform, level = [], [], [], []
    for sid in scan_ids:
        mz, it = collator.peaks(sid)
        w = it.astype(np.float64) ** collator.power
        if not len(w) or w.sum() <= 0 or not np.isfinite(w).all():
            return None
        d = peak_descriptors(mz, it, float(spectra.precursor_mz[sid]), collator.tol_ppm, collator.tol_abs)
        w = (w / w.sum()).astype(np.float32)
        descriptors.append(d)
        weights.append(w)
        uniform.append(np.full(len(w), w.sum(dtype=np.float64) / len(w), dtype=np.float32))
        level.append(np.full(len(w), np.average(d[:, 2], weights=w), dtype=np.float32))
    if not descriptors:
        return None
    return tuple(np.concatenate(x) for x in (descriptors, weights, uniform, level))


def prepare(pair_path, out):
    from casmi.forward.data import Collator
    from casmi.forward.readout import PeakCache, tile_shape
    from casmi.rank import query_folds
    from casmi.spectra import SpectrumStore

    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        roster_path = pair_path.with_name("roster.json")
        roster = json.loads(roster_path.read_text())
        pair_digest = receipt.file_digest(pair_path)
        if roster["format"] != "frag-physics-pair-roster-v1" or roster["pairs"] != pair_digest:
            raise ValueError("pair file differs from the sealed frag-physics roster")
        pairs = pl.read_parquet(pair_path).filter(pl.col("panel") == "w1")
        raw, bags, signed = signed_inputs()
        endpoints = check_roster(pairs, bags, signed)
        shortlist = pl.read_parquet(LEGACY_SHORTLIST, columns=[*KEYS, "smiles"])
        if shortlist.select(KEYS).n_unique() != shortlist.height:
            raise ValueError("historical shortlist has duplicate candidates")
        # The archive assigns folds before any pair or exposure filtering.
        qids = shortlist["qid"].unique().sort().to_list()
        folds = dict(zip(qids, map(int, query_folds(len(qids), 5)), strict=True))
        wanted = pairs["qid"].cast(pl.UInt32)
        shortlist = shortlist.filter(pl.col("qid").is_in(wanted.implode()))
        scores = (
            pl.scan_parquet(LEGACY_LL).select(*KEYS, "fwd_ll")
            .filter(pl.col("qid").is_in(wanted.implode())).collect()
        )
        cache = PeakCache(LEGACY_PEAKS, shortlist.select(KEYS).join(scores, on=KEYS, how="left", validate="1:1"))
        archive = (
            pl.scan_parquet(LEGACY_READOUT).filter(pl.col("qid").is_in(wanted.implode())).collect()
        )
        archived_panel = archive.select(KEYS)
        if (shortlist.select(KEYS).join(archived_panel, on=KEYS, how="anti").height
                or archived_panel.join(shortlist.select(KEYS), on=KEYS, how="anti").height):
            raise ValueError("historical readout roster differs from the complete archived shortlist")
        raw_peaks = SpectrumStore(raw)
        max_peaks = int((LEGACY_PEAKS / "max_peaks.txt").read_text())
        collator = Collator(raw_peaks, None, max_peaks=max_peaks, intensity_power=.5)
        qscans = dict(pl.read_parquet(OBSERVED, columns=["spectra"]).with_row_index("qid").iter_rows())
        by_qid = {k[0]: g for k, g in endpoints.partition_by("qid", as_dict=True).items()}
        by_draw = {tuple(r[:2]): r[2] for r in shortlist.iter_rows()}
        by_archive = {tuple(r[:2]): r[2] for r in archive.select(*KEYS, "fwd_readout").iter_rows()}

        counters = Counter()
        kept, density, contexts, descriptors, weights, uniform, intensity = [], [], [], [], [], [], []
        offset = 0
        for rows, desc, w in cache.query_rows():
            qid = int(rows["qid"][0])
            pair = by_qid[qid].sort("role", descending=True)  # truth before rival
            if pair["role"].to_list() != list(ROLES):
                raise ValueError(f"invalid endpoint roles at {qid}")
            if qscans.get(qid) != pair["spectra"][0].to_list():
                counters["acquisition_list_mismatch"] += 1
                continue
            ids = pair["ik14"].to_list()
            draws = [by_draw.get((qid, key)) for key in ids]
            if None in draws or any(key not in rows["ik14"] for key in ids):
                counters["endpoint_not_scored_in_legacy_slate"] += 1
                continue
            if draws != pair["smiles"].to_list():
                counters["drawing_spelling_mismatch"] += 1
                continue
            archived = [by_archive.get((qid, key)) for key in ids]
            if any(x is None or not np.isfinite(x) for x in archived):
                counters["endpoint_without_archived_readout"] += 1
                continue
            physical = physical_peak_layout(qscans[qid], raw_peaks, collator)
            if physical is None or not np.array_equal(physical[0], desc) or not np.array_equal(physical[1], w):
                counters["archived_peak_layout_mismatch"] += 1
                continue

            off = rows["peak_off"].to_numpy().astype(np.int64)
            best, reach = cache.context(off, len(w), tile_shape(32768))
            endpoint_indices = [rows["ik14"].to_list().index(key) for key in ids]
            exact = cache.density_tile(off[endpoint_indices], 0, len(w)).T
            density.append(exact)
            contexts.append(np.stack((best, reach), axis=1))
            descriptors.append(desc)
            weights.append(w)
            uniform.append(physical[2])
            intensity.append(physical[3])
            kept.append({
                "bag_id": int(pair["bag_id"][0]), "qid": qid, "legacy_fold": folds[qid],
                "truth_ik14": ids[0], "rival_ik14": ids[1], "n_legacy_scored": rows.height,
                "peak_off": offset, "n_peaks": len(w),
                "ll_truth": float(rows["fwd_ll"][endpoint_indices[0]]),
                "ll_rival": float(rows["fwd_ll"][endpoint_indices[1]]),
                "archived_margin": float(archived[0] - archived[1]),
            })
            offset += len(w)
        counters["no_legacy_scored_peaks"] = pairs.height - len(kept) - sum(counters.values())
        if counters["no_legacy_scored_peaks"] < 0:
            raise ValueError("more legacy shortlist visits than W1 pairs")
        if not kept:
            raise ValueError(f"no physically bound historical readout pairs: {dict(counters)}")
        pairs_out, peaks_out = out / "legacy_pairs.parquet", out / "legacy_peaks.npz"
        pl.DataFrame(kept).write_parquet(pairs_out)
        np.savez(peaks_out, density=np.concatenate(density), context=np.concatenate(contexts),
                 descriptors=np.concatenate(descriptors), weight=np.concatenate(weights),
                 uniform=np.concatenate(uniform), intensity=np.concatenate(intensity))
        inputs = [roster_path, LEGACY_SHORTLIST, LEGACY_LL, LEGACY_READOUT, OBSERVED, CHECKPOINT,
                  WIDE / "input.json",
                  *(LEGACY_PEAKS / x for x in ("dens.npy", "desc.npy", "w.npy", "cands.parquet", "queries.parquet",
                                               "max_peaks.txt"))]
        input_digests = {str(p): receipt.file_digest(p) for p in inputs} | {str(pair_path): pair_digest}
        output_digests = {p.name: receipt.file_digest(p) for p in (pairs_out, peaks_out)}
    receipt.write(out / "prepared.json", {
        "format": "w1-forward-readout-assay-v1",
        "n_input": pairs.height,
        "n_bound": len(kept),
        "n_peaks": offset,
        "attrs": dict(counters),
        "inputs": input_digests,
        "outputs": output_digests,
        "usage": scope.report(),
        "fold_rule": "legacy W1 shortlist sorted unique qids, query_folds(n,5,0)",
        "scope": "Fixed historical heads and scored top-500. Query-level OOF. Exposure remains diagnostic.",
    })


def _peak_arms(torch, x, density, best, reach, desc, w, u, level, owners, n_pairs, head):
    """Single finite-weight pass per feature intervention, using the archived nonlinearity."""
    from casmi.forward.readout import peak_features

    def margin(features, weight):
        scores = head.h(features).squeeze(-1) * weight[:, None]
        pooled = torch.zeros((n_pairs, 2), device=x.device).index_add_(0, owners, scores)
        return pooled[:, 0] - pooled[:, 1]

    finite = density.isfinite()
    common = finite.all(dim=1)
    correction = margin(x, w)
    common_only = margin(x, w * common)
    # The full-slate best is a common reachable density, including every
    # finite endpoint. Retain geometric reach but remove all density contrast.
    flattened = torch.where(finite, best, -torch.inf)
    support = peak_features(flattened, best, reach, desc)
    relative = torch.where(finite, 0., -1.)
    reach_sum = torch.zeros(n_pairs, device=x.device).index_add_(0, owners, w * reach[:, 0])
    weight_sum = torch.zeros(n_pairs, device=x.device).index_add_(0, owners, w)
    constant_reach = (reach_sum / weight_sum.clamp_min(1e-30))[owners, None]
    flat_rel = x.clone()
    flat_rel[..., 2] = relative
    flat_reach = x.clone()
    flat_reach[..., 3] = constant_reach
    no_context = flat_rel.clone()
    no_context[..., 3] = constant_reach
    flat_intensity = x.clone()
    flat_intensity[..., 6] = level[:, None]
    return [
        correction, common_only, margin(support, w), margin(flat_rel, w), margin(flat_reach, w),
        margin(no_context, w), margin(x, u), margin(flat_intensity, w), margin(flat_intensity, u),
    ]


def score(out):
    import torch

    from casmi.forward.readout import Readout, peak_features

    prepared = json.loads((out / "prepared.json").read_text())
    if prepared["format"] != "w1-forward-readout-assay-v1":
        raise ValueError("unknown stage format")
    for name, expected in prepared["outputs"].items():
        if receipt.file_digest(out / name) != expected:
            raise ValueError(f"sealed stage output changed: {name}")
    if receipt.file_digest(CHECKPOINT) != prepared["inputs"][str(CHECKPOINT)]:
        raise ValueError("historical readout checkpoint changed")
    pairs = pl.read_parquet(out / "legacy_pairs.parquet")
    arrays = np.load(out / "legacy_peaks.npz", allow_pickle=False)
    # Opening individual members once avoids repeated decompression and I/O.
    tapes = {k: arrays[k] for k in ("density", "context", "descriptors", "weight", "uniform", "intensity")}
    checkpoint = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    n_pairs = pairs.height
    values = np.full((len(ARMS) + 1, n_pairs), np.nan, dtype=np.float32)
    with usage.Scope() as scope, torch.inference_mode():
        if len(checkpoint["folds"]) != 5 or not all(0 <= f < 5 for f in pairs["legacy_fold"]):
            raise ValueError("historical OOF fold mismatch")
        for fold, state in enumerate(checkpoint["folds"]):
            slate = pairs.with_row_index("pair_ord").filter(pl.col("legacy_fold") == fold)
            if not slate.height:
                continue
            head = Readout(int(checkpoint["config"]["hidden"])).eval()
            head.load_state_dict(state, strict=True)
            head = head.to(device)
            ranges = [np.arange(off, off + n) for off, n in slate.select("peak_off", "n_peaks").iter_rows()]
            local = np.concatenate(ranges)
            d, ctx, desc, w, u, level = [
                torch.as_tensor(tape[local].astype(np.float32, copy=False), device=device)
                for tape in tapes.values()
            ]
            owners = torch.as_tensor(np.repeat(np.arange(slate.height), slate["n_peaks"].to_numpy()), device=device)
            best, reach = ctx[:, :1], ctx[:, 1:]
            desc = desc[:, None, :]
            features = peak_features(d, best, reach, desc)
            a = _peak_arms(torch, features, d, best, reach, desc, w, u, level, owners, slate.height, head)
            ll = torch.as_tensor(slate.select("ll_truth", "ll_rival").to_numpy(), device=device, dtype=torch.float32)
            likelihood = head.a * ll
            values[:, slate["pair_ord"].to_numpy()] = torch.stack([likelihood[:, 0] - likelihood[:, 1], *a]).cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("the archived OOF replay went nonfinite")
        full = values[0] + values[1]
        archived = pairs["archived_margin"].to_numpy()
        error = np.abs(full - archived)
        result = pairs.with_columns(pl.Series("full", full), pl.Series("parity_abs_error", error))
        info = {
            "format": prepared["format"], "n_bound": n_pairs,
            "parity_max_abs": float(error.max()),
            "parity_p95_abs": float(np.quantile(error, .95)),
            "parity_within_bound": int((error <= PAIR_PARITY).sum()),
            "parity_sign_disagreement": int(np.count_nonzero(np.sign(full) != np.sign(archived))),
            "parity_bound": PAIR_PARITY,
            "usage": scope.report(),
            "prepared": receipt.file_digest(out / "prepared.json"),
            "scope": prepared["scope"],
        }
        if error.max() > PAIR_PARITY:
            result.select("bag_id", "qid", "legacy_fold", "full", "archived_margin", "parity_abs_error").write_parquet(
                out / "parity_failure.parquet"
            )
            receipt.write(out / "replay.json", info | {"mechanism": "blocked by archived parity"})
            raise ValueError(f"archived forward readout did not replay: {info['parity_max_abs']}")
        result = result.with_columns(
            pl.Series(name, column) for name, column in zip(("likelihood_term", *ARMS), values, strict=True)
        )
        result.write_parquet(out / "w1_readout_margins.parquet")
        receipt.write(out / "replay.json", info | {
            "arms": {"full": "likelihood_term + correction",
                     "common_only": "correction on peaks reached by both endpoints",
                     "support_only": "correction after setting all finite densities to the archived full-list peak best",
                     "flat_relative": "per-peak relative density set to its reachable baseline, with unsupported sentinel",
                     "flat_reach": "reach set to the acquisition-weighted common mean across query peaks",
                     "no_context": "flat_reach and flat_relative together",
                     "uniform_weights": "replace only measured sqrt-intensity weights uniformly within each scan",
                     "flat_intensity_descriptor": "set only the base-relative intensity descriptor to its weighted scan mean",
                     "uniform_intensity": "uniform_weights plus flat_intensity_descriptor"},
            "output": receipt.file_digest(out / "w1_readout_margins.parquet"),
        })


def summarize(pair_path: Path, out: Path):
    from scripts.frag_physics.probe import describe, paired_win_delta

    replay_path = out / "replay.json"
    replay = json.loads(replay_path.read_text())
    prepared_path = out / "prepared.json"
    if receipt.file_digest(prepared_path) != replay["prepared"]:
        raise ValueError("readout replay came from different prepared inputs")
    prepared = json.loads(prepared_path.read_text())
    if receipt.file_digest(pair_path) != prepared["inputs"].get(str(pair_path)):
        raise ValueError("readout replay came from another roster")
    margins = out / "w1_readout_margins.parquet"
    if receipt.file_digest(margins) != replay["output"]:
        raise ValueError("readout margins changed after archival parity")
    keys = ("bag_id", "qid", "truth_ik14", "rival_ik14")
    roster = pl.read_parquet(pair_path).filter(pl.col("panel") == "w1")
    scores = pl.read_parquet(margins)
    scores = scores.join(roster.select(
        *keys, "family_component", "fwd_pair_clean", "physics_case",
        (pl.col("truth_edge_counts") == pl.col("rival_edge_counts")).alias("equal_edges"),
    ), on=keys, validate="1:1")
    if scores.height != replay["n_bound"]:
        raise ValueError("readout scores did not bind all archived pairs")
    rescues = scores.filter(pl.col("physics_case") == "lgbm_only")
    strata = {
        "all": scores,
        "rescues": rescues,
        "clean_rescues": rescues.filter("fwd_pair_clean"),
        "equal_edge_rescues": rescues.filter("equal_edges"),
        "clean_equal_edge_rescues": rescues.filter("equal_edges", "fwd_pair_clean"),
        "joint_misses": scores.filter(pl.col("physics_case") == "all_fail"),
    }
    results = {}
    for label, data in strata.items():
        data = data.with_columns(
            (pl.col("likelihood_term") + pl.col(name)).alias(name) for name in ARMS
        )
        results[label] = {
            name: dict(describe(data, name), full_minus_arm=paired_win_delta(data, "full", name))
            for name in ("full", "likelihood_term", *ARMS[1:])
        }
    receipt.write(out / "summary.json", {"replay": receipt.file_digest(replay_path), "strata": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("summarize")
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args.pairs, args.out)
    elif args.cmd == "score":
        score(args.out)
    else:
        summarize(args.pairs, args.out)


if __name__ == "__main__":
    main()
