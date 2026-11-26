"""Bind measured writer fit sources and cached hard-isomer spellings to the V4 embargo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.pack import ROLE_TRAIN, WriterPack, key_ids
from casmi.forward.refit import signed
from scripts.omni_np.fitrows import CORPUS_KEYS, CORPUS_KEYS_SHA

DATA = Path("data")
WRITER = DATA / "tmp/writer_analog_20261124"
PACK = WRITER / "wpack2_p128_guarded"
V4 = DATA / "tmp/omni_np_v4_20261125"
WITNESS = DATA / "tmp/path_ion_fit_20261126/fit-guard.json"
WITNESS_SHA = "bb89e4849f444e4615ae364b44d0c77481ace09943ff61b53fbe961d0a24cf95"
C2 = DATA / "aligned/c2tables/v1/kgroups5k"
C2_SHA = {
    "pairs.parquet": "9530ba88c576461801bf85aa1c07839ea1ac11d239508fea01b181556e9be529",
    "cands/cands.parquet": "6ea6a1aeca6cd71b1817d27879475207196695b912db373e8f72329727949984",
    "cands/sp_off.npy": "bcb5f0dfb7c42508912c1fca14d61265c98f8b478952b56e1e10c5f13f5d7096",
    "cands/c_sp.npy": "7e962c76fb72fc47ce932355fc2f5da54d2fc9a3cb4d0df2231f99cfcf689046",
    "cands/sp_tok.npy": "6abb6b820d615bc6abdce4dbad6df2c1adf4e875f173a2d8012254e6f30d8174",
    "cands/vocab.json": "f9f4fef478e6b7f432c8a5cbd5fc829f32d67dce3a7677ea7b57df898fb3b17e",
}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def admit_sources(pack: WriterPack) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, list[Path]]:
    """Prove the physical scans, owners, and negative roles before reading model inputs."""
    if pack.guard is None or receipt.file_digest(WITNESS)["sha256"] != WITNESS_SHA:
        raise ValueError("unbound writer fit pack or V4 outer witness")
    witness = read(WITNESS)
    if witness["exposure"]["rekeyed_outer_keys"] != 3406 or any(witness["overlap"].values()):
        raise ValueError("the outer key, series, and copy proof has a different scope")
    corpus_stamp = witness["inputs"]["positive"]
    cp = signed(V4 / "corpus/manifest.json", corpus_stamp)
    rp = signed(V4 / "rivals/manifest.json", witness["inputs"]["rivals"])
    corpus, rivals = read(cp), read(rp)
    if (rivals["fitrows"] != corpus_stamp or any(rivals["overlap"].values())
            or not corpus["report"]["final_owner_mirror_closure"] or any(corpus["report"]["overlap"].values())):
        raise ValueError("the original V4 physical roles are no longer certified")
    kp = signed(V4 / "corpus/blocked-keys.parquet", witness["inputs"]["blocked_keys"])
    sp = signed(V4 / "corpus/blocked-copy-scans.npy", witness["inputs"]["blocked_copy_scans"])
    mp = signed(V4 / "corpus/members.parquet", corpus["outputs"]["members.parquet"])
    cc = signed(V4 / "corpus/copy-components.npz", corpus["outputs"]["copy-components.npz"])
    lp = signed(V4 / "rivals/lists.parquet", rivals["outputs"]["lists.parquet"])
    tp = signed(V4 / "rivals/cands.parquet", rivals["outputs"]["cands.parquet"])
    ap = DATA / CORPUS_KEYS
    if receipt.file_digest(ap)["sha256"] != CORPUS_KEYS_SHA:
        raise ValueError("the corrected physical owner keys changed")
    atlas = pl.read_parquet(ap, columns=["mol_id", "metric_key"]).cast({"mol_id": pl.Int64})
    blocked = pl.read_parquet(kp)["metric_key"]
    forbidden = np.load(sp, allow_pickle=False)
    scan_path = pack.path / "spectra.parquet"
    scans = pl.read_parquet(scan_path, columns=["spec_id", "mol"]).with_row_index("scan")
    if not np.array_equal(scans["mol"].to_numpy(), pack.s_mol):
        raise ValueError("writer spectra and pack owners disagree")
    train = (pack.s_role & ROLE_TRAIN) > 0
    copy_scan = np.isin(scans["spec_id"].to_numpy(), forbidden)
    scans = scans.filter(pl.Series(train & ~copy_scan))
    molecules = (pack.molecules.with_row_index("mol").cast({"mol": pl.Int32, "mol_id": pl.Int64})
                 .join(atlas, on="mol_id", how="left", validate="1:1"))
    owner_ok = (pl.col("train") & pl.col("canonical") & (pl.col("key") == pl.col("metric_key"))
                & ~pl.col("metric_key").is_in(blocked.implode())).fill_null(False)
    molecules = molecules.filter(owner_ok)
    members = pl.read_parquet(mp, columns=["mol_id", "group", "spectra"]).filter(pl.col("spectra").list.len() > 0)
    # Exact V4 group truth roles demand the same physical owner and canonical key.
    truths = pl.read_parquet(tp, columns=["group", "owner", "key"]).rename({"owner": "mol_id"})
    members = (members.join(truths, on=["group", "mol_id"], validate="1:1")
               .join(molecules.drop("key"), on=["mol_id"], validate="m:1"))
    members = members.filter(pl.col("key") == pl.col("metric_key"))
    eligible = (members.select("mol", "spectra").explode("spectra", empty_as_null=False).rename({"spectra": "spec_id"})
                .join(scans, on=["mol", "spec_id"], validate="1:1"))
    with np.load(cc, allow_pickle=False) as copy:
        scans_in_graph = copy["scan"]
        ids = eligible["spec_id"].to_numpy()
        order = np.argsort(scans_in_graph)
        position = np.searchsorted(scans_in_graph, ids, sorter=order)
        if (position >= len(order)).any():
            raise ValueError("admitted writer scan exceeds the signed copy component population")
        index = order[position]
        if not np.array_equal(scans_in_graph[index], ids):
            raise ValueError("admitted writer scan lacks a signed copy component")
        eligible = eligible.with_columns(root=pl.Series(copy["root"][index]))
    eligible = eligible.sort("scan").group_by("mol").agg("scan", "spec_id", "root")
    owners = (members.drop("spectra", "metric_key").join(eligible, on="mol", validate="1:1")
              .sort("group", "key", "mol").unique(["group", "key"], maintain_order=True))
    # The analog consensus uses every native TRAIN scan. A clean owner with one
    # newly vetoed constituent cannot donate its cached aggregate.
    donor_ok = np.zeros(len(pack.molecules), dtype=bool)
    clean_donors = molecules.join(pl.read_parquet(mp, columns=["mol_id", "spectra"])
                                 .filter(pl.col("spectra").list.len() > 0).select("mol_id").unique(),
                                 on="mol_id", how="semi")
    donor_ok[clean_donors["mol"].to_numpy()] = True
    donor_ok[np.asarray(pack.s_mol)[train & copy_scan]] = False
    slates = pl.read_parquet(lp)
    if slates.select(pl.col("key").is_in(blocked.implode()).any()).item():
        raise ValueError("the certified rivals contain an embargoed metric key")
    return owners, slates, donor_ok, [WITNESS, cp, rp, kp, sp, mp, cc, lp, tp, ap, scan_path]


def cached_drawings(slates: pl.DataFrame, pack: WriterPack) -> tuple[pl.DataFrame, list[Path]]:
    """Read existing stereo-free canonical tokens for the signed packed-row identity."""
    from casmi.aligned.score import Candidates

    for name, want in C2_SHA.items():
        if receipt.file_digest(C2 / name)["sha256"] != want:
            raise ValueError(f"the registered canonical token source changed: {name}")
    store = Candidates(C2 / "cands")
    if store.vocab != pack.vocab.tokens:
        raise ValueError("the cached writer tokens belong to another vocabulary")
    pairs = (pl.scan_parquet(C2 / "pairs.parquet").select("group", "row", "c", "formula", key="metric_key")
             .unique().collect())
    bound = slates.join(pairs, on=["group", "row", "key"], validate="1:1")
    source_path = pack.path / "prior_key.npy"
    prior_keys = np.load(source_path, mmap_mode="r", allow_pickle=False)
    if prior_keys.shape != pack.prior_held.shape:
        raise ValueError("the writer prior embargo changed row order")
    bound = bound.filter(~pl.Series(np.isin(key_ids(bound["key"]), prior_keys[pack.prior_held])))
    candidates = bound["c"].to_numpy()
    if (not store.canonical[candidates].all()
            or not np.array_equal(store.ik14.cast(pl.Int64).gather(candidates).to_numpy(), bound["row"].to_numpy())):
        raise ValueError("a certified row addresses an incompatible canonical token record")
    selected = np.unique(candidates)
    first = store.sp[selected]
    starts, stops = store.off[first], store.off[first + 1]
    if (not (store.tok[starts] == pack.vocab.bos).all() or not (store.tok[stops - 1] == pack.vocab.eos).all()
            or not (stops > starts + 2).all()):
        raise ValueError("the cached candidate lacks exactly one canonical BOS/EOS boundary")
    bodies = [store.tok[a + 1:b - 1].tolist() for a, b in zip(starts, stops, strict=True)]
    tok = pl.DataFrame({"c": pl.Series(selected, dtype=bound.schema["c"]), "tokens": bodies})
    return bound.join(tok, on="c", validate="m:1").drop("c"), [*(C2 / path for path in C2_SHA), source_path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    if args.out.exists() or (args.bundle is not None and args.bundle.exists()):
        raise FileExistsError(args.out)
    with usage.Scope() as scope:
        pack = WriterPack(PACK)
        owners, slates, donors, inputs = admit_sources(pack)
        print(json.dumps({"admitted_owners": len(owners), "signed_rivals": len(slates)}), flush=True)
        candidates, sources = cached_drawings(slates, pack)
        candidates = candidates.join(owners.select("group", "formula").unique(), on=["group", "formula"], how="semi")
        supported = (candidates.group_by("group").len().rename({"len": "rivals"})
                     .join(owners, on="group", validate="1:m"))
        counts = {
            "admitted_owners": len(owners), "admitted_scans": int(owners["scan"].list.len().sum()),
            "donor_owners": int(donors.sum()), "certified_rivals": len(slates),
            "vocabulary_bound_rivals": len(candidates), "supported_owners": len(supported),
            "owners_with_six_rivals": supported.filter(pl.col("rivals") >= 6).height,
            "non_e180_owners_with_six": supported.filter((pl.col("rivals") >= 6) & ~pl.col("e180")).height,
            "group_count": supported["group"].n_unique(),
            "rival_owner_support": {k: supported.filter(pl.col("rivals") >= k).height for k in (1, 2, 3, 4, 5, 6)},
        }
        print(json.dumps(counts), flush=True)
        files = {"sources": [*inputs, *sources, PACK / "fit_guard.json"]}
        if args.bundle is not None:
            from scripts.aligned.pmi_margin_batches import prepare

            with args.bundle.open("xb") as out:
                try:
                    packed, bundle_inputs = prepare(pack, owners, candidates, donors,
                        WRITER / "runs/analog_v4_24k/best.pt", WRITER / "analog_store_v4_clean", out)
                except BaseException:
                    args.bundle.unlink()
                    raise
            counts["bundle"] = packed
            files["bundle_sources"] = [*bundle_inputs, *(PACK / f"{name}.npy" for name in
                ("m_sp", "sp_off", "sp_tok", "m_formula", "s_adduct", "s_ce", "s_pmz",
                 "peak_off", "p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind"))]
            files["bundle"] = args.bundle
        signature = receipt.receipt(files, counts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(args.out, signature | {"usage": scope.report()})
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
