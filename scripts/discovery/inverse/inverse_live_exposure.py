"""Key and acquisition membership only for the pinned, open 845-owner development population."""

import json
import pickletools
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.retrieval.spec2fp_window import Spec2FPv4WindowScorer
from casmi.v33.observations import SERVE_SCORER
from scripts.discovery import choice_observations, common_e, ion_transfer_ancestry, panel_spectra
from scripts.discovery import historical_exposure as history
from scripts.discovery.inverse_live_inputs import ROOT
from scripts.v33.masked_policy import population

CACHE = Path("data/cache/spec2fp_v1")
V4 = Path("runs/spec2fp_v4_jointcov/spec2fp_v4_final.pt")
V3 = Path("runs/spec2fp_v3_1_gems/spec2fp_v3_final.pt")
GEMS = Path("data/cache/gems_margin_harvest_v1")


def checkpoint():
    def info(p):
        with zipfile.ZipFile(p) as z:
            buf = z.read(next(path for path in z.namelist() if path.endswith("/data.pkl")))
        pairs = [
            v for op, v, _ in pickletools.genops(buf) if op.name not in ("BINPUT", "LONG_BINPUT", "MEMOIZE")
        ]
        return {
            k: pairs[i + 1]
            for i, k in enumerate(pairs)
            if k in ("resume_v3_ckpt", "cache_dir", "real_frac", "gems_harvest_dir", "gems_weight", "step")
        }

    ck = checked(V4, SERVE_SCORER)
    stage4 = info(ck)
    stage3 = info(V3)
    require(
        Path(stage4["resume_v3_ckpt"]) == V3.resolve()
        and all(
            Path(k["cache_dir"]) == CACHE.resolve() and Path(k["gems_harvest_dir"]) == GEMS.resolve()
            for k in (stage3, stage4)
        ),
        "unexpected historical parent",
    )
    scorer = Spec2FPv4WindowScorer.from_checkpoint(ck, device="cpu")
    enc = checked(
        Path("data/tmp/v32_full_slates_20261211/spec2fp_query_cache_1012q.npz"), choice_observations.ENC
    )
    with np.load(enc, allow_pickle=False) as z:
        for k in ("mol_m2_weight_t", "mol_bias"):
            require(np.array_equal(z[k], getattr(scorer, k)), "changed molecule projection")
        for k in ("tau_joint", "nb_coeff"):
            require(abs(float(z[k][0]) - getattr(scorer, k)) < 1e-6, "changed head scales")
    return dict(
        ckpt=SERVE_SCORER, serving=stage4, parent=stage3, v3=common_e.sha(V3), enc=choice_observations.ENC
    )


def aliases(pop):
    archive = history.Archive()
    links = []
    for name in ("corpus", "library_open_v2"):
        links.append(
            archive.table(f"data/{name}/structures.parquet", "key", "train_ik14s")
            .select(a="key", b="train_ik14s")
            .explode("b", empty_as_null=False)
        )
    links.append(
        archive.table(
            "data/tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet",
            "key",
            "metric_key",
        ).select(a="key", b="metric_key")
    )
    links.append(
        archive.table(history.REACH + "v32_rows.parquet", "metric_key", "mk").select(a="metric_key", b="mk")
    )
    sparse = archive.array("data/e2s/isomers/ik14.npy")[archive.array("data/e2s/isomers/key_rows.npy")]
    result = history.alias_groups(pop, links, (sparse, archive.array("data/e2s/isomers/key.npy")))
    require(len(result) == 982 and all(len(v) == 1 for v in result.values()), "unmatched alias closure")
    return result


def audit():
    doc = checkpoint()
    pop = population(Path("data")).sort("uid")
    owners = aliases(pop)
    targets = np.asarray(sorted(owners), dtype="S14")
    n = len(pop)
    _, _, md, index, family = ion_transfer_ancestry.query_data(pop)
    matched = {}
    pins = {}

    def load(path):
        pins[str(path)] = common_e.sha(path)
        return np.load(path, mmap_mode="r", allow_pickle=False)

    def match(values):
        found = np.zeros(len(targets), bool)
        for start in range(0, len(values), 1 << 18):
            found |= np.isin(targets, values[start : start + (1 << 18)])
        return history.pool_hits(owners, targets[found].astype(str), n) > 0

    for name in ("real_owner", "distill", "decoy"):
        values = load(CACHE / f"{name}_ik14.npy")
        require(values.dtype == np.dtype("S14"), "unexpected key encoding")
        matched[name] = match(values)
    pq = GEMS / "gems_timstof_np_dual_margin.parquet"
    pins[str(pq)] = common_e.sha(pq)
    harvested = (
        pl.scan_parquet(pq)
        .select(pl.col("top1_ik14").str.slice(0, 14))
        .filter(pl.col("top1_ik14").is_in(targets.astype(str).tolist()))
        .collect()
    )
    matched["gems_before_filters"] = match(harvested["top1_ik14"].to_numpy().astype("S14"))
    actual = load(CACHE / "real_owner_scans.npy")
    rows = md["row"].to_numpy()
    namespaced = (
        pl.scan_parquet(checked(panel_spectra.LIBRARY / "meta.parquet", panel_spectra.LIBRARY_META))
        .with_row_index("row")
        .filter(pl.col("row").is_in(md["row"].implode()))
        .select("row", "spec_id", "mol_id", "precursor_mz")
        .collect()
        .sort("row")
    )
    require(
        md.select("row", "spec_id", "mol_id", "precursor_mz").sort("row").equals(namespaced),
        "mismatched physical scan positions",
    )
    teacher = Path("data/tmp/path_ion_full_20261126/epoch")
    source = json.loads(
        checked(
            teacher / "manifest.json", "64e74bcd78e701b9af1f3b51733d81364e9fc2d1dd7bab71da518907a2f6f463"
        ).read_bytes()
    )
    expected = source["outputs"]["roster.npy"]["digest"]["sha256"]
    prior = np.load(checked(teacher / "roster.npy", expected), mmap_mode="r", allow_pickle=False)[:, 1]
    pins[str(teacher / "roster.npy")] = expected
    for name, ids in (("real_scans", actual), ("teacher_scans", prior)):
        active = np.isin(rows, ids)
        matched[name] = np.bincount(index[active], minlength=n) > 0
        doc[name] = int(active.sum())
    contacts = np.logical_or.reduce(list(matched.values()))
    matched.update(any_contact=contacts, contact_family=np.isin(family, family[contacts]))
    doc["owners"] = {
        name: dict(count=int(mask.sum()), masked=int(mask[pop["masked_c3"].to_numpy()].sum()))
        for name, mask in matched.items()
    }
    doc.update(pins=pins, aliases=len(owners))
    return doc


def main():
    with usage.Scope() as scope:
        result = audit()
    result.update(
        issuer=common_e.sha(__file__), usage=usage.process(), scope=scope.report(), allow_promotion=False
    )
    path = ROOT / "incumbent_exposure.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(common_e.sha(path), result)


if __name__ == "__main__":
    main()
