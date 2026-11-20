"""The C2 queries both W1 and c2 get wrong (truth not first in its formula group): what could separate them.

    PYTHONPATH=src python scripts/c2rank/bothwrong.py HEADROOM_DIR

Cell: arbiter.py's C2 queries with w1_right and c2_right both false. Rivals: W1's group top-1 and c2's (one or two
structures). Truth: the metric representative (`rep.py`). Per (query, rival):
- structure: Morgan Tanimoto; canonical-tautomer InChIKey-14 equal (a metric-key alias); Murcko scaffold equal, or
  generic framework equal, or neither (RDKit once per structure, lazily)
- provenance: generated / NP-catalogue / popularity of truth and rival
- evidence: rival's library spectra (lib_mol_id); best same-adduct cosine of the query to them (sqrt, .01 Da);
  the truth's corpus replicates (not the query's spectra) and their best cosine to the query; F and the inverse
  model's group top-1 (third readers)
Calibration of "a reference that rejects the rival": on C1 queries (truth has library spectra), the distribution of
the best same-adduct cosine of the query to its own truth's library spectra, copies of the query's records excluded
(copy groups, `casmi.data.mirrors`); tau = its 10th percentile per pool.

Buckets (first that applies; Astra: a failed cosine or a missing reference does not by itself make a ceiling or a
prior-only case):
  alias           a rival is the truth's tautomer (canonical-tautomer key equal): a metric-identity question
  indisting       every rival has a matched reference and a truth replicate exists, and some rival's reference
                  matches the query at least as well as the truth's replicate (spectrally indistinguishable as far
                  as these acquisitions tell)
  ref_rejects     every rival has a matched reference and each matches the query below tau (a reference we hold
                  argues against every rival)
  rep_separates   every rival has a matched reference, a truth replicate exists and beats them all (separable by
                  spectrum as far as these acquisitions tell; both main readers fail)
  third_reader    F or the inverse model puts the truth first in the group (chance ~1/480 at the median group size)
  unknown_partial a truth replicate beats every rival reference we hold, but some rival has none
  unknown         none of the above (reference-unmeasured or uninformative)
Copies (the copy map, `casmi.data.mirrors`, through `pairs.best_cos`) are dropped from every reference and replicate set.
Shares of the cell's RR loss (1 - rr_W1), flat and judge-weighted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from losers import packed  # noqa: E402
from pairs import best_cos  # noqa: E402
from rep import representative  # noqa: E402

from casmi import usage  # noqa: E402
from casmi.eval.report import prior_score  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402

ROOT = Path("/home/marvin/Documents/repositories/casmi")
BUCKETS = ["alias", "indisting", "ref_rejects", "rep_separates", "third_reader", "unknown_partial", "unknown"]


def structure(smiles: list[str]) -> dict[str, tuple[str | None, str | None, str | None]]:
    """(canonical-tautomer InChIKey-14, Murcko scaffold, generic framework) per SMILES."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(200)
    out = {}
    for s in set(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            out[s] = (None, None, None)
            continue
        try:
            k = Chem.MolToInchiKey(te.Canonicalize(m))[:14]
        except Exception:  # noqa: BLE001 (RDKit raises bare runtime errors on odd valences)
            k = None
        sc = MurckoScaffold.GetScaffoldForMol(m)
        out[s] = (k, Chem.MolToSmiles(sc), Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc)) if sc.GetNumAtoms() else "")
    return out


def main() -> None:
    d = Path(sys.argv[1])
    with usage.Scope() as scope:
        a = pl.read_parquet(d / "arbiter.parquet")
        s = pl.read_parquet(d / "serving.parquet").filter("group")
        q = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid")
        lib = (pl.scan_parquet(ROOT / "data/eval_v2g/pool.parquet").select("lib_mol_id").with_row_index("prow")
               .filter(pl.col("prow").is_in(s["prow"].implode())).collect())
        s = s.join(lib, on="prow", how="left").with_columns(pop=prior_score(), npdb=pl.col("in_coconut") | pl.col("in_lotus"))
        cs = SpectrumStore()
        ls = SpectrumStore(ROOT / "data/library/spectra_store")
        lib_by_mol = dict(ls.meta.select("mol_id").with_row_index("i").group_by("mol_id").agg(pl.col("i")).iter_rows())
        corp_by_mol = dict(cs.meta.select("mol_id").with_row_index("i").group_by("mol_id").agg(pl.col("i")).iter_rows())

        def ref_cos(spectra, lib_mol):
            if lib_mol is None or lib_mol not in lib_by_mol:
                return np.nan
            return best_cos(cs, spectra, ls, lib_by_mol[lib_mol], cs.adduct_id, ls.adduct_id)

        # tau from C1: the query against its own truth's library spectra (copies of the query's records excluded), per pool
        c1 = a.filter(pl.col("cls") == "C1").select("qid").join(s.filter("is_true"), on="qid")
        c1 = representative(c1.with_columns(role=pl.lit("truth"))).join(q.select("qid", "spectra", "pool"), on="qid")
        c1 = c1.with_columns(self_cos=pl.Series([ref_cos(sp, lm) for sp, lm in zip(c1["spectra"], c1["lib_mol_id"], strict=True)])).with_columns(pl.col("self_cos").fill_nan(None))
        cal = c1.group_by("pool").agg(n=pl.col("self_cos").is_not_null().sum(), median=pl.col("self_cos").median(), tau=pl.col("self_cos").quantile(0.10))
        tau_all = float(c1["self_cos"].quantile(0.10))
        print("C1 self-reference cosine (tau = p10; pools without C1 use the pooled", round(tau_all, 3), "):", cal.sort("pool").to_dicts())
        tau = dict(cal.select("pool", "tau").iter_rows())

        cell = a.filter(pl.col("cls") == "C2", ~pl.col("w1_right"), ~pl.col("c2_right"))
        g = s.join(cell.select("qid"), on="qid")
        t = representative(g.filter("is_true").with_columns(role=pl.lit("truth")))
        ranks = g.with_columns(f_r=pl.col("fwd_readout").rank("ordinal", descending=True).over("qid"),
                               i_r=pl.col("joint_mean").rank("ordinal", descending=True).over("qid"))
        third = ranks.filter("is_true").group_by("qid").agg(f_first=(pl.col("f_r") == 1).any(), i_first=(pl.col("i_r") == 1).any())
        rv = pl.concat([cell.select("qid", ik14="w1_ik", who=pl.lit("W1")), cell.select("qid", ik14="c2_ik", who=pl.lit("c2"))])
        rv = rv.group_by("qid", "ik14").agg(pl.col("who").sort().str.join("+")).join(g, on=["qid", "ik14"])
        tt = t.select("qid", t_smi="smiles", t_gen="generated", t_np="npdb", t_pop="pop", t_mol=pl.lit(None))
        tt = tt.join(q.select("qid", "mol_id", "spectra"), on="qid")
        rv = rv.join(tt, on="qid")
        fa, ft = packed(rv["smiles"]), packed(rv["t_smi"])
        inter = np.bitwise_count(fa & ft).sum(1)
        rv = rv.with_columns(tan=pl.Series(inter / np.maximum(np.bitwise_count(fa).sum(1) + np.bitwise_count(ft).sum(1) - inter, 1)))
        st = structure(rv["smiles"].to_list() + rv["t_smi"].to_list())
        rows = []
        for r in rv.iter_rows(named=True):
            ka, sa, ga = st[r["smiles"]]
            kt, sct, gt = st[r["t_smi"]]
            sp = list(r["spectra"])
            reps = [i for i in corp_by_mol.get(r["mol_id"], []) if i not in set(sp)]
            rows.append(dict(qid=r["qid"], ik14=r["ik14"], who=r["who"],
                             alias=ka is not None and ka == kt,
                             edit="scaffold_same" if sa == sct else ("framework_same" if ga == gt else "scaffold_change"),
                             r_gen=r["generated"], r_np=r["npdb"], r_pop=r["pop"], r_lib=r["in_library"],
                             cos_ref=ref_cos(sp, r["lib_mol_id"]) if r["in_library"] else np.nan,
                             cos_rep=best_cos(cs, sp, cs, reps, cs.adduct_id, cs.adduct_id) if reps else np.nan))
        p = pl.DataFrame(rows).with_columns(pl.col("cos_ref", "cos_rep").fill_nan(None)).join(rv.select("qid", "ik14", "tan", "t_gen", "t_np", "t_pop"), on=["qid", "ik14"])
        p.write_parquet(d / "bothwrong_pairs.parquet")
        qq = p.group_by("qid").agg(
            alias=pl.col("alias").any(), all_ref=pl.col("cos_ref").is_not_null().all(), rep=pl.col("cos_rep").max(),
            ref_max=pl.col("cos_ref").max(), any_ref=pl.col("cos_ref").is_not_null().any(),
            rep_beats_measured=(pl.col("cos_rep") > pl.col("cos_ref")).filter(pl.col("cos_ref").is_not_null()).all(),
            tan=pl.col("tan").max(), edit=pl.col("edit").sort().first(), r_gen=pl.col("r_gen").any(), r_np=pl.col("r_np").any(),
            t_gen=pl.col("t_gen").first(), t_np=pl.col("t_np").first(), pop_gap=(pl.col("r_pop") - pl.col("t_pop")).max())
        qq = qq.join(third, on="qid", how="left").join(cell.select("qid", "pool", "rr_W1", "w"), on="qid")
        comparable = pl.col("all_ref") & pl.col("rep").is_not_null()
        qq = qq.with_columns(bucket=pl.when("alias").then(pl.lit("alias"))
                             .when(comparable & (pl.col("ref_max") >= pl.col("rep"))).then(pl.lit("indisting"))
                             .when(pl.col("all_ref") & (pl.col("ref_max") < pl.col("pool").replace_strict(tau, default=tau_all))).then(pl.lit("ref_rejects"))
                             .when(comparable).then(pl.lit("rep_separates"))
                             .when(pl.col("f_first").fill_null(False) | pl.col("i_first").fill_null(False)).then(pl.lit("third_reader"))
                             .when(pl.col("any_ref") & pl.col("rep").is_not_null() & pl.col("rep_beats_measured")).then(pl.lit("unknown_partial"))
                             .otherwise(pl.lit("unknown")),
                             loss=1 - pl.col("rr_W1"))
        qq.write_parquet(d / "bothwrong.parquet")
        pl.Config.set_tbl_rows(60)
        pl.Config.set_tbl_cols(20)
        pl.Config.set_tbl_width_chars(250)
        print("bucket shares of the both-wrong cell's RR loss (1 - rr_W1), flat and judge-weighted (np+pub weights):")
        print(qq.group_by("pool", "bucket").agg(pl.len(), loss=pl.col("loss").sum(), wloss=(pl.col("loss") * pl.col("w").fill_null(0)).sum())
              .with_columns(share=pl.col("loss") / pl.col("loss").sum().over("pool"), wshare=pl.col("wloss") / pl.col("wloss").sum().over("pool"))
              .sort("pool", "bucket"))
        print("composition per pool (query share):")
        print(qq.group_by("pool").agg(pl.len(), alias=pl.col("alias").mean(), any_ref=pl.col("any_ref").mean(), all_ref=pl.col("all_ref").mean(),
                                      rep=pl.col("rep").is_not_null().mean(), f_first=pl.col("f_first").mean(), i_first=pl.col("i_first").mean(),
                                      tan_med=pl.col("tan").median(), tan_ge7=(pl.col("tan") >= .7).mean(), rival_gen=pl.col("r_gen").mean(),
                                      rival_np=pl.col("r_np").mean(), truth_gen=pl.col("t_gen").mean(), truth_np=pl.col("t_np").mean(),
                                      rival_more_pop=(pl.col("pop_gap") > 0).mean()).sort("pool"))
        print(qq.group_by("pool", "edit").agg(pl.len()).with_columns(share=pl.col("len") / pl.col("len").sum().over("pool")).sort("pool", "edit"))
    print(scope.report())


if __name__ == "__main__":
    main()
