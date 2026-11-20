"""Paired-difference power of the 133-molecule public board, from archived per-query reads.

The public score of a submission is the mean reciprocal rank over 133 hidden molecules. Two submissions A and B
differ only on queries whose issued list changes in a way that moves the truth, so the public difference is
D = mean_i d_i over the board with d_i = RR_B(i) - RR_A(i), zero on untouched molecules. Treating the board as 133
draws from the hidden population, D ~ N(Delta, sigma_d^2 / 133) with sigma_d^2 = f m2 - Delta^2, where f is the
touched share and m2 = E[d^2 | touched]. Every number here comes from offline per-query outcomes on the 2,750
archived evaluation queries, reweighted to a stated source mix; the hidden mix is unknown, so each read is given
per mix.

Reads:
  1. the incumbent chain's observed public steps beside their offline paired reads;
  2. a transfer fit of all 23 public arms (and the near-incumbent family) on their offline paired deltas;
  3. candidates against .510 (the write gates on branch `gate`);
  4. subset-mask probes: .510 answers on an observable subset of queries, nothing elsewhere;
  5. the minimum detectable effect as a function of touched share.

Inputs (all archived, read-only):
  - Astra's 23-arm response matrix with public scores (challenge_c2_attribution/responses.parquet, result.json);
  - the exact .510 replay per query (challenge_native_sim/binding/joint_incumbents_2750/queried.parquet);
  - the write-gate per-query reads (gate_20261120/run2/per_query.parquet);
  - the eval manifest rows (eval_lists/v1/rows.parquet) for the fused head's catalogue flags.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import norm

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
ASTRA = DATA / "tmp/toys_20261119/astra"
N_BOARD = 133
Z_ALPHA_TWO = norm.ppf(0.975)
Z_ALPHA_ONE = norm.ppf(0.95)
Z_POWER = norm.ppf(0.80)

# Public scores of the incumbent chain that are not in Astra's 23-arm target file.
PUBLIC_EXTRA = {"rel510": 0.510}
# Arms within ~.1 public of W1 that share its candidate pools: the family a new variant would belong to.
NEAR = ["W1", "c2", "rel510", "known_first", "A3", "P6", "pconly_last", "v3_frag_s2", "v3_jepa_s2", "s2_readout",
        "npv_s2"]
CANDIDATES = {
    "gate_nomem_lopo": "membership-free write gate, one whole panel held out (the transfer read)",
    "gate_nomem": "membership-free write gate, formula folds (in-distribution)",
    "gate_full_lopo": "membership-aware write gate, panel held out",
    "gate_full": "membership-aware write gate, formula folds",
    "gate_no_insert": "no c2 writes (the .498 fused order on the release rows)",
    "gate_oracle_shift": "oracle per-query scalar shift (ceiling, not servable)",
}
PROBE_FLAGS = ("np_head", "pubchem_head", "library_head")


def head_flags() -> pl.DataFrame:
    """Catalogue flags of each query's fused (weight-2) head, the row the kernel can read at runtime on hidden data.

    The .510 head equals the fused head except where a write is inserted at rank one, which the -.5 bias makes rare.
    """
    rows = pl.read_parquet(DATA / "eval_lists/v1/rows.parquet",
                           columns=["qid", "incumbent_rank", "in_coconut", "in_lotus", "in_pubchem", "in_library"])
    return (rows.filter(pl.col("incumbent_rank") == 1)
            .group_by("qid")
            .agg(np_head=(pl.col("in_coconut") | pl.col("in_lotus")).fill_null(False).any(),
                 pubchem_head=pl.col("in_pubchem").fill_null(False).any(),
                 library_head=pl.col("in_library").fill_null(False).any())
            .with_columns(pl.col("qid").cast(pl.UInt32)))


def load() -> tuple[pl.DataFrame, dict[str, float]]:
    resp = pl.read_parquet(ASTRA / "challenge_c2_attribution/responses.parquet")
    targets = json.loads((ASTRA / "challenge_c2_attribution/result.json").read_text())["targets"]
    inc = pl.read_parquet(ASTRA / "challenge_native_sim/binding/joint_incumbents_2750/queried.parquet")
    gate = pl.read_parquet(DATA / "tmp/gate_20261120/run2/per_query.parquet")
    gate = gate.select(qid=pl.col("query_id").cast(pl.UInt32), panel="panel",
                       **{f"gate_{c[3:]}": c for c in gate.columns if c.startswith("rr_")})
    df = inc.select("qid", "pool", "cls", "judge_weight", rel510="rr510").join(gate, on="qid", validate="1:1")
    assert (df["pool"] == df["panel"]).all()
    assert np.allclose(df["rel510"], df["gate_release"])
    # Astra replaced the old W1 and weight-2 proxies with the issued, competition-key-deduplicated top 25.
    resp = resp.drop("pool", "cls", "W1", "c2").rename({"issued_w1": "W1", "issued_two": "c2"})
    df = (df.join(resp.with_columns(pl.col("qid").cast(pl.UInt32)), on="qid", how="left", validate="1:1")
          .join(head_flags(), on="qid", how="left", validate="1:1"))
    # A query without a fused head (no W1 candidate) issues nothing: it has no head property and scores zero.
    headless = df.filter(pl.col("np_head").is_null())
    assert (headless["rel510"] == 0).all(), headless
    df = df.with_columns(pl.col(*PROBE_FLAGS).fill_null(False))
    return df, targets | PUBLIC_EXTRA


def mixes(df: pl.DataFrame) -> dict[str, np.ndarray]:
    """Query weights (summing to one) for each hidden-mix scenario."""
    out = {}
    for pool in ("pub", "np", "e180"):
        w = (df["pool"] == pool).to_numpy().astype(float)
        out[pool] = w / w.sum()
    out["eval_uniform"] = np.full(df.height, 1 / df.height)
    out["equal_sources"] = sum(out[p] for p in ("pub", "np", "e180")) / 3
    # The native judge reweights pub and np queries to their native acquisitions; e180 carries no judge weight.
    jw = df["judge_weight"].fill_null(0.0).to_numpy()
    out["native_judge"] = jw / jw.sum()
    return out


def paired(d: np.ndarray, w: np.ndarray) -> dict[str, float]:
    ok = ~np.isnan(d)
    d, w = d[ok], w[ok] / w[ok].sum()
    delta = float(w @ d)
    f = float(w[d != 0].sum())
    m2 = float(w @ d**2) / f if f else 0.0
    sigma = float(np.sqrt(max(w @ d**2 - delta**2, 0.0)))
    sd = sigma / np.sqrt(N_BOARD)
    return {
        "delta": delta, "touched": f, "board_touched": f * N_BOARD, "p_board_untouched": (1 - f) ** N_BOARD,
        "help_share": float(w[d > 0].sum()), "hurt_share": float(w[d < 0].sum()), "m2_touched": m2,
        "rho": delta / f / np.sqrt(m2) if f else float("nan"), "sigma_d": sigma, "sd_public": sd,
        "z": delta / sd if sd else float("nan"),
        "p_right_sign": float(norm.cdf(abs(delta) / sd)) if sd else float("nan"),
        "mde80_two_sided": (Z_ALPHA_TWO + Z_POWER) * sd, "mde80_one_sided": (Z_ALPHA_ONE + Z_POWER) * sd,
    }


def mde_curve(m2_values=(0.05, 0.10, 0.25), rhos=(1.0, 0.6, 0.3, 0.15)) -> pl.DataFrame:
    """Smallest detectable public delta (one-sided .05, power .8) for a change touching share f of hidden queries.

    Per touched query let mu = E[d | touched], m2 = E[d^2 | touched] and rho = mu / sqrt(m2), the per-touched-query
    signal-to-RMS ratio (1 when every touched query moves by the same gain; near 0 for churn whose gains and losses
    cancel). Then Delta = f mu and sigma_d^2 = f m2 - Delta^2, and Delta = (z_a + z_b) sigma_d / sqrt(133) gives
    f_min = k / (rho^2 (1 + k)) with k = (z_a + z_b)^2 / 133, independent of m2; m2 only scales Delta_min.
    """
    k = (Z_ALPHA_ONE + Z_POWER) ** 2 / N_BOARD
    rows = []
    for rho in rhos:
        f = k / (rho**2 * (1 + k))
        for m2 in m2_values:
            rows.append({"rho": rho, "m2_touched": m2, "min_touched_share": f, "min_board_molecules": f * N_BOARD,
                         "detectable_delta": f * rho * np.sqrt(m2) if f <= 1 else None})
    return pl.DataFrame(rows)


def calibration(df: pl.DataFrame, public: dict[str, float], w_all: dict[str, np.ndarray], ref: str) -> list[dict]:
    """Observed public delta against the offline paired delta, per arm and mix, relative to `ref`."""
    rows = []
    for arm, score in public.items():
        if arm == ref or arm not in df.columns:
            continue
        d = (df[arm] - df[ref]).to_numpy()
        for mix, w in w_all.items():
            p = paired(d, w)
            obs = score - public[ref]
            rows.append({"arm": arm, "ref": ref, "mix": mix, "public_delta": obs, "offline_delta": p["delta"],
                         "sd_public": p["sd_public"], "touched": p["touched"],
                         "z_at_transfer_1": (obs - p["delta"]) / p["sd_public"] if p["sd_public"] else None})
    return rows


def fit_transfer(df: pl.DataFrame, public: dict[str, float], w: np.ndarray, arms: list[str], ref: str) -> dict:
    """Generalised least squares of public deltas on offline deltas through the origin, over `arms` against `ref`.

    Every public delta against `ref` shares the board's 133 draws, so their errors are correlated:
    Cov(D_j, D_k) = Cov_w(d_j, d_k) / 133 with d_j = RR_j - RR_ref per query. Fitting as if independent overstates the
    information (most of all against the best-scoring reference). chi2/dof near 1 means the board behaves as 133
    draws from the mix at one transfer slope. The SE is inflated by chi2/dof when that is above 1. Offline deltas are
    themselves estimates, which attenuates k on small mixes (np, native judge); this fit does not correct for it.
    """
    arms = [a for a in arms if a != ref and a in public]
    d = np.column_stack([(df[a] - df[ref]).to_numpy() for a in arms])
    ok = ~np.isnan(d).any(axis=1)
    d, wk = d[ok], w[ok] / w[ok].sum()
    x = wk @ d
    y = np.array([public[a] - public[ref] for a in arms])
    centred = d - x
    cov = (centred * wk[:, None]).T @ centred / N_BOARD
    cond = float(np.linalg.cond(cov))
    if cond > 1e10:  # arms whose per-query changes are (near) collinear on this mix: no usable fit
        return {"n_arms": len(arms), "cond": cond}
    inv = np.linalg.inv(cov)
    info = float(x @ inv @ x)
    k = float(x @ inv @ y) / info
    r = y - k * x
    chi2 = float(r @ inv @ r) / (len(arms) - 1)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    return {"n_arms": len(arms), "cond": cond, "transfer_k": k, "transfer_k_se": float(np.sqrt(max(chi2, 1.0) / info)),
            "chi2_dof_at_k": chi2, "chi2_dof_at_1": float((y - x) @ inv @ (y - x)) / len(arms),
            "mean_error_corr": float(corr[np.triu_indices(len(arms), 1)].mean()),
            "corr_offline_public": float(np.corrcoef(x, y)[0, 1])}


def subset_probe(df: pl.DataFrame, w_all: dict[str, np.ndarray], flag: str) -> list[dict]:
    """Public score of a probe that issues the .510 lists on queries with `flag` and nothing elsewhere.

    The score is the board's .510 credit carried by that subset, M(S) = mean_i RR_i 1[i in S]; its complement is
    .510 - M(S). The board SD is that of RR_i 1[i in S] over 133 draws. `credit_share` = M(S) / mean RR is the
    scale-free quantity to compare with the board, whose .510 sits below every offline mix's level.
    """
    rows = []
    rr = df["rel510"].to_numpy()
    for subset, mask in ((flag, df[flag].to_numpy()), (f"not_{flag}", ~df[flag].to_numpy())):
        x = rr * mask
        for mix, w in w_all.items():
            m = float(w @ x)
            rows.append({"subset": subset, "mix": mix, "share": float(w @ mask),
                         "rr_in_subset": m / float(w @ mask) if w @ mask else None, "probe_score": m,
                         "credit_share": m / float(w @ rr), "sd_public": float(np.sqrt(w @ x**2 - m**2) / np.sqrt(N_BOARD))})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA / "tmp/kaggle_20261120/power")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df, public = load()
    w_all = mixes(df)

    steps = {"W1->c2(.498)": ("W1", "c2"), "c2(.498)->rel510": ("c2", "rel510"), "W1->rel510": ("W1", "rel510"),
             "W1->known_first": ("W1", "known_first")}
    step_tab = pl.DataFrame([
        {"step": name, "mix": mix, "public_delta": public[b] - public[a], **paired((df[b] - df[a]).to_numpy(), w)}
        for name, (a, b) in steps.items() for mix, w in w_all.items()
    ])
    cal = pl.DataFrame(calibration(df, public, w_all, "W1") + calibration(df, public, w_all, "rel510"))
    fits = pl.DataFrame([
        {"mix": mix, "ref": ref, "family": family, **fit_transfer(df, public, w, arms, ref)}
        for ref in ("W1", "rel510")
        for family, arms in (("all", list(public)), ("near", NEAR))
        for mix, w in w_all.items()
    ])
    # The working transfer for a variant near the incumbent: the near family on the whole evaluation set.
    near = fits.filter((pl.col("family") == "near") & (pl.col("mix") == "eval_uniform") & (pl.col("ref") == "W1")).row(0, named=True)
    cand = pl.DataFrame([
        {"candidate": arm, "description": desc, "mix": mix, **paired((df[arm] - df["rel510"]).to_numpy(), w)}
        for arm, desc in CANDIDATES.items() for mix, w in w_all.items()
    ]).with_columns(
        # The board sees the offline delta scaled by the transfer; its SD stays that of the offline per-query changes.
        public_pred=pl.col("delta") * near["transfer_k"],
        z_pred=pl.col("delta") * near["transfer_k"] / pl.col("sd_public"),
    )
    probes = pl.DataFrame([row for flag in PROBE_FLAGS for row in subset_probe(df, w_all, flag)])
    curve = mde_curve()

    for name, table in (("steps", step_tab), ("calibration", cal), ("transfer_fit", fits), ("candidates", cand),
                        ("subset_probes", probes), ("mde_curve", curve)):
        table.write_csv(args.out / f"{name}.csv")
    (args.out / "result.json").write_text(json.dumps({
        "n_queries": df.height, "n_board": N_BOARD, "missing_responses": int(df["W1"].is_null().sum()),
        "source_counts": dict(df["pool"].value_counts().iter_rows()),
        "working_transfer": near,
    }, indent=2))

    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_float_precision(4)
    pl.Config.set_tbl_width_chars(240)
    cols = ["mix", "public_delta", "delta", "touched", "help_share", "hurt_share", "rho", "sd_public", "z",
            "mde80_one_sided"]
    for (name,), g in step_tab.group_by("step", maintain_order=True):
        print(f"\n== {name}\n{g.select(cols)}")
    print("\n== transfer fits\n", fits)
    ccols = ["mix", "delta", "touched", "help_share", "hurt_share", "rho", "sd_public", "z", "public_pred", "z_pred",
             "mde80_one_sided"]
    for (name,), g in cand.group_by("candidate", maintain_order=True):
        print(f"\n== {name}\n{g.select(ccols)}")
    print("\n== subset probes (.510 on S, empty elsewhere)\n", probes)
    print("\n== MDE curve (one-sided .05, power .8)\n", curve)


if __name__ == "__main__":
    main()
