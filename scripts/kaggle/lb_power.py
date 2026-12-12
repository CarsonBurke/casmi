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

PUBLIC_EXTRA = {"rel510": 0.510}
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
    resp = resp.drop("pool", "cls", "W1", "c2").rename({"issued_w1": "W1", "issued_two": "c2"})
    df = (df.join(resp.with_columns(pl.col("qid").cast(pl.UInt32)), on="qid", how="left", validate="1:1")
          .join(head_flags(), on="qid", how="left", validate="1:1"))
    headless = df.filter(pl.col("np_head").is_null())
    assert (headless["rel510"] == 0).all(), headless
    df = df.with_columns(pl.col(*PROBE_FLAGS).fill_null(False))
    return df, targets | PUBLIC_EXTRA


def mixes(df: pl.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for pool in ("pub", "np", "e180"):
        w = (df["pool"] == pool).to_numpy().astype(float)
        out[pool] = w / w.sum()
    out["eval_uniform"] = np.full(df.height, 1 / df.height)
    out["equal_sources"] = sum(out[p] for p in ("pub", "np", "e180")) / 3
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
    k = (Z_ALPHA_ONE + Z_POWER) ** 2 / N_BOARD
    rows = []
    for rho in rhos:
        f = k / (rho**2 * (1 + k))
        for m2 in m2_values:
            rows.append({"rho": rho, "m2_touched": m2, "min_touched_share": f, "min_board_molecules": f * N_BOARD,
                         "detectable_delta": f * rho * np.sqrt(m2) if f <= 1 else None})
    return pl.DataFrame(rows)


def calibration(df: pl.DataFrame, public: dict[str, float], w_all: dict[str, np.ndarray], ref: str) -> list[dict]:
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
    arms = [a for a in arms if a != ref and a in public]
    d = np.column_stack([(df[a] - df[ref]).to_numpy() for a in arms])
    ok = ~np.isnan(d).any(axis=1)
    d, wk = d[ok], w[ok] / w[ok].sum()
    x = wk @ d
    y = np.array([public[a] - public[ref] for a in arms])
    centred = d - x
    cov = (centred * wk[:, None]).T @ centred / N_BOARD
    cond = float(np.linalg.cond(cov))
    if cond > 1e10:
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
    near = fits.filter((pl.col("family") == "near") & (pl.col("mix") == "eval_uniform") & (pl.col("ref") == "W1")).row(0, named=True)
    cand = pl.DataFrame([
        {"candidate": arm, "description": desc, "mix": mix, **paired((df[arm] - df["rel510"]).to_numpy(), w)}
        for arm, desc in CANDIDATES.items() for mix, w in w_all.items()
    ]).with_columns(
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
