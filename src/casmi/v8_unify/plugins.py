"""Clean plugin manifest builders for dropping new engines into v8-unify.

Supports zero-code-change attachment of ``Forward-TTA``, ``IonizeBayes``, ``Forward-v5``,
``SpecDuel``, and freshly scored NP500-right top-64 tapes. Every plugin parquet must be
uniquely keyed on ``(qid, ik14)``, pass ``check_unsealed`` (H2 sealed), and contain zero
``pc_sids`` columns.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from casmi.v8_unify.replay import EnginePlugin


def _as_paths(val: Path | Sequence[Path]) -> tuple[Path, ...]:
    if isinstance(val, (str, Path)):
        return (Path(val),)
    return tuple(Path(p) for p in val)


def build_plugin_manifest(
    *,
    np500_top64_dir: Path | None = None,
    np500_top64_tta_dir: Path | None = None,
    e2e_tta: Mapping[str, Path] | None = None,
    e2e_tta_mode: str = "prod_v1",
    e2e_v11: Mapping[str, Path] | None = None,
    treecross_tta: Mapping[str, Path] | None = None,
    treecross_v8_phys: Mapping[str, Path] | None = None,
    forward_tta: Mapping[str, Path] | None = None,
    forward_tta_v40: Mapping[str, Path] | None = None,
    forward_tta_v45: Mapping[str, Path] | None = None,
    ionize_bayes: Mapping[str, Path] | None = None,
    forward_v5: Mapping[str, Path] | None = None,
    specduel: Mapping[str, Path] | None = None,
    specduel_v5: Mapping[str, Path | Sequence[Path]] | None = None,
    specduel_mode: str = "neural_resid",
    specuni: Mapping[str, Path] | None = None,
    s1u: Mapping[str, Path] | None = None,
) -> dict[str, list[EnginePlugin]]:
    """Build per-panel ``EnginePlugin`` lists for ``fit_eval.py`` and live serving.

    Supported zero-code-change plugin channels:
      - ``e2e_tta``: upgrades ``e2e_score`` (+ ``e2e_p_absent``) using ``prod_v1`` or ``fast_v1``.
      - ``treecross_tta``: upgrades ``tc_rag`` (+ ``tc_norag``) using shared-molecule TreeCross-TTA.
      - ``forward_tta_v40``: upgrades ``fwd40_ll`` -> ``fwd40_tta_ll`` (+ optional ``fwd40_unm_sum``
        for ``bilat_log``) directly inside ``fwd_family``.
      - ``forward_tta_v45``: upgrades ``fwd45_ll`` -> ``fwd45_tta_ll`` directly inside ``fwd_family``.
      - ``forward_tta``: combined TTA parquet exposing ``fwd40_tta_ll`` / ``fwd45_tta_ll`` / ``fwd_tta_ll``
        (and optional ``unmatched_sum`` -> ``fwd40_unm_sum``).
      - ``ionize_bayes``: clean orthogonal ionization/BPI channels (``ll_bpi_only``, ``ll_prec_surv``,
        ``ll_pres_minor``, ``ll_pres_obs``) attached at the decision layer (``is_pure_physics=False``,
        so it does not disturb ``PurePhysicsModel``'s SwapGuard simplex when panels omit BPI channels).
      - ``forward_v5``, ``specduel``: pure-physics plugin engines ingested into ``PurePhysicsModel``
        + ``Arm1WithinFormulaModel`` + ``Arm2CrossChannelInterleave``.
    """
    out: dict[str, list[EnginePlugin]] = {"w1": [], "h1": [], "np500": [], "sg_right": [], "sg_perm": []}

    if np500_top64_dir is not None:
        d = Path(np500_top64_dir)
        if (d / "e2e_v10_2.parquet").is_file():
            out["np500"].append(
                EnginePlugin(
                    name="np500_top64_e2e",
                    paths=(d / "e2e_v10_2.parquet",),
                    column_map={"e2e_score": "e2e_score", "e2e_norag": "e2e_norag", "e2e_p_absent": "e2e_p_absent"},
                )
            )
        if (d / "treecross_tta.parquet").is_file():
            out["np500"].append(
                EnginePlugin(
                    name="np500_top64_treecross_tta",
                    paths=(d / "treecross_tta.parquet",),
                    column_map={"tc_rag": "tc_rag", "tc_norag": "tc_norag", "tc_bi": "tc_bi"},
                )
            )
        elif (d / "treecross_rag.parquet").is_file():
            out["np500"].append(
                EnginePlugin(
                    name="np500_top64_treecross",
                    paths=(d / "treecross_rag.parquet",),
                    column_map={"tc_rag": "tc_rag", "tc_norag": "tc_norag", "tc_bi": "tc_bi"},
                )
            )
        if (d / "forward_v4_0_tta.parquet").is_file():
            out["np500"].append(
                EnginePlugin(
                    name="np500_top64_forward_v4_0_tta",
                    paths=(d / "forward_v4_0_tta.parquet",),
                    column_map={
                        "fwd40_tta_ll": "fwd40_tta_ll",
                        "fwd40_stock_ll": "fwd40_stock_ll",
                        "fwd40_ll": "fwd40_ll",
                        "fwd40_unm_sum": "fwd40_unm_sum",
                    },
                )
            )
        elif (d / "forward_v4_0.parquet").is_file():
            out["np500"].append(
                EnginePlugin(
                    name="np500_top64_forward_v4_0",
                    paths=(d / "forward_v4_0.parquet",),
                    column_map={"fwd40_ll": "fwd40_ll", "fwd40_expl": "fwd40_expl"},
                )
            )
        if (d / "forward_v4_5_tta.parquet").is_file():
            out["np500"].append(
                EnginePlugin(
                    name="np500_top64_forward_v4_5_tta",
                    paths=(d / "forward_v4_5_tta.parquet",),
                    column_map={
                        "fwd45_tta_ll": "fwd45_tta_ll",
                        "fwd45_stock_ll": "fwd45_stock_ll",
                        "fwd45_ll": "fwd45_ll",
                    },
                )
            )
        if (d / "forward_v5.parquet").is_file():
            out["np500"].append(
                EnginePlugin(
                    name="np500_top64_forward_v5",
                    paths=(d / "forward_v5.parquet",),
                    column_map={"fwd5_ll": "fwd5_ll"},
                )
            )

    np500_overlaid: set[str] = set()
    if np500_top64_tta_dir is not None:
        td = Path(np500_top64_tta_dir)
        if treecross_tta is not None and (td / "treecross_tta.parquet").is_file():
            out["np500"].append(
                EnginePlugin(
                    name="np500_top64_overlay_tc_tta",
                    paths=(td / "treecross_tta.parquet",),
                    column_map={"tc_rag": "tc_rag", "tc_norag": "tc_norag", "tc_bi": "tc_bi"},
                    replace_existing=True,
                )
            )
            np500_overlaid.add("treecross_tta")
        if (forward_tta_v40 is not None or forward_tta is not None) and (td / "forward_v4_0_tta.parquet").is_file():
            out["np500"].append(
                EnginePlugin(
                    name="np500_top64_overlay_fwd40_tta",
                    paths=(td / "forward_v4_0_tta.parquet",),
                    column_map={
                        "fwd40_tta_ll": "fwd40_tta_ll",
                        "fwd40_stock_ll": "fwd40_stock_ll",
                        "fwd40_unm_sum": "fwd40_unm_sum",
                    },
                    replace_existing=True,
                )
            )
            np500_overlaid.update(("forward_tta_v40", "forward_tta"))
        if (forward_tta_v45 is not None or forward_tta is not None) and (td / "forward_v4_5_tta.parquet").is_file():
            out["np500"].append(
                EnginePlugin(
                    name="np500_top64_overlay_fwd45_tta",
                    paths=(td / "forward_v4_5_tta.parquet",),
                    column_map={"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"},
                    replace_existing=True,
                )
            )
            np500_overlaid.update(("forward_tta_v45", "forward_tta"))
        if forward_v5 is not None and (td / "forward_v5.parquet").is_file():
            out["np500"].append(
                EnginePlugin(
                    name="np500_top64_overlay_fwd5",
                    paths=(td / "forward_v5.parquet",),
                    column_map={"fwd5_ll": "fwd5_ll"},
                    replace_existing=True,
                )
            )
            np500_overlaid.add("forward_v5")

    if e2e_tta_mode == "fast_v1":
        e2e_col_map = {
            "score_fast": "e2e_tta_score",
            "score_stock": "e2e_tta_stock",
        }
    elif e2e_tta_mode == "prod_v1":
        e2e_col_map = {
            "e2e_score": "e2e_tta_score",
            "score": "e2e_tta_score",
            "score_stock": "e2e_tta_stock",
        }
    else:
        raise ValueError(f"unknown e2e_tta_mode={e2e_tta_mode!r}; expected 'prod_v1' or 'fast_v1'")

    specs = (
        ("e2e_tta", e2e_tta, e2e_col_map, True),
        (
            "treecross_tta",
            treecross_tta,
            {
                "tc_rag": "tc_tta_rag",
                "treecross_rag": "tc_tta_rag",
                "tc_rag_stock": "tc_tta_stock",
                "tc_norag": "tc_tta_norag",
            },
            True,
        ),
        (
            "forward_tta_v40",
            forward_tta_v40,
            {
                "fwd40_tta_ll": "fwd40_tta_ll",
                "fwd40_stock_ll": "fwd40_stock_ll",
                "tta_ll": "fwd40_tta_ll",
                "score": "fwd40_tta_ll",
                "unmatched_sum": "fwd40_unm_sum",
                "fwd40_unm_sum": "fwd40_unm_sum",
            },
            True,
        ),
        (
            "forward_tta_v45",
            forward_tta_v45,
            {
                "fwd45_tta_ll": "fwd45_tta_ll",
                "fwd45_stock_ll": "fwd45_stock_ll",
                "tta_ll": "fwd45_tta_ll",
                "score": "fwd45_tta_ll",
            },
            True,
        ),
        (
            "forward_tta",
            forward_tta,
            {
                "fwd40_tta_ll": "fwd40_tta_ll",
                "fwd45_tta_ll": "fwd45_tta_ll",
                "fwd_tta_ll": "fwd_tta_ll",
                "tta_ll": "fwd_tta_ll",
                "score": "fwd_tta_ll",
                "unmatched_sum": "fwd40_unm_sum",
            },
            True,
        ),
        (
            "ionize_bayes",
            ionize_bayes,
            {
                "ll_bpi_only": "ionize_bpi",
                "ll_prec_surv": "ionize_prec",
                "ll_pres_minor": "ionize_pres_minor",
                "ll_pres_obs": "ionize_pres_obs",
                "ionize_ll": "ionize_ll",
                "score": "ionize_ll",
                "ll": "ionize_ll",
            },
            False,
        ),
        (
            "forward_v5",
            forward_v5,
            {"bilateral_ll": "fwd5_ll", "score": "fwd5_ll", "forward_v5_ll": "fwd5_ll", "fwd5_ll": "fwd5_ll"},
            True,
        ),
        (
            "e2e_v11",
            e2e_v11,
            {
                "e2e_v11_score": "e2e_v11_score",
                "e2e_score": "e2e_v11_score",
                "score": "e2e_v11_score",
                "e2e_v11_norag": "e2e_v11_norag",
                "p_absent": "e2e_v11_p_absent",
            },
            True,
        ),
        ("specduel", specduel, {"score": "specduel_score", "specduel_score": "specduel_score", "duel_score": "specduel_score"}, True),
    )
    for eng_name, mapping, col_map, is_phys in specs:
        if not mapping:
            continue
        for panel_key, path in mapping.items():
            if panel_key not in out:
                raise ValueError(f"unknown panel key {panel_key!r} for plugin {eng_name}")
            if panel_key == "np500" and eng_name in np500_overlaid:
                continue
            out[panel_key].append(
                EnginePlugin(
                    name=eng_name,
                    paths=_as_paths(path),
                    column_map=dict(col_map),
                    is_pure_physics=is_phys,
                )
            )

    if treecross_v8_phys:
        for panel_key, path in treecross_v8_phys.items():
            if panel_key not in out:
                raise ValueError(f"unknown panel key {panel_key!r} for plugin treecross_v8_phys")
            # SwapGuard tables have no RAG (only tc_v8_phys_norag & tc_v8_phys_bi); map norag -> tc_v8_phys_rag
            # when tc_v8_phys_rag is absent so PurePhysicsModel scores TreeCross-v8-phys directly on SwapGuard!
            if panel_key in ("sg_right", "sg_perm"):
                tc8_map = {
                    "tc_v8_phys_rag": "tc_v8_phys_rag",
                    "tc_v8_phys_norag": "tc_v8_phys_rag",
                    "tc_v8_phys_bi": "tc_v8_phys_bi",
                }
            else:
                tc8_map = {
                    "tc_v8_phys_rag": "tc_v8_phys_rag",
                    "tc_v8_phys_norag": "tc_v8_phys_norag",
                    "tc_v8_phys_bi": "tc_v8_phys_bi",
                }
            out[panel_key].append(
                EnginePlugin(
                    name="treecross_v8_phys",
                    paths=_as_paths(path),
                    column_map=tc8_map,
                    is_pure_physics=True,
                )
            )

    if specduel_v5:
        if specduel_mode not in ("neural_resid", "copeland", "both", "phys_resid", "phys_and_arm1"):
            raise ValueError(f"unknown specduel_mode={specduel_mode!r}")
        for panel_key, path_val in specduel_v5.items():
            if panel_key not in out:
                raise ValueError(f"unknown panel key {panel_key!r} for plugin specduel_v5")
            if panel_key in ("sg_right", "sg_perm"):
                if specduel_mode in ("phys_resid", "phys_and_arm1"):
                    out[panel_key].append(
                        EnginePlugin(
                            name="specduel_v5_sg",
                            paths=_as_paths(path_val),
                            column_map={"specduel": "sd_sg_specduel", "specduel_ll": "sd_sg_ll"},
                            is_pure_physics=True,
                        )
                    )
                continue
            if specduel_mode == "neural_resid":
                sd_map = {"neural_resid": "sd_neural_resid"}
                is_phys = False
            elif specduel_mode == "copeland":
                sd_map = {"copeland": "sd_copeland"}
                is_phys = False
            elif specduel_mode == "both":
                sd_map = {"neural_resid": "sd_neural_resid", "copeland": "sd_copeland"}
                is_phys = False
            elif specduel_mode == "phys_resid":
                sd_map = {"neural_resid": "sd_phys_resid"}
                is_phys = True
            else:  # phys_and_arm1
                out[panel_key].append(
                    EnginePlugin(
                        name="specduel_v5_phys",
                        paths=_as_paths(path_val),
                        column_map={"neural_resid": "sd_phys_resid"},
                        is_pure_physics=True,
                    )
                )
                sd_map = {"neural_resid": "sd_neural_resid"}
                is_phys = False
            out[panel_key].append(
                EnginePlugin(
                    name="specduel_v5",
                    paths=_as_paths(path_val),
                    column_map=sd_map,
                    is_pure_physics=is_phys,
                )
            )

    if specuni:
        for panel_key, path in specuni.items():
            if panel_key not in out:
                raise ValueError(f"unknown panel key {panel_key!r} for plugin specuni")
            # SwapGuard tables have no RAG (only *_norag & *_fwd); map norag -> specuni_score on SG
            # and rag -> specuni_score (fallback norag) on W1/H1/NP500 so PurePhysicsModel scores SpecUni uniformly.
            if panel_key in ("sg_right", "sg_perm"):
                su_map = {
                    "specuni_v3_norag": "specuni_score",
                    "specuni_v2_norag": "specuni_score",
                    "specuni_v1_norag": "specuni_score",
                    "specuni_norag": "specuni_score",
                    "specuni_score": "specuni_score",
                    "specuni_v3_fwd": "specuni_fwd",
                    "specuni_v2_fwd": "specuni_fwd",
                    "specuni_v1_fwd": "specuni_fwd",
                    "specuni_fwd": "specuni_fwd",
                    "specuni_v3_p_absent": "specuni_p_absent",
                    "specuni_v2_p_absent": "specuni_p_absent",
                    "specuni_v1_p_absent": "specuni_p_absent",
                    "specuni_p_absent": "specuni_p_absent",
                }
            else:
                su_map = {
                    "specuni_score": "specuni_score",
                    "specuni_v3_rag": "specuni_score",
                    "specuni_v2_rag": "specuni_score",
                    "specuni_v1_rag": "specuni_score",
                    "specuni_rag": "specuni_score",
                    "specuni_v3_norag": "specuni_norag",
                    "specuni_v2_norag": "specuni_norag",
                    "specuni_v1_norag": "specuni_norag",
                    "specuni_norag": "specuni_norag",
                    "specuni_v3_fwd": "specuni_fwd",
                    "specuni_v2_fwd": "specuni_fwd",
                    "specuni_v1_fwd": "specuni_fwd",
                    "specuni_fwd": "specuni_fwd",
                    "specuni_v3_p_absent": "specuni_p_absent",
                    "specuni_v2_p_absent": "specuni_p_absent",
                    "specuni_v1_p_absent": "specuni_p_absent",
                    "specuni_p_absent": "specuni_p_absent",
                }
            out[panel_key].append(
                EnginePlugin(
                    name="specuni",
                    paths=_as_paths(path),
                    column_map=su_map,
                    is_pure_physics=True,
                )
            )

    if s1u:
        for panel_key, path in s1u.items():
            if panel_key not in out:
                raise ValueError(f"unknown panel key {panel_key!r} for plugin s1u")
            out[panel_key].append(
                EnginePlugin(
                    name="s1u_v5",
                    paths=_as_paths(path),
                    column_map={"s1u_v5": "s1u_v5", "s1_score": "s1u_v5"},
                    is_pure_physics=True,
                )
            )
    return out
