"""Render the static checkpoint reading as a standalone HTML evidence report.

Run with: uv run --no-project --with matplotlib python scripts/render_weight_reading.py
"""

import hashlib
import html
import io
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/tmp/weight_reading_20261107"
REPORTS = ROOT / "reports"
INVERSE = "runs/inverse/v3_mined8x/best.pt"
FORWARD = "runs/forward/v2/best.pt"
READOUT = "data/models/readout_fwd_v2_g.pt"
STAGED = "../data/kaggle/casmi-overlay-v10-guided/src/casmi/"


def esc(x):
    return html.escape(str(x))


def table(headers, rows):
    return (
        '<div class="table-scroll"><table><thead><tr>'
        + "".join(f"<th>{esc(x)}</th>" for x in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{esc(x)}</td>" for x in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def source(path, line):
    return f'<a href="{STAGED}{path}#L{line}">{esc(path)}:{line}</a>'


def figure(fig, name, caption):
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    svg = buffer.getvalue()
    asset = REPORTS / "weight-reading-2026-11-07-assets" / name
    asset.parent.mkdir(exist_ok=True)
    asset.write_text(svg)
    # Matplotlib reuses group IDs across independent figures. Namespace every
    # embedded SVG's IDs and references so the combined document stays valid.
    prefix = Path(name).stem
    ids = re.findall(r'id="([^"]+)"', svg)
    for element_id in ids:
        new_id = prefix + "-" + element_id
        svg = svg.replace(f'id="{element_id}"', f'id="{new_id}"')
        svg = svg.replace(f'href="#{element_id}"', f'href="#{new_id}"')
        svg = svg.replace(f"url(#{element_id})", f"url(#{new_id})")
    return "<figure>" + svg[svg.index("<svg") :] + f"<figcaption>{caption}</figcaption></figure>"


def main():
    audit = json.loads((DATA / "tensor_audit.json").read_text())
    control = json.loads((DATA / "independent_controls.json").read_text())
    checkpoints = audit["checkpoints"]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "casmi-weight-reading-2026-11-07",
            "figure.facecolor": "#111a26",
            "axes.facecolor": "#111a26",
            "text.color": "#dbe7ef",
            "axes.labelcolor": "#c4d3df",
            "axes.edgecolor": "#708498",
            "xtick.color": "#aab9c7",
            "ytick.color": "#aab9c7",
        }
    )
    frequency = control["frequency"]
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    for name, color in [("peak_mass", "#63d0e5"), ("neutral_loss", "#f5b27d"), ("precursor", "#b89aff")]:
        v = frequency[name]
        ax.semilogx(
            v["periods_da"], np.array(v["energy_fraction"]) * 100, label=name.replace("_", " "), color=color
        )
    ax.axvline(1.0011299964, color="#a2a8ae", ls="--", lw=1)
    ax.set(xlabel="Analytic Fourier period (Da), logarithmic axis", ylabel="Input weight energy (%)")
    ax.legend(frameon=False)
    frequency_fig = figure(
        fig,
        "frequency.svg",
        "First-layer squared weight norms grouped by sine/cosine frequency. These are weights, not observed feature importance or response to a mass perturbation.",
    )

    frag = control["cross_frag_in"]
    coordinates = np.array(frag["top_singular_row_coordinates"])
    grid = coordinates[1:31].reshape(3, 10)
    fig, ax = plt.subplots(figsize=(9.2, 2.7))
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-3.2, vmax=3.2, aspect="auto")
    ax.set(
        yticks=range(3),
        yticklabels=["0 cuts", "1 cut", "2 cuts"],
        xticks=range(10),
        xticklabels=[f"{h:+d}/{d}" for h in range(-2, 3) for d in range(2)],
        xlabel="Hydrogen shift / ion-delta slot",
    )
    for y in range(3):
        for x in range(10):
            ax.text(
                x,
                y,
                f"{grid[y, x]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(grid[y, x]) > 2.1 else "#18232a",
            )
    fig.colorbar(im, ax=ax, label="First component coordinate", shrink=0.8)
    fragment_fig = figure(
        fig,
        "fragment-codes.svg",
        "Coordinates of each reachable code along the leading singular direction. Its sign is arbitrary and is not a preference or final score. Reserved three-cut rows are omitted; code 0 is shown separately in the text.",
    )

    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    for label, v, color in [
        ("raw item output", control["forward_item_out"], "#63d0e5"),
        ("row-centered item output", control["forward_item_out"]["centered"], "#f5b27d"),
    ]:
        e = np.square(v["singular_values"])
        ax.plot(np.arange(1, len(e) + 1), np.cumsum(e) / e.sum() * 100, label=label, color=color)
    ax.set(
        xlabel="Number of singular directions", ylabel="Cumulative squared weight energy (%)", ylim=(0, 102)
    )
    ax.legend(frameon=False)
    output_fig = figure(
        fig,
        "item-output.svg",
        "Centering separates a shared fragment-propensity channel from ion-type contrasts. It does not remove a harmless gauge: the actual normalization spans fragments.",
    )

    inventory = []
    for path, checkpoint in checkpoints.items():
        for name, t in checkpoint["tensors"].items():
            summary = {k: v for k, v in t.items() if k not in {"rows", "cols", "spectrum", "values"}}
            if "values" in t and t["n"] <= 144:
                summary["complete_values"] = t["values"]
            if "spectrum" in t:
                summary["spectrum_summary"] = {
                    k: v for k, v in t["spectrum"].items() if k != "singular_values"
                }
            inventory.append({"checkpoint": path, "name": name, **summary})
    tree_path = DATA / "tree_controls.json"
    tree = json.loads(tree_path.read_text()) if tree_path.exists() else None
    training = json.loads((DATA / "training_controls.json").read_text())
    endpoints = json.loads((DATA / "endpoint_controls.json").read_text())
    evidence = {
        "audit_created_utc": audit["created_utc"],
        "audit_script_sha256": audit["script_sha256"],
        "renderer_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "controls": control,
        "inventory": inventory,
        "tree_controls": tree,
        "training_controls": training,
        "endpoint_controls": endpoints,
        "goodfire_source": {
            "url": "https://already-clean.goodfire.com/essay.md",
            "sha256": hashlib.sha256((DATA / "goodfire-essay.md").read_bytes()).hexdigest(),
            "words": len((DATA / "goodfire-essay.md").read_text().split()),
        },
        "reviews": {
            "weight_only": "Independent tensor reading and float64 matrix controls completed without implementation or prior-results access.",
            "semantic_redteam": "Frozen W1 coordinate semantics checked after predictions; corrected hypotheses retained in report.",
            "fresh_subreview": "Original and expanded artifact passes independently reviewed; no material defect found. Scalar-completeness finding accepted: all tags now retained.",
            "browser_validation": "Dark colors, five SVGs and 665 tensor entries inspected in a background browser; filter and lazy detail expansion exercised.",
        },
        "checkpoint_metadata": {
            p: {k: v for k, v in c.items() if k not in {"tensors", "derived"}} for p, c in checkpoints.items()
        },
    }
    (REPORTS / "weight-reading-2026-11-07-evidence.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n"
    )

    roles = [
        "Research inverse",
        "Submitted incumbent inverse",
        "Submitted incumbent forward",
        "Submitted forward readout (5 folds)",
    ]
    checkpoint_table = table(
        ["Role", "Checkpoint", "Floating coordinates", "Saved step", "SHA-256"],
        [
            [
                roles[i],
                p,
                f"{c['floating_coordinates']:,}",
                c["step"] if c["step"] is not None else "not recorded",
                c["sha256"],
            ]
            for i, (p, c) in enumerate(checkpoints.items())
        ],
    )
    peaks = frequency["peak_mass"]
    peak_table = table(
        ["Frequency index", "Period (Da)", "Peak-mass energy", "Neutral-loss energy", "Precursor energy"],
        [
            [
                i,
                f"{peaks['periods_da'][i]:.8g}",
                *[
                    f"{frequency[n]['energy_fraction'][i] * 100:.2f}%"
                    for n in ["peak_mass", "neutral_loss", "precursor"]
                ],
            ]
            for i in [30, 11, 27, 13, 20, 18, 41, 42, 23]
        ],
    )
    formula = control["formula_count_presence"]
    formula_table = table(
        ["Element", "Count-column norm", "Presence-column norm", "Column cosine"],
        [
            [
                el,
                f"{formula['count_norms'][i]:.3f}",
                f"{formula['presence_norms'][i]:.3f}",
                f"{formula['paired_cosines'][i]:+.3f}",
            ]
            for i, el in enumerate(formula["elements"])
        ],
    )
    calibration = control["calibration"]
    calibration_table = table(
        ["Domain", "Width (ppm)", "Offset: negative (ppm)", "Offset: positive (ppm)", "Recipe scope"],
        [
            [
                d,
                f"{calibration['sigma_ppm'][i]:.4f}",
                *[f"{v:+.4f}" for v in calibration["offset_ppm_negative_positive"][i]],
                "included high-resolution domain" if i < 4 else "excluded by high_res_only",
            ]
            for i, d in enumerate(calibration["domain_order"])
        ],
    )
    fold_table = table(
        [
            "Fold",
            "Middle-matrix top singular energy",
            "Score-vector energy along that direction",
            "Input-2 column norm",
            "Likelihood residual a",
        ],
        [
            [
                r["fold"],
                f"{r['top1_energy_fraction'] * 100:.2f}%",
                f"{r['score_energy_in_top_left_singular_vector'] * 100:.2f}%",
                f"{r['h0_column_norms'][2]:.3f}",
                f"{r['a']:.4f}",
            ]
            for r in control["readout_folds"]
        ],
    )
    projection_table = table(
        ["Linear map", "Participation rank", "Energy-entropy rank", "Directions for 90% / 99% energy"],
        [
            [
                label,
                f"{v['participation_rank']:.3f}",
                f"{v['energy_entropy_rank']:.3f}",
                f"{v['rank_at_90pct_energy']} / {v['rank_at_99pct_energy']}",
            ]
            for label, v in [
                (
                    "Spectrum output",
                    control["compatible_projection_product"]["components"]["spec.out.weight"],
                ),
                ("Molecule output", control["compatible_projection_product"]["components"]["mol.out.weight"]),
                ("Spectrum-transpose × molecule", control["compatible_projection_product"]),
            ]
        ],
    )
    active_centered = frag["active_rows_centered"]

    body = f"""
<header><p class="eyebrow">CASMI · checkpoint reading · 7 November 2026</p>
<h1>What the learned weights reveal</h1>
<p class="lead">The clearest patterns are a repeated near-1-Da mass representation, a small set of fragment-code directions,
and a forward readout organized around candidate-relative peak evidence. The weights reveal structure;
they do not establish which molecules fail or which component limits leaderboard performance.
Saved logs add a late overfitting signal in forward EMA density, while several inverse raw ranking metrics keep improving.</p>
<p>Scope: the selected neural checkpoints and readout, plus direct tree-weight inspection when included below.
No training, model forward passes, activation collection, weight edits or new ranking evaluation.</p></header>
<nav><a href="#mass">Mass representation</a><a href="#fragments">Fragment evidence</a><a href="#readout">Learned readout</a>
<a href="#forward">Forward model</a><a href="#capacity">Capacity</a><a href="#training">Overfitting</a><a href="#recursive">Recursive generalization</a><a href="#redteam">Red team</a><a href="#next">Next tests</a><a href="#inventory">Tensor explorer</a></nav>

<section><h2>How this was read</h2>
<p>The lead loaded every tensor from the four checkpoints and read substantial raw numeric slices, complete small tables,
column-norm profiles, and matrix geometry. An independent reader inspected weights without implementation, configs, old analyses or results.
Ten predictions were saved before a separate reviewer revealed narrow coordinate meanings from the frozen W1 source.
The lead did not open model implementation. Project overview documentation had already been read, so this is weight-first, not fully blind.</p>
<p>The November 3 weight-space analysis was located but not opened. Its conclusions did not guide this pass.
All calculations were bounded static artifact inspection, with two CPU threads and no model execution.
The report retains wrong predictions and mathematical counterexamples, rather than treating every conspicuous tensor as a defect.</p>
<p>I read the complete <a href="https://rikiyat.github.io/blog/weight-space-programming/">weight-space programming article</a>.
Its examples motivate direct tensor reading, matrix composition and explicit predictions. The article also reports a failed weights-only
behavioral distinction and unsuccessful capability edits. That makes independent controls essential here. This audit is not a replication
of its benchmark, and its successful edits are not evidence that CASMI has a similarly removable obstruction.</p>
<p>Checkpoint scope was resolved independently: W1 remains the best recorded submitted system; mined8x is a selected research inverse,
not a newly adopted submitted system. Pending forward-v4 work has no efficacy result and was not substituted for the incumbent.</p>
{checkpoint_table}
<p class="small">The two inverse artifacts record EMA weights at steps 6156 and 5130. Checkpoint metadata does not bind a common initializer.
Their differences below are endpoint differences, not measured training updates. The staged W1 manifest is
<a href="../data/kaggle/casmi-overlay-v10-guided/casmi-overlay.json">casmi-overlay.json</a>.
Coordinate semantics were checked against that staged source. The old checkpoints lack a complete training-source hash binding;
matching saved names/shapes supports applying those layouts to the research inverse but does not prove byte-identical training source.</p></section>

<section id="mass"><h2>1. The inverse has a repeated near-1-Da mass representation</h2>
<p><b>Observed in weights.</b> The 384×258 peak-input map contains four 64-column energy profiles with correlations of .898–.985.
The recurring maximum is index 30 in each bank: columns 30, 94, 158 and 222 have norms 3.1563, 2.9782, 3.1064 and 2.9269.
The precursor-conditioning map repeats the maximum at columns 30 and 94, with norms 5.6901 and 5.7547.</p>
<p>These are not copies of the same feature vector. Corresponding-column cosine means are .0168 between the first two banks,
.0035 between the first and third, and .0011 between the third and fourth. The same scales are selected while the representation directions differ.</p>
<p><b>Schema revealed afterward.</b> The banks are sine/cosine encodings of peak m/z and precursor-minus-peak m/z;
the conditioning map contains precursor sine/cosine. Index 30 corresponds to a period of 1.00113 Da on the analytic .001-to-2000-Da grid.
References: {source("inverse/model.py", 110)}, {source("inverse/model.py", 157)}.</p>
{frequency_fig}{peak_table}
<p><b>Interpretation.</b> The model is equipped with strong nominal-mass/mass-defect phase features shared across peaks, losses and precursor.
That is consistent with recognizing chemically plausible mass families. The precursor also retains substantial weight energy at broad periods,
so this is not exclusively a fractional-mass detector. Index 30 accounts for 8.03%, 9.65% and 9.50% of the respective Fourier-bank energies;
it is the largest individual frequency, not a majority of the representation.</p>
<p><b>What could go wrong.</b> A learned dependence on mass phase could react to systematic calibration shifts, adduct handling,
or acquisition-specific rounding. An alternative explanation for the sharp preferences is the training mass distribution or preprocessing,
rather than a universal chemical circuit. Other periods and later nonlinear layers prevent inferring a 1-Da alias or loss of exact-mass resolution.</p>
<p>The submitted inverse has almost the same frequency-energy profile: index 30 accounts for 7.99% of peak-mass energy and 9.77% of loss energy.
This descriptive agreement does not constitute an independent replication; the artifacts have shared training context.</p></section>

<section id="fragments"><h2>2. Fragment codes form a small, structured dictionary</h2>
<p><b>Observed.</b> The inverse's 41×256 fragment-code embedding has top-singular energy 58.54%; its first four directions hold 93.66%.
Its participation rank is 2.357 and energy-entropy rank 3.476. Centering reachable rows 0–30 leaves an energy-entropy rank of
{
        active_centered[
            "energy_entropy_rank"
        ]:.3f}; the concentration is not explained by reserved zero rows or a shared offset alone.</p>
<p>The common row mean accounts for only 6.90% of raw energy. The leading direction carries opposing code signs:
row 13 projects to −3.018 while row 30 projects to +3.130. Code 0 projects to +.626.
This is a genuine small collection of contrast directions, although not an identified final scoring rule.</p>
{fragment_fig}
<p><b>After semantic checking.</b> Codes combine cut count, hydrogen shift −2…+2 and one of two ion-delta slots.
Slot 0 is protonation/deprotonation; slot 1 is the adduct carrier and can be physically redundant with slot 0.
The weight pattern distinguishes particular combinations, not simply fewer cuts versus more cuts.
For example one-cut/−1-H codes have negative first-component coordinates, whereas two-cut/+1-H codes have positive coordinates;
two-cut/0-H codes are near zero. The component sign is arbitrary, and intervening processing means positive does not mean preferred.</p>
<p>The first prediction of a broadly ordinal support axis was too simple. The weights support a compact categorical evidence dictionary,
with distinct treatment of combinations; they do not establish a monotone fragmentation-cost penalty or a named chemical reaction detector.</p>
<p><b>Apparent failure rejected.</b> Rows 31–40 are exactly zero in both inverses. They are three-cut codes, while W1 uses at most two cuts,
and the embedding starts at zero. They are unreachable reserves under that recipe, not evidence of failed learning.
Sources: {source("inverse/fragments.py", 193)}, {source("inverse/annotate.py", 65)}, {
        source("inverse/model.py", 363)
    }.</p>
<p><b>Risk worth testing.</b> Similar code vectors could make the direct code channel insufficient for certain same-formula competitors,
especially when matched fragments are ambiguous. But continuous fragment/complement states and later attention also carry structure;
the categorical matrix alone cannot establish an information bottleneck in the whole model.</p></section>

<section><h2>3. A conspicuous annotation channel is mass error, with a scale correction</h2>
<p>Column 69 of the 256×70 annotation map has norm 9.3488, versus 3.9133 for the next-largest column.
It holds 21.04% of that matrix's squared weight norm. Its influence is spread across many output coordinates;
this is not one isolated enormous scalar. The column mean is −.00422 and the maximum absolute entry is about 1.579.</p>
<p>The frozen prediction was a quality/mass/error scalar. The schema confirms signed mass error: the stored annotation uses 0.1-ppm units,
then divides by 100, so the projected input is error_ppm / 10. The effective column norm per ppm is therefore .9349,
not 9.3488. References: {source("inverse/annotate.py", 118)}, {source("inverse/model.py", 293)}.</p>
<p>This is evidence of a substantial learned mass-consistency channel. Calling it a harmful shortcut from the 21% number would ignore
units, covariance, downstream normalization and feature occurrence. Its sign at the final score is also unresolved.
The useful question is whether calibration shifts or incorrect formula assignments move same-formula margins through this channel.</p></section>

<section id="readout"><h2>4. The forward readout consistently routes through relative peak evidence</h2>
<p><b>Observed directly.</b> Across all five readout folds, the 32×32 middle matrix has one pronounced singular direction.
The final 32-coordinate score vector puts 96.40–98.62% of its squared norm along that matrix's leading left singular vector.
The first-layer input column 2 has the largest column norm in every fold. A score-oriented linear composition through the leading direction
also puts its largest absolute input coefficient on column 2 in every fold.</p>
{fold_table}
<p><b>Meaning revealed after the prediction.</b> Input 2 is tanh((candidate peak log-density − best candidate peak log-density) / 8).
It is zero for the best supported candidate at that peak and approaches −1 for poor support. Unsupported peaks receive −1.
It compares each candidate against the scored list at each retained peak, using gate-free density relative to uniform.</p>
<p>The other seven inputs encode absolute peak density (two transforms), candidate support fraction, relative peak mass, neutral-loss mass,
relative intensity and an isotope flag. The learned head has two GELU nonlinearities plus a separate likelihood residual;
peak contributions use normalized square-root intensity. The scalar likelihood coefficient remains positive at 1.1203–1.2043.
Sources: {source("forward/readout.py", 67)}, {source("forward/readout.py", 111)}, {
        source("forward/readout.py", 138)
    }.</p>
<p><b>Interpretation.</b> A consistent candidate-relative evidence direction is a much stronger weight-level finding than a generic low-rank warning.
The readout appears organized to combine peak deficits relative to competitors with absolute likelihood.
The signs of the purely linear matrix products favor increasing input 2 in every fold, but those products omit both GELUs:
they are neither input gradients nor proof of monotonic behavior.</p>
<p><b>Concrete vulnerabilities to investigate.</b> Adding a candidate can change the best density and support fraction, changing the inputs
for every existing candidate. Because the readout is nonlinear, score ordering need not remain invariant under list expansion.
The relative-density transform also compresses large negative gaps: a −24-log-unit gap maps to about −.995.
It may intentionally treat all very poor explanations alike, but cannot preserve the size of that gap in this input channel.
Absolute density and the likelihood residual retain additional information.</p>
<p>No candidate-list attack, saturation count or ranking regression was executed here. The finding motivates those tests;
it does not establish that current real failures are caused by list dependence or compression.</p></section>

<section id="forward"><h2>5. Forward weights separate fragment propensity from ion contrasts</h2>
<p>The 42×128 item-output matrix looks low rank before accounting for its shared row direction.
The mean row holds 44.68% of squared weight energy, and the leading right singular vector aligns .9987 with that mean.
Raw participation rank is 4.394; row-centered participation rank is 13.673. Centered energy-entropy rank is 19.939,
and 35 directions are needed for 99% of centered energy.</p>
{output_fig}
<p>The initial alternative that the common direction might cancel harmlessly was rejected by the independent semantic review.
The model caps logits per fragment, pools same-formula fragments, then normalizes across all valid formula/item entries in the spectrum.
A common shift across a fragment's 42 ion slots can change that fragment's abundance relative to other fragments.
It is therefore a meaningful propensity channel, not generally a removable softmax gauge.
Reference: {source("forward/model.py", 480)}.</p>
<p>A useful mechanistic reading is shared fragment propensity plus a richer set of ion-type contrasts.
Removing the common component would delete potentially useful abundance information. Conversely, if the actual hidden states concentrate
along it excessively, ion-type discrimination might be weak; that requires activations and paired interventions, not a raw SVD verdict.</p>
<p>The four pooling queries do not collapse in weight space: their norms are .790–.860, off-diagonal cosines range −.107 to +.204,
and participation rank is 3.753 out of four. Different query vectors could still produce similar attention maps on the actual atom states,
so this rejects only the claim of identical learned query directions.</p>

<h3>Count-versus-presence coding, not fragment-versus-complement</h3>
<p>The 32-column formula map splits into log1p(element count) and element-presence indicators.
The frozen prediction of fragment/complement halves was wrong. Paired columns for several common elements point against each other,
while Si/B and some other pairs point in the same direction. Source: {source("forward/model.py", 357)}.</p>
{formula_table}
<p>The form W_count×log1p(count) + W_presence×presence allows a distinct jump when an element first appears plus a separate response
to additional copies. Opposing columns can encode that distinction; this is richer than a single raw-count feature.
However, when counts only take values 0 or 1, log1p(count) equals log(2)×presence, so the separate weights are not identifiable from those inputs.
Positive alignment for rare elements may reflect correlated inputs rather than an interpretable chemical preference.
Small Na/K columns do not prove the model fails on sodium/potassium chemistry; their occurrence and alternate adduct paths remain unknown.</p>

<h3>Measurement calibration distinguishes the trained high-resolution domains</h3>
{calibration_table}
<p>The absolute width is .000275975 Da. The staged model combines it in quadrature with the domain-specific ppm width.
At m/z 100, total widths for timstof/qtof/orbitrap/itft are approximately .000992/.001101/.000328/.000349 Da;
at m/z 500 they are .004772/.005337/.000932/.001107 Da. These are modeled density widths, not independently measured instrument errors.</p>
<p>The last four domains retain exactly zero offsets and log(4) ppm widths. The recipe excludes these domains, explaining the pattern.
This does not establish a competition-domain failure. Broader timstof/qtof widths could reflect measurement noise, heterogeneous supervision,
or accommodation of imperfect ion hypotheses; weights alone cannot distinguish these explanations.
References: {source("forward/model.py", 505)}, {source("data/domains.py", 7)}.</p></section>

<section id="capacity"><h2>6. Capacity and numerical health: useful constraints, no diagnosed global bottleneck</h2>
<p>The research inverse stores 37,969,738 floating coordinates. The fingerprint path accounts for 19,407,104 (51.11%);
the spectrum path 11,307,392 (29.78%); graph path 4,754,888 (12.52%); cross path 2,368,769 (6.24%).
The molecular output projection contributes another 131,584 coordinates, with one final retrieval-scale scalar.
The forward stores 6,614,544, and the five-fold readout 6,890.
Parameter allocation says where capacity and checkpoint storage sit, not which path dominates predictions or compute time.</p>
{projection_table}
<p>The compatible projection product has concentrated energy despite a nominal 512-dimensional embedding.
It takes 53 directions for 90% energy and 92 for 99%. That is anisotropic learned metric geometry, not evidence of a 40-dimensional
activation representation or a hard retrieval-capacity limit. Preceding nonlinear states, layer normalization, biases and output normalization matter.
The two output bias norms are .702 and .981; they cannot be ignored when reasoning about the full similarity.</p>
<p>Several forward fusion branches have much smaller raw input weight energy. The seven 256-column blocks in the first fragment MLP hold
[193.775, 213.887, 182.725, 162.498, 35.620, 12.753, 134.893] squared weight units.
Without their input covariance, this cannot establish ignored evidence. It suggests measuring branch contribution before reallocating capacity.</p>
<p>All floating tensors in all four artifacts are finite. No complete floating tensor is zero. The inverse MLPs show no single massive norm-product neuron:
their top ten neurons account for about 1.2–1.4% of the spectrum MLP norm-product sums and 2.1–2.3% in graph/cross blocks.
The largest 12 final cross-score coefficients hold only 10.15% of that row's squared norm.
These checks find no obvious single-coordinate obstruction. They do not rule out dead activations, harmful distributed circuits or normalization problems.</p>
<p>Head-level pre-normalization Q/K norm ratios are modest, but the staged architecture normalizes Q/K vectors.
Consequently these ratios are not attention-temperature measurements. I do not assign specific chemical roles to heads from them.</p>
<p>Graph-distance and bond-bias endpoint cosines are .99819/.99775 between the two inverse checkpoints, while peak-input cosine is .57107,
annotation-input cosine .38983 and the second fingerprint map cosine .21445.
Some coordinate structure is retained while other maps differ greatly. Without a bound initializer these are not a localization of what made the research model better.</p></section>

<section id="trees"><h2>7. Submitted ranker tree weights</h2>
<div id="tree-content">{tree_section(tree)}</div></section>

<section id="training"><h2>8. Overfitting: inspect the trajectories, not just the weights</h2>
{training_section(training, endpoints)}</section>

<section id="recursive"><h2>9. Recursive generalization: an explicit test, not a label for mixed weights</h2>
<p>I read Goodfire's complete 27,084-word essay, including its appendix and figure descriptions.
Its working hypothesis is that some apparently mixed neurons grow through locally related extensions, with branches extending again.
That is a developmental claim about shared mechanisms, not a synonym for low rank, broad feature reuse or delayed generalization.
The essay explicitly leaves parts of that hypothesis unresolved. Its reported neuron-cleanliness percentages are not transferred to CASMI.
<a href="https://already-clean.goodfire.com/">Neural Networks Are Already Clean</a>.</p>
<p><b>Finding for these checkpoints: not established.</b> The three audited run directories retain best.pt and last.pt;
none retains a dense series of intermediate checkpoints. There are no native-neuron response trajectories in the artifacts inspected here.
Two within-run EMA endpoints can show parameter drift; they cannot reveal the order in which a neuron's semantic responses branched.
Scalar learning curves cannot supply that missing information.</p>
<p>The CASMI weights do offer concrete reusable mechanisms to investigate: a common mass-frequency scale across peaks, losses and precursor;
fragment-code contrast directions reused across cut/shift combinations; and a readout built around relative peak deficits across candidates.
These are more specific than labels such as “alkaloid neuron.” None is yet an identified native neuron's developmental history.</p>
<p>One exact local example shows why composition must not be mistaken for branching. In formula-map coordinate 0,
the sulfur-count coefficient is about +.928 and the sulfur-presence coefficient −.484.
The isolated sulfur contribution is therefore .928×log1p(S)−.484×presence(S): approximately +.159 for one sulfur and +.535 for two.
That is a learned count/presence distinction in an affine coordinate. Other element inputs and downstream layers remain;
it is neither a proven sulfur detector nor evidence that the coordinate acquired a new semantic branch during training.</p>
<p>A discriminating CASMI study would follow fixed native FFN units across same-run checkpoints, record strong positive and negative
preactivations, and trace the inputs and downstream readers on chemistry-matched examples. Before looking at the next checkpoint,
predict which neighboring mass/loss or local-structure cases should be added and which near misses should remain excluded.
Use identity-disjoint molecules and acquisition controls; verify that any apparent branch reaches a downstream reader.
An endpoint SVD or a list of top examples would not settle the temporal claim.</p>
<p>Overfitting and branching are separate questions. A run can fit its training objective increasingly well without its neurons having acquired
new semantic offshoots; conversely, useful mechanism reuse need not worsen validation. The forward likelihood drift does not diagnose
recursive-generalization failure or establish a reason to suppress broad neurons. No new training or activation experiment was launched.</p></section>

<section id="redteam"><h2>10. Red team: conclusions that did not survive</h2>
{
        table(
            ["Candidate explanation", "Adversarial check", "Disposition"],
            [
                [
                    "Zero fragment rows mean unlearned chemistry",
                    "Rows 31–40 are unreachable three-cut reserves under the selected two-cut recipe",
                    "Rejected",
                ],
                [
                    "Paired formula halves compare fragment/complement",
                    "Frozen schema is count/presence; original prediction preserved",
                    "Falsified",
                ],
                [
                    "Shared forward output is a harmless gauge",
                    "Across-fragment normalization and pre-normalization cap make shared propensity functional",
                    "Rejected",
                ],
                [
                    "42-way ion output has collapsed",
                    "Centered matrix retains much richer spectrum; hidden-state contribution unknown",
                    "Not established",
                ],
                [
                    "Large annotation weight proves a shortcut",
                    "Mass-error input has a 10-ppm scale; covariance and nonlinear paths unknown",
                    "Not established",
                ],
                [
                    "Near-1-Da preference means exact-mass aliasing",
                    "Many other periods carry energy; nonlinear and annotation routes remain",
                    "Not established",
                ],
                [
                    "Readout is a rank-one linear model",
                    "Two GELUs plus likelihood residual invalidate linear collapse",
                    "Rejected",
                ],
                [
                    "Similar head norms establish healthy attention",
                    "Q/K normalization and state distributions determine function",
                    "Rejected",
                ],
                [
                    "Checkpoint differences locate improvement",
                    "Saved metadata does not establish aligned initial states or a controlled contrast",
                    "Rejected",
                ],
                [
                    "Weight observations identify failed molecule classes",
                    "No per-query labels, predictions or activation evidence were inspected for this inference",
                    "Unsupported",
                ],
            ],
        )
    }
<p>The independent reader reproduced the key SVDs in float64 and separated common-row effects from categorical contrasts.
The separate reviewer checked coordinate semantics in the frozen W1 source after predictions were recorded.
Accepted corrections are incorporated above. No weight-supported surgical edit or proven behavioral bottleneck emerged.</p>
<p id="final-review"><b>Fresh sub-review completed.</b> A separate read-only reviewer checked both the original and expanded report.
It independently reproduced key tensor calculations, decoded the saved event trajectories, and checked hashes, endpoint arithmetic,
the sulfur example, dark CSS/SVG backgrounds and local targets. No material quantitative or semantic defect was found.
One minor traceability finding was accepted: the telemetry reader originally filtered scalar tags despite saying “all.”
It now retains every scalar tag: 36/36 for v3_frag, 72/72 for mined8x and 41/41 for forward.
The quoted training/validation points were unchanged. The lead separately checked the dark report in a real background browser,
including the 665-entry tensor filter and lazy numeric expansion. Activation-level mechanisms and outer ranking remain untested.</p></section>

<section id="next"><h2>11. The next tests, in order of diagnostic value</h2>
<p>These are proposed discriminating tests, not completed experiments or a request to launch training.</p>
{
        table(
            ["Priority", "Hypothesis", "Decisive comparison and readout"],
            [
                [
                    "1",
                    "Candidate-relative readout is sensitive to pool composition",
                    "Freeze queries, scored candidates and checkpoints; add/remove controlled distractors without removing truth. Recompute readout only. Measure existing-candidate pairwise reversals, present-truth expected-tie RR@25, candidate support fractions and relative-density saturation; report all queries and present-truth subset separately.",
                ],
                [
                    "2",
                    "Mass-consistency channel drives calibration sensitivity",
                    "Matched plausible ppm offsets, with formula annotations recomputed consistently; compare total response against an ann69-only diagnostic intervention. Measure same-formula truth margins and support-stratified rescues/losses. Neither intervention alone proves physical causality.",
                ],
                [
                    "3",
                    "Shared fragment propensity crowds out useful ion contrasts",
                    "Collect activation-weighted shared/centered output contributions. Perturb each component independently on a development panel; preserve cap and global normalization. Check peak evidence and same-formula ranking, not just likelihood.",
                ],
                [
                    "4",
                    "Compact fragment dictionary is insufficient on ambiguous matches",
                    "Measure occurrence-weighted code geometry, ambiguity and final margin by matched code family. Preserve continuous fragment-state paths in controls. Separate occurrence scarcity from representational insufficiency.",
                ],
                [
                    "5",
                    "A large fingerprint path or weak raw branch wastes capacity",
                    "Activation covariance and contribution measurements first; only then specify a full justified capacity-reallocation or compression contrast. Parameter count and raw norm do not establish latency or ranking bottlenecks.",
                ],
            ],
        )
    }
<p>Any subsequent model work must follow the validation contract and mlq admission, with frozen query/identity lists, candidate hashes,
checkpoint/source bindings and selection boundaries. Conditional fixed-pool ranking, retrieval recall and full-chain performance answer different questions.
This audit supplies no new leaderboard or outer-generalization claim.</p></section>

<section><h2>Reproduce and inspect</h2>
<p><a href="weight-reading-2026-11-07-evidence.json">Portable numerical evidence</a> includes checkpoint hashes, compact tensor excerpts,
independent matrix controls and learned geometry. Full per-tensor statistics remain in
<a href="../data/tmp/weight_reading_20261107/tensor_audit.json">tensor_audit.json</a>.
<a href="../docs/history/weight-reading-predictions-2026-11-07.md">Frozen predictions</a> and the
<a href="../docs/history/weight-reading-protocol-2026-11-07.md">protocol</a> preserve order and scope.</p>
<pre>.venv/bin/python scripts/weight_reading.py --out data/tmp/weight_reading_20261107 \\
  runs/inverse/v3_mined8x/best.pt runs/inverse/v3_frag/best.pt \\
  runs/forward/v2/best.pt data/models/readout_fwd_v2_g.pt
.venv/bin/python scripts/weight_reading_controls.py
.venv/bin/python scripts/weight_reading_trees.py
.venv/bin/python scripts/weight_reading_training.py
.venv/bin/python scripts/weight_reading_endpoints.py
uv run --no-project --with matplotlib python scripts/render_weight_reading.py</pre>
<p>Stable rank is sum(s²)/max(s²). Participation rank is sum(s²)²/sum(s⁴).
Energy-entropy rank is exp(−sum(p log p)), p=s²/sum(s²). These describe weight spectra; none is the algebraic rank or activation rank.
Exact float64 small-matrix controls provide the principal quoted geometry; the inventory's float32 summaries may differ in last digits.</p>
<p>The report and plots are generated without importing CASMI model code. Figures are also saved as standalone SVG files.
Existing workspace work and checkpoint bytes were preserved; the audit changes no model behavior.</p></section>

<section id="inventory"><h2>Tensor explorer</h2>
<p>All saved tensors across four checkpoints. Each entry exposes numeric summaries and indexed raw excerpts.
Excerpts combine the first rows/columns with high-energy rows/columns and are intentionally not a representative sample of all coordinates.
Small tables up to 144 coordinates are included in full. The full binary tensors remain the ground truth.</p>
<label for="search">Filter checkpoint or tensor name</label><input id="search" type="search" placeholder="e.g. ann_in, item_out, spec.layers.0">
<p id="count" class="small"></p><div id="tensors"></div>
<noscript>Enable JavaScript for the tensor explorer. All narrative findings, tables and figures above remain visible without it.</noscript></section>
<footer>Evidence scope: static learned-weight analysis. Independent weight-only review, adversarial semantic review, and final artifact sub-review are separate stages.</footer>
"""
    payload = json.dumps(inventory, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    document = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CASMI learned-weight reading · 2026-11-07</title><style>
:root{color-scheme:dark;--ink:#dbe7ef;--muted:#aab9c7;--line:#2c3a49;--accent:#63d0e5}
*{box-sizing:border-box}body{margin:0;background:#080f17;color:var(--ink);font:16px/1.65 system-ui,sans-serif}
main{max-width:1120px;margin:auto;background:#111a26;padding:48px 58px}header{border-bottom:3px solid var(--accent);padding-bottom:24px}
h1{font-size:clamp(32px,5vw,48px);line-height:1.15;letter-spacing:-1px;margin:12px 0 22px}h2{font-size:27px;line-height:1.3;margin-top:0}h3{font-size:21px;margin-top:32px}
p{max-width:96ch}.lead{font-size:21px;line-height:1.55}.eyebrow{color:var(--accent);text-transform:uppercase;letter-spacing:.12em;font-size:12px;font-weight:700}
section{padding:32px 0;border-bottom:1px solid var(--line);scroll-margin-top:20px}nav{display:flex;flex-wrap:wrap;gap:10px 22px;padding:22px 0;font-size:14px}
a{color:var(--accent);text-underline-offset:3px}.small,figcaption,footer{font-size:13px;color:var(--muted)}table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.5}
th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{background:#192838}td:last-child{overflow-wrap:anywhere}
.table-scroll{overflow:auto;margin:22px 0}figure{margin:26px 0}figure svg{max-width:100%;height:auto}figcaption{padding-top:8px}
pre{background:#0d1520;border:1px solid var(--line);border-radius:6px;overflow:auto;padding:16px;font-size:12px;line-height:1.6;white-space:pre-wrap;overflow-wrap:anywhere}
details{border-bottom:1px solid var(--line);font-size:13px}summary{cursor:pointer;padding:12px 0;font-family:ui-monospace,monospace}details pre{max-height:420px;overflow:auto}
label{display:block;font-size:13px;font-weight:600}input{display:block;width:100%;margin:8px 0 18px;padding:12px;border:1px solid #526a80;border-radius:5px;background:#0d1520;color:var(--ink);font:inherit}
footer{padding-top:28px}@media(max-width:700px){main{padding:28px 20px}h2{font-size:23px}th,td{padding:8px}.lead{font-size:18px}}
@media print{body{background:#111a26}main{max-width:none;padding:0}nav,#inventory{display:none}section{break-inside:auto}figure{break-inside:avoid}}
</style><main>"""
        + body
        + "</main>"
        + f'<script id="inventory-data" type="application/json">{payload}</script>'
        + """<script>
const data=JSON.parse(document.getElementById('inventory-data').textContent), host=document.getElementById('tensors');
for(const t of data){const d=document.createElement('details'),s=document.createElement('summary');
s.textContent=t.checkpoint+' · '+t.name+' · ['+t.shape.join('×')+']';d.appendChild(s);d.dataset.key=(t.checkpoint+' '+t.name).toLowerCase();
d.addEventListener('toggle',()=>{if(d.open&&!d.dataset.loaded){const p=document.createElement('pre');p.textContent=JSON.stringify(t,null,2);d.appendChild(p);d.dataset.loaded='1'}});host.appendChild(d)}
const filter=()=>{let n=0;const q=document.getElementById('search').value.toLowerCase();for(const d of host.children){d.hidden=!d.dataset.key.includes(q);if(!d.hidden)n++}document.getElementById('count').textContent=n+' / '+data.length+' tensors'};
document.getElementById('search').addEventListener('input',filter);filter();
</script></html>"""
    )
    target = REPORTS / "weight-reading-2026-11-07.html"
    target.write_text(document)
    print(f"Wrote {target} ({target.stat().st_size:,} bytes)")
    print("sha256", hashlib.sha256(target.read_bytes()).hexdigest())


def training_section(training, endpoints):
    runs = training["runs"]

    def value(run, tag, step):
        return next(p["value"] for p in runs[run]["series"][tag] if p["step"] == step)

    def line(ax, run, tag, label, color, minimum=0):
        points = [p for p in runs[run]["series"][tag] if p["step"] >= minimum]
        ax.plot(
            [p["step"] for p in points],
            [p["value"] for p in points],
            label=label,
            color=color,
            marker="o" if len(points) < 10 else None,
            markersize=3,
        )

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    line(axes[0], "forward/v2", "train/nll_per_spectrum", "online training NLL", "#70d8c5", 4000)
    line(axes[1], "forward/v2", "val/ema_val_ll", "EMA validation LL", "#7ac9ff", 4000)
    line(axes[1], "forward/v2", "val/val_ll", "raw validation LL", "#f5b27d", 4000)
    for ax in axes:
        ax.axvline(5180, color="#9daabb", ls="--", lw=1)
        ax.set_xlabel("Training update")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Training NLL (lower is better)")
    axes[1].set_ylabel("Validation LL (higher is better)")
    fig.tight_layout()
    fwd_plot = figure(
        fig,
        "training-forward.svg",
        "Late forward-v2 telemetry, updates 4000 onward. Dashed line: selected EMA checkpoint at 5180. Separate y axes preserve each logged objective; a numerical train–validation gap is not computed. Full trajectories and all 43 validation records are in the evidence JSON.",
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, run, ema, raw, selected in [
        (axes[0], "inverse/v3_frag", "val/ema_val_mrr", "val/val_mrr", 5130),
        (axes[1], "inverse/v3_mined8x", "mrr_val_hard/inv", "raw_mrr_val_hard/inv", 6156),
    ]:
        line(ax, run, ema, "EMA joint MRR", "#7ac9ff")
        line(ax, run, raw, "raw joint MRR", "#f5b27d")
        ax.axvline(selected, color="#9daabb", ls="--", lw=1)
        ax.set(title=run.split("/")[-1], xlabel="Training update", ylabel="Historical validation midrank MRR")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    inv_plot = figure(
        fig,
        "training-inverse.svg",
        "All seven inverse validation evaluations. Left: ordinary held-out isomer panel. Right: hard-decoy panel. These are different candidate protocols, not comparable absolute performance levels. Both use historical untruncated midrank RR averaged over spectra.",
    )

    rows = []
    for run, tag, start, stop in [
        ("forward/v2", "train/nll_per_spectrum", 5100, 6300),
        ("forward/v2", "val/ema_val_ll", 5180, 6364),
        ("forward/v2", "val/val_ll", 5032, 6364),
        ("forward/v2", "val/val_ll", 5180, 6364),
        ("inverse/v3_frag", "val/ema_val_mrr", 5130, 7182),
        ("inverse/v3_frag", "val/val_mrr", 5130, 7182),
        ("inverse/v3_mined8x", "mrr_val_hard/inv", 6156, 7182),
        ("inverse/v3_mined8x", "raw_mrr_val_hard/inv", 6156, 7182),
    ]:
        a, b = value(run, tag, start), value(run, tag, stop)
        rows.append([run, tag, f"{a:.6f} @ {start}", f"{b:.6f} @ {stop}", f"{b - a:+.6f}"])
    points = table(["Run", "Exact scalar tag", "Reference", "Final", "Change"], rows)
    drift_rows = [
        [run, f"{r['best_step']} → {r['last_step']}", label, f"{100 * g['relative_l2']:.2f}%"]
        for run, r in endpoints["runs"].items()
        for label, g in r["groups"].items()
    ]
    return f"""<p>The additional user request prompted a separate read of saved TensorBoard events after the weight-first hypotheses were frozen.
Each audited run has one event file, with no repeated scalar steps. The inverse runs each have seven validation records and 71 training records;
forward has 43 and 63. These are telemetry counts, not numbers of validation molecules.</p>
<p><b>Strongest overfitting signal: forward EMA density.</b> Online training NLL improves from .601670 at update 5100 to .556529 at 6300,
while EMA validation log-likelihood falls from −1.373019 at its selected update 5180 to −1.388463 at 6364.
That is a .015444 decline in the selected EMA objective despite continued training improvement.
It is a descriptive late overfitting signal, with unquantified sampling and checkpoint-selection uncertainty; it does not prove exact-example memorization.</p>
{fwd_plot}
<p><b>Raw forward behavior is noisier.</b> Its best logged LL is −1.388943 at 5032 and its final LL is −1.402040,
but raw LL at the selected EMA step 5180 is −1.406531, worse than the final value.
Choosing the favorable raw maximum and comparing it to the end overstates evidence for a sustained raw decline.
The full trace is better described as a noisy plateau. EMA explained intensity also changes only from .641274 to .640010 over 5180–6364.</p>
<p>These likelihood records measure the forward density objective. No forward ranking trajectory is saved here.
Neither poorer ranking, a particular chemistry failure, nor the cause of the drift follows from them.
Training NLL comes from online raw-model training batches; it is not an EMA evaluation on a training holdout,
and its numerical scale is not subtracted from validation LL.</p>
{points}
<p><b>The inverse does not support a blanket late-ranking-overfit claim.</b> For v3_frag, raw joint MRR improves by .008109
from the selected step to the end while EMA joint MRR declines by .002304. Raw cross MRR declines only in the last interval,
.766205 at 6156 to .763181 at 7182, while train cross loss falls .151311 at 6100 to .123910 at 7100.
That is localized late cross-head deterioration, not a global retrieval collapse.</p>
<p>For mined8x, EMA hard joint MRR loses .005376 after selection, while raw hard joint MRR is nearly flat (−.000535),
and raw hard cross MRR improves from .691709 to .695909. Several raw retrieval ranks keep improving.
Rising validation cross-entropy alongside improving ranks is compatible with increasing confidence or redistribution of margins;
it is not sufficient evidence that learned chemistry is being overwritten.</p>
{inv_plot}
<p>Inverse numbers in this section are historical <b>untruncated midrank RR averaged over spectra</b>, not expected-tie RR@25,
deployment MRR or new outer evaluation. val_mrr aliases the joint sum when the cross head exists;
regrouped mrr_val_hard/inv is the EMA joint alias. References: {source("inverse/train.py", 620)},
{source("inverse/train.py", 732)}, {source("joint/tb.py", 37)}. Earlier ABLATIONS overfitting claims concerning
v2 recipes or v3_hard8_e180w03 are not transferred to these v3 checkpoints.</p>
<details><summary>Within-run endpoint weight drift, best EMA → final EMA</summary>
{table(["Run", "Updates", "Weight group", "Relative Frobenius drift"], drift_rows)}
<p>Baseline EMA serialization order was checked independently, and count/shape equality plus equal saved configs were required.
The inverse lists contain 243 floating tensors, forward 140. This mapping is baseline-specific and does not apply automatically
to architectures with averaged floating buffers. All best/last hashes and per-tensor drift values are retained.</p></details>
<p>Late updates affect multiple weight groups. In forward, graph and other-head relative drift is about 10.59% and 11.02%,
versus 4.37% for condition weights. These are parameter changes, not percentages of a performance loss.
The absolute mass width falls by about 2.01%, while most ppm widths change little; there is no demonstrated catastrophic width collapse.
No group is established as the cause of validation drift, and the two inverse comparisons span different update intervals.</p>
<p>Event/config hashes, exact tag names, all scalar points and checkpoint inventories are included in the portable evidence JSON.
Gradient, noise/logit and measurement diagnostics are retained too; no tags are omitted from the scalar archive.
The event logs do not preserve per-query errors, evaluation population sizes, or an independent outer test of the selected-versus-final difference.</p>"""


def tree_section(tree):
    if tree is None:
        return "<p>Independent direct tree-weight inspection is in progress; no neural-only conclusion is attributed to the full submitted ranker.</p>"
    models = list(tree["models"].values())
    labels = ["Ordinary stage 1", "Guided stage 1", "Stage 2"]
    families = ["inverse", "forward", "database_prior", "analog", "generation_provenance"]
    rows = []
    for family in families:
        rows.append(
            [
                family.replace("_", " "),
                *[f"{100 * m['family_gain_share'].get(family, 0):.2f}%" for m in models],
            ]
        )
    rows.append(
        [
            "remaining families",
            *[f"{100 * (1 - sum(m['family_gain_share'].get(f, 0) for f in families)):.2f}%" for m in models],
        ]
    )
    roots = [
        [labels[i], f["path"], f["first_roots"][0]["feature"], f["first_roots"][0]["threshold"]]
        for i, m in enumerate(models)
        for f in m["folds"]
    ]
    raw_leaf = models[1]["folds"][0]["first_tree_raw"]["leaf_value"][:8]
    leaf_text = ", ".join(f"{v:+.8g}" for v in raw_leaf)
    return f"""<p>A second independent reader parsed all 15 saved LightGBM text files directly, including split features,
thresholds, gains and leaf weights. Each file contains 600 trees. Tree-count and array-length checks passed;
no predictions or fits were run. Feature families below use explicit name-based grouping, not source-derived causal categories.</p>
{table(["Training split-gain allocation", *labels], rows)}
<p>The forward readout and its aliases account for <b>54.53% of stage-2 training split gain</b>.
The largest individual features are fwd_readout_pct (27.17%), fwd_readout (23.06%) and fwd_readout_gap (3.96%).
The whole forward family ranges from 58.45% to 64.18% across folds. Every stage-2 first tree starts on fwd_readout_pct.</p>
<p>Guided stage 1 assigns 38.64% to cross-score aliases. xe_max_gap and xe_mean_gap alone account for 17.87% and 16.36%.
Its first tree starts on xe_max_gap in every fold. The ordinary and guided stage-1 models also devote substantial split gain to
database/popularity variables and analog scores. Guided-stage-1 examples are np_likeness (9.39%), log_pc_synonyms (6.85%),
guided_routes (4.39%) and guided_kind (2.08%).</p>
<p><b>Mechanistic implication.</b> The learned decision system combines spectral compatibility with database/popularity and generation-route information.
The trained trees give a concrete reason to stress candidate composition, novelty and route multiplicity alongside the neural readout.
That does not show that those inputs are spurious or that their use hurts unseen chemistry.</p>
<details><summary>Raw first-tree root thresholds, all folds</summary>{table(["Model", "Saved tree file", "Root feature", "Threshold"], roots)}</details>
<p>One direct raw extract: the first eight leaf weights in guided-stage-1 fold 0's first tree are
<code>{esc(leaf_text)}</code>. They are path-conditional increments; neither their sign nor magnitude is an unconditional rule about a molecule.</p>
<p><b>Limits.</b> Training gain is not percentage contribution to predictions or causal importance. Correlated score aliases can exchange gain,
folds are not independent replications, and first roots do not summarize all 600 trees.
All 15 SHA-256 hashes, family rules, first-tree leaf arrays, threshold samples and fold statistics are retained in the evidence JSON.
This direct tree inspection complements the neural weights without claiming a full-system behavioral evaluation.</p>"""


if __name__ == "__main__":
    main()
