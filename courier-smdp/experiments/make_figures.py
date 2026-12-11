"""Figures and tables of the report (plan P10).

Reads results/ only (never recomputes) and writes the figures (PDF) and LaTeX tables used in
docs/report/. The archives are pinned in REFERENCE (validated archives, journal RV); the
manifest records, for each figure and table, the archives it reads; for each archive, its git
hash, dirty flag and configuration digest; the SHA-256 of every file read; the provenance of the
learning analysis; the git hash of this script. No manual editing of figures.
Static figures for print: one-hue blue ramp for magnitudes, fixed
categorical order for series, distinct markers so that identity never rests on color alone.

F2 heat maps sigma x rho of D(i, ii) and of the gap of pi*_(i), per H (E1);
F3 gap of pi*_(i) and D(i, ii) as functions of sigma, one curve per rho, H = 60 (E1);
F4 mu*-mass of D(i, iii) by N and by the number of busy couriers, H = 60 (E1-d); F5 learning
curves (mean +- one-sample Student CI, median dashed, exact gap of the criterion dotted) and the
final gap of each of the 20 seeds with median, quartiles and the exact gap of the criterion,
trapped seeds marked (E2); F6 gap of pi*_(i), epochs A against B, and the exploratory
counterfactual of B without defer (R3, diagnostic); TAB1 sizes of the models (validation
archive); TAB2 final g: g*, baselines, learners (exact gap of the criterion, mean and CI, median
and quartiles, trapped seeds) (E2, E4); TAB3 value of defer (E3); TAB4 verdicts of H2 (E2).

Usage, from courier-smdp/:  python experiments/make_figures.py [--lang en]
(--lang en writes the same figures and tables with English labels into figures_en/ and
tables_en/, for the English report; the data and the computations are identical.)
"""

import argparse
import csv
import hashlib
import json
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.text import Text  # noqa: E402  (tick labels are localized at save time)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.archive import CODE_PATHS, git  # noqa: E402
from eval.bootstrap import paired_t_interval  # noqa: E402

REPORT = ROOT.parent / "docs" / "report"
PARSER = argparse.ArgumentParser(description="Figures and tables of the report.")
PARSER.add_argument("--lang", choices=["fr", "en"], default="fr")
LANG = PARSER.parse_args().lang
SUFFIX = "_en" if LANG == "en" else ""
FIGURES, TABLES = REPORT / f"figures{SUFFIX}", REPORT / f"tables{SUFFIX}"

# English versions (--lang en): the same data, labels only; replacements applied in this order
# to every text of a figure and every line of a table; no accented letter may remain.
ENGLISH = [
    ("écart de g(π̂) à g* (%)", "gap of g(π̂) to g* (%)"),
    (
        "écart (g(π) − g*)/g* (%),\névalué en A depuis x₀",
        "gap (g(π) − g*)/g* (%),\nevaluated in A from x₀",
    ),
    (
        "B, γ de A, sans « différer » (contrefactuel exploratoire)",
        "B, γ of A, without “defer” (exploratory counterfactual)",
    ),
    ("N (commandes en attente + livreurs occupés)", "N (waiting orders + busy couriers)"),
    ("livreurs occupés (avant la décision)", "busy couriers (before the decision)"),
    ("masse μ* du désaccord D(i, iii)", "μ*-mass of the disagreement D(i, iii)"),
    ("E1, H = 60 min : politiques optimales exactes", "E1, H = 60 min: exact optimal policies"),
    ("écart de π*(i) (% de g*)", "gap of π*(i) (% of g*)"),
    ("σ (CV du facteur de trajet)", "σ (CV of the travel factor)"),
    ("A (toutes les époques)", "A (all epochs)"),
    ("B, γ recalibré", "B, recalibrated γ"),
    ("B, γ de A", "B, γ of A"),
    ("scénario σ/ρ", "scenario σ/ρ"),
    ("écart final (%)", "final gap (%)"),
    ("(i) par décision", "(i) per decision"),
    ("(ii) temps physique", "(ii) physical time"),
    ("(iii) coût moyen", "(iii) average cost"),
    ("piégées", "trapped"),
    ("piégée", "trapped"),
    (
        r"écart exact de $\pi^*_{\text{critère}}$ (\%)",
        r"exact gap of $\pi^*_{\text{criterion}}$ (\%)",
    ),
    (r"écart moyen (\%)", r"mean gap (\%)"),
    (r"IC 95 \% (Student)", r"95\% CI (Student)"),
    (r"IC 95 \% apparié", r"paired 95\% CI"),
    ("médiane [Q1 ; Q3]", "median [Q1, Q3]"),
    (r"moyenne (\% de $g^*$)", r"mean (\% of $g^*$)"),
    ("non-infériorité", "non-inferiority"),
    ("(iii) meilleur", "(iii) better"),
    ("non établie", "not established"),
    ("établie", "established"),
    ("différence", "difference"),
    ("politique", "policy"),
    (") appris", ") learned"),
    ("borne inf. certifiée", "certified lower bound"),
    (r"$\mu^*$ époques sans affectation possible", r"$\mu^*$ epochs with no possible assignment"),
    (r"$\mu^*$ reports stricts", r"$\mu^*$ strict deferrals"),
    ("états de décision", "decision states"),
    ("états", "states"),
    ("couples", "pairs"),
    (" oui ", " yes "),
    (" non ", " no "),
    (" ; ", ", "),  # intervals: [a ; b] in French, [a, b] in English
]


def localize(text: str) -> str:
    """Text in the language of the run (French by default)."""
    if LANG == "fr":
        return text
    for french, translated in ENGLISH:
        text = text.replace(french, translated)
    leftover = [
        c
        for c in text
        if c in "«»"
        or (not c.isascii() and c.isalpha() and unicodedata.name(c, "").startswith("LATIN"))
    ]
    assert not leftover, f"untranslated label: {text!r}"
    return text


TEXTWIDTH_IN = 472.03 / 72.27  # \textwidth of the report (pt), figures are inserted at this width
TEXTHEIGHT_IN = 681.16 / 72.27  # \textheight of the report (pt): a figure and its caption fit
MIN_FONT_PT = 8.0  # smallest font of a figure once printed (figures are not rescaled)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1 to 4, fixed order
MARKERS = ["o", "s", "^", "D"]
TEXT, GRID = "#191919", "#d9d9d9"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
)
LEARNER_NAMES = {"i": "(i) par décision", "ii": "(ii) temps physique", "iii": "(iii) coût moyen"}
REFERENCE = {  # validated archives (journal RV1 to RV16), clean tree
    "validation": "validation/20261210-002212",  # 144f639
    "exact": "exact/20261210-002256",  # 144f639
    "robustness": "robustness/20261210-002325",  # 144f639
    "learning": "learning/20261210-005444",  # 144f639, analysis/ regenerated at a later hash
    "diagnostics": "diagnostics/r3/20261210-021729",  # f3f46df, exploratory (RV16)
}


def read(path: Path) -> list[dict]:
    """Rows of a CSV file, numbers converted to float where possible."""

    def convert(value: str):
        try:
            return float(value)
        except ValueError:
            return value

    with path.open(encoding="utf-8") as handle:
        return [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def archive(kind: str) -> Path:
    """Pinned archive of the given kind; fails loudly if it is missing."""
    path = ROOT / "results" / REFERENCE[kind]
    assert (path / "meta.json").exists(), f"pinned archive missing: {path}"
    return path


def style(ax) -> None:
    """Recessive axes and grid."""
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)


def save(fig, name: str, width_frac: float = 1.0) -> None:
    """Write a figure as PDF (labels localized). The figure is drawn at its printed width
    (width_frac of the text width) and leaves room for its caption on a page, so that it is
    never rescaled and its fonts keep their size in the report. Fonts are checked after
    drawing, ticks included; mathtext exponents (10^k) are smaller by typographic convention."""
    assert abs(fig.get_figwidth() - width_frac * TEXTWIDTH_IN) < 1e-6, f"{name}: not print size"
    assert fig.get_figheight() <= 0.75 * TEXTHEIGHT_IN, f"{name}: too tall for a page and caption"
    fig.canvas.draw()  # creates the tick labels of the formatters, so that they are checked
    for text in fig.findobj(Text):
        text.set_text(localize(text.get_text()))
        assert not text.get_text() or text.get_fontsize() >= MIN_FONT_PT, (
            f"{name}: font {text.get_fontsize()} pt < {MIN_FONT_PT} pt in {text.get_text()!r}"
        )
    fig.savefig(FIGURES / f"{name}.pdf")  # exact print size: no cropping, no rescaling
    plt.close(fig)
    print(f"wrote {FIGURES.name}/{name}.pdf")


def f2_f3(e1: list[dict]) -> None:
    """F2 heat maps and F3 curves of E1."""
    sigmas = sorted({r["sigma"] for r in e1})
    rhos = sorted({r["rho"] for r in e1})
    horizons = sorted({r["H"] for r in e1})
    rows_i = [r for r in e1 if r["criterion"] == "i"]

    def grid(key: str, horizon: float) -> np.ndarray:
        values = {(r["sigma"], r["rho"]): r[key] for r in rows_i if r["H"] == horizon}
        return np.array([[values[s, p] for s in sigmas] for p in rhos])

    fig, axes = plt.subplots(len(horizons), 2, figsize=(TEXTWIDTH_IN, 7.0),
                             constrained_layout=True)  # fmt: skip
    for col, (key, label, scale) in enumerate(
        (("D_vs_ii", "D(i, ii)", 1.0), ("gap_rel", "écart de π*(i) (% de g*)", 100.0))
    ):
        vmax = max(grid(key, h).max() for h in horizons) * scale
        for row, horizon in enumerate(horizons):
            ax = axes[row, col]
            values = grid(key, horizon) * scale
            image = ax.imshow(
                values, cmap=BLUES, vmin=0, vmax=vmax, origin="lower", aspect="auto"
            )  # wide cells: the values stay readable at 8 pt
            for (i, j), v in np.ndenumerate(values):
                ax.text(j, i, f"{v:.3f}" if scale == 1 else f"{v:.2f}", ha="center",
                        va="center", fontsize=8,
                        color="white" if v > 0.6 * vmax else TEXT)  # fmt: skip
            ax.set_xticks(range(len(sigmas)), [f"{s:g}" for s in sigmas])
            ax.set_yticks(range(len(rhos)), [f"{p:g}" for p in rhos])
            ax.set_xlabel("σ", fontsize=8)
            ax.set_ylabel("ρ", fontsize=8)
            ax.set_title(f"H = {horizon:g} min", fontsize=8)
            ax.tick_params(labelsize=8)
        bar = fig.colorbar(image, ax=axes[:, col], location="bottom", shrink=0.8, aspect=30)
        bar.set_label(label, fontsize=8)  # the quantity of the column
    save(fig, "F2_e1_heatmaps")

    fig, axes = plt.subplots(1, 2, figsize=(0.9 * TEXTWIDTH_IN, 2.8), constrained_layout=True)
    for ax, key, label, scale in ((axes[0], "gap_rel", "écart de π*(i) (% de g*)", 100.0),
                                  (axes[1], "D_vs_ii", "D(i, ii)", 1.0)):  # fmt: skip
        for k, rho in enumerate(rhos):
            sub = sorted([r for r in rows_i if r["H"] == 60 and r["rho"] == rho],
                         key=lambda r: r["sigma"])  # fmt: skip
            ax.plot([r["sigma"] for r in sub], [r[key] * scale for r in sub], color=SERIES[k],
                    marker=MARKERS[k], markersize=6, linewidth=2, label=f"ρ = {rho:g}")  # fmt: skip
        ax.set_xlabel("σ (CV du facteur de trajet)", fontsize=8)
        ax.set_ylabel(label, fontsize=8)
        style(ax)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("E1, H = 60 min : politiques optimales exactes", fontsize=9)
    save(fig, "F3_e1_sigma", width_frac=0.9)


def f4(e1d: list[dict]) -> None:
    """F4: mu*-mass of the disagreement D(i, iii), H = 60, by N (top) and by the number of busy
    couriers (bottom), per sigma panel and rho curve."""
    sigmas = sorted({r["sigma"] for r in e1d})
    rhos = sorted({r["rho"] for r in e1d})
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 5.0), constrained_layout=True)
    axes_keys = (
        ("N", "N (commandes en attente + livreurs occupés)"),
        ("busy", "livreurs occupés (avant la décision)"),
    )
    rows = fig.subfigures(2, 1)
    grid = np.array([row.subplots(1, len(sigmas), sharey=True) for row in rows])
    for row, (_, label) in zip(rows, axes_keys, strict=True):
        row.supxlabel(label, fontsize=8)
    for column, sigma in enumerate(sigmas):
        for row, (key, _) in enumerate(axes_keys):
            ax = grid[row, column]
            for k, rho in enumerate(rhos):
                cells = [r for r in e1d if r["sigma"] == sigma and r["rho"] == rho]
                values = sorted({int(r[key]) for r in cells})
                d = [sum(r["D_i_vs_iii"] for r in cells if int(r[key]) == v) for v in values]
                ax.plot(values, d, color=SERIES[k], marker=MARKERS[k], markersize=5,
                        linewidth=2, label=f"ρ = {rho:g}")  # fmt: skip
            ax.set_xticks(sorted({int(r[key]) for r in e1d}))
            if row == 0:
                ax.set_title(f"σ = {sigma:g}", fontsize=8)
            style(ax)
    fig.supylabel("masse μ* du désaccord D(i, iii)", fontsize=8)
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc="outside upper center",
               ncol=len(rhos), fontsize=8, frameon=False)  # fmt: skip
    save(fig, "F4_e1d_by_n")


def f5(e2: list[dict], e4: list[dict], seeds: list[dict], learners: list[dict],
       level: float) -> None:  # fmt: skip
    """F5: curves (mean +- one-sample Student CI, median dashed, exact gap of the criterion
    dotted); final gap of each seed, with the exact gap of the criterion (cross)."""
    scenarios = sorted({(r["sigma"], r["rho"]) for r in e2})
    assert len(scenarios) == 4, "F5 lays out exactly four scenarios (2 x 2 blocks)"
    fig, grid = plt.subplots(4, 2, figsize=(TEXTWIDTH_IN, 7.0), constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.3, 1, 1.3, 1]})  # fmt: skip
    axes = [grid[2 * (k // 2), k % 2] for k in range(4)]  # curves of scenario k
    bottom = [grid[2 * (k // 2) + 1, k % 2] for k in range(4)]  # final seeds of scenario k
    budget = max(r["budget"] for r in e2)
    rng = np.random.default_rng(0)  # horizontal jitter of the dots only
    for ax, low_ax, (sigma, rho) in zip(axes, bottom, scenarios, strict=True):
        for k, learner in enumerate(("i", "ii", "iii")):
            sub = [r for r in e2 if r["sigma"] == sigma and r["rho"] == rho
                   and r["learner"] == learner]  # fmt: skip
            steps = sorted({r["step"] for r in sub})
            gaps = {s: np.array([100 * r["gap_rel"] for r in sub if r["step"] == s]) for s in steps}
            stats = [paired_t_interval(gaps[s], level) for s in steps]
            x = np.array(steps) * budget / len(steps) / 1e6
            ax.plot(x, [c["mean"] for c in stats], color=SERIES[k], marker=MARKERS[k],
                    markersize=4, linewidth=2, label=LEARNER_NAMES[learner])  # fmt: skip
            ax.fill_between(x, [c["low"] for c in stats], [c["high"] for c in stats],
                            color=SERIES[k], alpha=0.18, linewidth=0)  # fmt: skip
            ax.plot(x, [np.median(gaps[s]) for s in steps], color=SERIES[k], linestyle="--",
                    linewidth=1)  # fmt: skip
            final = [r for r in seeds if r["sigma"] == sigma and r["rho"] == rho
                     and r["learner"] == learner]  # fmt: skip
            values = np.array([100 * r["gap_rel"] for r in final])
            caught = np.array([r["trapped"] in (True, "True") for r in final])
            jitter = k + rng.uniform(-0.18, 0.18, len(values))
            low_ax.scatter(jitter[~caught], values[~caught], s=14, color=SERIES[k],
                           marker=MARKERS[k], edgecolors="white", linewidths=0.6)  # fmt: skip
            low_ax.scatter(jitter[caught], values[caught], s=22, facecolors="none",
                           edgecolors=SERIES[k], marker=MARKERS[k], linewidths=1.2)  # fmt: skip
            exact = 100 * next(r["gap_criterion"] for r in learners if r["sigma"] == sigma
                               and r["rho"] == rho and r["learner"] == learner)  # fmt: skip
            ax.axhline(exact, color=SERIES[k], linestyle=":", linewidth=1.2)
            low_ax.scatter([k + 0.38], [exact], s=30, marker="x", color=SERIES[k], linewidths=1.4)
            q1, med, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            low_ax.plot([k - 0.3, k + 0.3], [med, med], color=TEXT, linewidth=1.5)
            low_ax.plot([k, k], [q1, q3], color=TEXT, linewidth=3, alpha=0.5)
            if caught.any():  # label in the head room above the points, never on them
                label = f"{caught.sum()} piégée" + ("s" if caught.sum() > 1 else "")
                low_ax.text(k, 0.98, label, fontsize=8, ha="center", va="top", color=TEXT,
                            transform=low_ax.get_xaxis_transform())  # fmt: skip
        low_ax.set_xticks(range(3), ["(i)", "(ii)", "(iii)"])
        low_ax.set_yscale("symlog", linthresh=0.1)
        low_ax.axhline(0, color=TEXT, linewidth=0.8)
        top = max(100 * r["gap_rel"] for r in seeds if r["sigma"] == sigma and r["rho"] == rho)
        trapped_here = any(r["trapped"] in (True, "True") for r in seeds
                           if r["sigma"] == sigma and r["rho"] == rho)  # fmt: skip
        low_ax.set_ylim(top=max(1.0, top) * (60 if trapped_here else 4))  # room for the labels
        style(low_ax)
        b1 = next(r for r in e4 if r["sigma"] == sigma and r["rho"] == rho
                  and r["policy"] == "B1")  # fmt: skip
        ax.axhline(100 * b1["gap_rel"], color="#666666", linestyle="--", linewidth=1)
        ax.text(x[-1], 100 * b1["gap_rel"], "B1 ", fontsize=8, color=TEXT, va="bottom",
                ha="right")  # fmt: skip
        ax.axhline(0, color=TEXT, linewidth=0.8)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_title(f"σ = {sigma:g}, ρ = {rho:g}", fontsize=8)
        ax.set_xlabel("transitions (millions)", fontsize=8)
        style(ax)
    for k in (0, 2):  # left column; the markers and lines are explained in the caption
        axes[k].set_ylabel("écart de g(π̂) à g* (%)", fontsize=8)
        bottom[k].set_ylabel("écart final (%)", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3,
               fontsize=8, frameon=False)  # fmt: skip
    save(fig, "F5_e2_learning_curves")


def f6(r3: list[dict], mechanism: list[dict]) -> None:
    """F6: gap of pi*_(i) to g* in versions A and B (same gamma, recalibrated gamma), and the
    exploratory counterfactual of B without defer (same gamma), H = 60; all evaluated in A."""
    rows = sorted(r3, key=lambda r: (r["sigma"], r["rho"]))
    x = np.arange(len(rows))
    no_defer = {(r["sigma"], r["rho"]): r["gap_rel"] for r in mechanism
                if r["policy"] == "i_B_no_defer"}  # fmt: skip
    for r in rows:  # same policies, two archives: the reference values must agree
        for policy, key in (("i_A", "gap_i_a"), ("i_B", "gap_i_b_gamma_a")):
            same = next((m for m in mechanism if m["sigma"] == r["sigma"]
                         and m["rho"] == r["rho"] and m["policy"] == policy), None)  # fmt: skip
            assert same is not None, f"{policy} missing in the R3 diagnostic"
            assert abs(same["gap_rel"] - r[key]) < 1e-6, f"R3 archives disagree on {policy}"
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 3.4), constrained_layout=True)
    series = [([r["gap_i_a"] for r in rows], "A (toutes les époques)"),
              ([r["gap_i_b_gamma_a"] for r in rows], "B, γ de A"),
              ([r["gap_i_b_recalibrated"] for r in rows], "B, γ recalibré"),
              ([no_defer[r["sigma"], r["rho"]] for r in rows],
               "B, γ de A, sans « différer » (contrefactuel exploratoire)")]  # fmt: skip
    for k, (values, label) in enumerate(series):
        ax.plot(x, [100 * v for v in values], color=SERIES[k], marker=MARKERS[k],
                linestyle="none", markersize=7, label=label)  # fmt: skip
    ax.set_xticks(x, [f"{r['sigma']:g}/{r['rho']:g}" for r in rows], fontsize=8, rotation=45)
    ax.set_xlabel("scénario σ/ρ", fontsize=8)
    ax.set_ylabel("écart (g(π) − g*)/g* (%),\névalué en A depuis x₀", fontsize=8)
    ax.set_yscale("log")
    fig.legend(loc="outside upper center", ncol=2, fontsize=8, frameon=False)
    style(ax)
    save(fig, "F6_r3_epochs")


def sci(value: float, zero_tol: float) -> str:
    """LaTeX a * 10^n with three significant digits; 0 below the exact solver tolerance."""
    if abs(value) < zero_tol:
        return "0"
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa}\cdot10^{{{int(exponent)}}}$"


def write_table(name: str, header: list[str], body: list[list[str]], caption: str) -> None:
    """Write a LaTeX tabular (booktabs)."""
    lines = [f"% {caption}", "% Generated by experiments/make_figures.py, do not edit.",
             "\\begin{tabular}{" + "l" * 2 + "r" * (len(header) - 2) + "}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]  # fmt: skip
    lines += [" & ".join(row) + " \\\\" for row in body]
    lines += ["\\bottomrule", "\\end{tabular}"]
    lines = [localize(f" {line} ").strip() if k > 1 else line for k, line in enumerate(lines)]
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {TABLES.name}/{name}.tex")


READ_FILES = [("exact", "e1.csv"), ("exact", "e1d.csv"), ("exact", "e3.csv"),
              ("exact", "e4.csv"), ("robustness", "r3.csv"), ("validation", "scenarios.csv"),
              ("learning", "e2.csv"), ("learning", "analysis/learners.csv"),
              ("learning", "analysis/final_seeds.csv"), ("learning", "analysis/h2.csv"),
              ("learning", "analysis/verdicts_learning.json"),
              ("learning", "analysis/trapping_descriptive.csv"),
              ("learning", "analysis/h2_descriptive.csv"),
              ("diagnostics", "r3_mechanism.csv")]  # fmt: skip


def digest(path: Path) -> str:
    """SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tab4(h2: list[dict], learning: Path) -> None:
    """TAB4: H2 at the protocol checkpoint (paired differences, CI, verdict)."""
    config = yaml.safe_load((learning / "config.yaml").read_text(encoding="utf-8"))
    threshold = config["evaluation"]["practical_threshold_rel"]
    body = [[f"{r['sigma']:g}", f"{r['rho']:g}",
             "(" + r["comparison"].replace(" - ", ") $-$ (") + ")",
             f"{100 * r['mean']:.2f}", f"[{100 * r['low']:.2f} ; {100 * r['high']:.2f}]",
             "établie" if r["non_inferior"] in (True, "True") else "non établie",
             "oui" if r["iii_better"] in (True, "True") else "non"] for r in h2]  # fmt: skip
    write_table("TAB4_h2", [r"$\sigma$", r"$\rho$", "différence", r"moyenne (\% de $g^*$)",
                            r"IC 95 \% apparié", "non-infériorité", "(iii) meilleur"], body,
                f"H2 (protocol, checkpoint 20): paired differences (g_iii - g_other) / g*, "
                f"paired Student CI over 20 seeds; non-inferiority if upper bound < "
                f"{threshold:g} g*; not established is not inferiority")  # fmt: skip


def tab2(e2: list[dict], e4: list[dict], learners: list[dict]) -> None:
    """TAB2, long format: g* and baselines (exact), learners (mean, CI, median, quartiles)."""
    body = []
    for sigma, rho in sorted({(r["sigma"], r["rho"]) for r in e2}):
        g_star = next(r["g_star"] for r in e2 if r["sigma"] == sigma and r["rho"] == rho)
        head = [f"{sigma:g}", f"{rho:g}"]
        body.append(head + [f"$g^* = {g_star:.4f}$ (exact)", "", "", "", "", ""])
        for policy in ("B1", "B2", "B3"):
            g = next(r["g"] for r in e4 if r["sigma"] == sigma and r["rho"] == rho
                     and r["policy"] == policy)  # fmt: skip
            body.append(head + [f"{policy} (exact)", "", f"{100 * (g - g_star) / g_star:.2f}",
                                "", "", ""])  # fmt: skip
        for learner in ("i", "ii", "iii"):
            r = next(x for x in learners if x["sigma"] == sigma and x["rho"] == rho
                     and x["learner"] == learner)  # fmt: skip
            body.append(head + [
                f"({learner}) appris", f"{100 * r['gap_criterion']:.3f}",
                f"{100 * r['gap_mean']:.2f}",
                f"[{100 * r['gap_low']:.2f} ; {100 * r['gap_high']:.2f}]"
                + (r"$^\dagger$" if r["low_below_admissible"] in (True, "True") else ""),
                f"{100 * r['gap_median']:.2f} [{100 * r['gap_q1']:.2f} ; {100 * r['gap_q3']:.2f}]",
                f"{int(r['n_trapped'])}/{int(r['n_seeds'])}",
            ])  # fmt: skip
    write_table("TAB2_final_g", [r"$\sigma$", r"$\rho$", "politique",
                                 r"écart exact de $\pi^*_{\text{critère}}$ (\%)",
                                 r"écart moyen (\%)", r"IC 95 \% (Student)",
                                 "médiane [Q1 ; Q3]", "piégées"], body,
                "Final g: g* (first row, absolute), then gaps to g* in % of g*; dagger: lower "
                "CI bound below the admissible range (not truncated); learners: mean, "
                "one-sample Student CI over seeds, exact gap of pi*_criterion (RL-rule 6), "
                "median and quartiles over 20 seeds, number of "
                "seeds whose final policy has the blocking cost (T7)")  # fmt: skip


def main() -> None:
    """Build every figure and table from the pinned archives; write the manifest."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "text.color": TEXT, "axes.labelcolor": TEXT})
    exact, robustness = archive("exact"), archive("robustness")
    validation, learning = archive("validation"), archive("learning")
    e1, e4 = read(exact / "e1.csv"), read(exact / "e4.csv")
    f2_f3(e1)
    f4(read(exact / "e1d.csv"))
    e3 = read(exact / "e3.csv")
    zero_tol = yaml.safe_load((exact / "config.yaml").read_text(encoding="utf-8"))["exact"][
        "tolerance"
    ]
    for r in e3:  # D26: every voluntary deferral of pi* is strictly optimal
        assert r["voluntary_mass"] == r["strictly_optimal_mass"], "voluntary != strict"
        printed_zero = abs(r["strictly_optimal_mass"]) < zero_tol
        assert printed_zero == (r["n_strictly_optimal_states"] == 0), "0 printed beside states"
    write_table("TAB3_e3", [r"$\sigma$", r"$\rho$", r"$v_{\text{diff}}$",
                            "borne inf. certifiée",
                            r"$\mu^*$ époques sans affectation possible",
                            r"$\mu^*$ reports stricts", "états"],
                [[f"{r['sigma']:g}", f"{r['rho']:g}", sci(r["v_diff"], zero_tol),
                  sci(r["v_diff_lower"], zero_tol), f"{r['imposed_mass']:.3f}",
                  sci(r["strictly_optimal_mass"], zero_tol),
                  f"{int(r['n_strictly_optimal_states'])}"] for r in e3],
                "E3: value of defer, relative to g*; mu*-mass of the epochs with a single "
                "action (no assignment possible, including the epochs with an empty queue), "
                "and of the decision states where pi* defers, all strictly optimal (equal to "
                "the voluntary deferrals, checked); 0: zero up to 1e-10, the tolerance "
                "of the exact solver")  # fmt: skip
    f6(read(robustness / "r3.csv"), read(archive("diagnostics") / "r3_mechanism.csv"))
    by_sigma = {r["sigma"]: r for r in read(validation / "scenarios.csv")}
    write_table("TAB1_sizes", [r"$\sigma$", "", r"$|\mathcal{S}_{att}|$", "couples (A)",
                               "états de décision", "couples (B)"],
                [[f"{s:g}", "", f"{int(r['n_states'])}", f"{int(r['n_pairs'])}",
                  f"{int(r['n_decision_states'])}", f"{int(r['n_pairs_B'])}"]
                 for s, r in sorted(by_sigma.items())],
                "Model sizes per sigma")  # fmt: skip
    e2 = read(learning / "e2.csv")
    analysis = learning / "analysis"
    level = yaml.safe_load((learning / "config.yaml").read_text(encoding="utf-8"))["evaluation"][
        "confidence_level"
    ]
    learners = read(analysis / "learners.csv")
    f5(e2, e4, read(analysis / "final_seeds.csv"), learners, level)
    tab2(e2, e4, learners)
    tab4(read(analysis / "h2.csv"), learning)
    analysis_verdicts = json.loads(
        (analysis / "verdicts_learning.json").read_text(encoding="utf-8")
    )
    outputs = {"F2_e1_heatmaps": ["exact"], "F3_e1_sigma": ["exact"],
               "F4_e1d_by_n": ["exact"], "TAB3_e3": ["exact"],
               "F6_r3_epochs": ["robustness", "diagnostics"], "TAB1_sizes": ["validation"],
               "F5_e2_learning_curves": ["learning", "exact"],
               "TAB2_final_g": ["learning", "exact"],
               "TAB4_h2": ["learning"]}  # fmt: skip
    archives = {}
    for kind in REFERENCE:
        path = archive(kind)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        archives[kind] = {"archive": REFERENCE[kind], "git_hash": meta.get("git_hash"),
                          "git_dirty": meta.get("git_dirty"),
                          "config_sha256": digest(path / "config.yaml")}  # fmt: skip
    manifest = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "lang": LANG,
        "make_figures_git_hash": git("rev-parse", "HEAD"),
        "make_figures_git_dirty": bool(git("status", "--porcelain", "--", *CODE_PATHS)),
        "archives": archives,
        "analysis": {k: analysis_verdicts.get(k) for k in
                     ("archive", "analysis_git_hash", "analysis_git_dirty", "stability_archive")},
        "outputs": {name: [REFERENCE[k] for k in kinds] for name, kinds in outputs.items()},
        "files_read_sha256": {f"{kind}/{name}": digest(archive(kind) / name)
                              for kind, name in READ_FILES},
    }  # fmt: skip
    (REPORT / f"figures_manifest{SUFFIX}.json").write_text(json.dumps(manifest, indent=2),
                                                  encoding="utf-8")  # fmt: skip
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
