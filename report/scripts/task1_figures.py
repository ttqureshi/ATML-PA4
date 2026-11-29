"""Task 1 figures and tables for the PA4 report.

Reads only saved result files and writes:
  report/figures/t1_quality.pdf       quality vs sparsity / stored bytes, calibration criterion vs held-out NLL
  report/figures/t1_alloc.pdf         P3 / Q3 sensitivity maps and the final Q3 / Q3m bit maps
  report/sections/task1_tables.tex    LaTeX tables used by sections/task1.tex
  report/sections/appendix_task1.tex  supplementary grids (full condition grid, bootstrap pairs, per-type errors,
                                      allocation summaries, qualitative HellaSwag cases)
It also prints every number quoted in the prose of sections/task1.tex.

Results directory: <repo>/task1/results_export by default,
override with the environment variable PA4_T1_RESULTS.
Run with plain `python scripts/task1_figures.py`.
"""

from __future__ import annotations

import gzip
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm  # noqa: E402

RESULTS = Path(os.environ.get("PA4_T1_RESULTS", Path(__file__).resolve().parents[2] / "task1/results_export"))
REPORT = Path(__file__).resolve().parents[1]
FIG_DIR = REPORT / "figures"
TABLE_TEX = REPORT / "sections" / "task1_tables.tex"
APPENDIX_TEX = REPORT / "sections" / "appendix_task1.tex"

GIB = 2**30
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PROJ_SHORT = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o", "gate_proj": "gate", "up_proj": "up",
              "down_proj": "down"}
N_LAYERS = 28

ORDER = ["fp16", "p1_s25", "p1_s50", "p1_s75", "p2_s25", "p2_s50", "p2_s75", "p2_2to4", "p3_s50", "p3_s75",
         "q1_b8", "q1_b4", "q1_b3", "q2_b8", "q2_b4", "q2_b3", "q3_b4", "q3_b3", "q3m_b4", "q3m_b3"]
LABEL = {
    "fp16": ("FP16", "--"),
    "p1_s25": ("P1 magnitude", "25\\%"), "p1_s50": ("P1 magnitude", "50\\%"), "p1_s75": ("P1 magnitude", "75\\%"),
    "p2_s25": ("P2 Wanda", "25\\%"), "p2_s50": ("P2 Wanda", "50\\%"), "p2_s75": ("P2 Wanda", "75\\%"),
    "p2_2to4": ("P2 Wanda 2:4", "50\\%"),
    "p3_s50": ("P3 non-uniform", "50\\%"), "p3_s75": ("P3 non-uniform", "75\\%"),
    "q1_b8": ("Q1 RTN", "INT8"), "q1_b4": ("Q1 RTN", "INT4"), "q1_b3": ("Q1 RTN", "INT3"),
    "q2_b8": ("Q2 AWQ-style", "INT8"), "q2_b4": ("Q2 AWQ-style", "INT4"), "q2_b3": ("Q2 AWQ-style", "INT3"),
    "q3_b4": ("Q3 v1 ladder", "INT4 bud."), "q3_b3": ("Q3 v1 ladder", "INT3 bud."),
    "q3m_b4": ("Q3m knapsack", "INT4 bud."), "q3m_b3": ("Q3m knapsack", "INT3 bud."),
}
# Okabe-Ito colours (colour-blind safe).
C = {"fp16": "#000000", "p1": "#E69F00", "p2": "#0072B2", "p3": "#009E73", "2to4": "#CC79A7",
     "q1": "#E69F00", "q2": "#0072B2", "q3": "#D55E00", "q3m": "#009E73"}

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "lines.linewidth": 1.1,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def summary(cond):
    return load(f"conditions/{cond}/summary.json")


def hs_rows(cond):
    rows = {}
    path = RESULTS / "conditions" / cond / "hellaswag.jsonl"
    if path.exists():
        fh_ctx = open(path, encoding="utf-8")
    else:  # the committed export stores per-example rows gzipped
        fh_ctx = gzip.open(path.parent / "hellaswag.jsonl.gz", "rt", encoding="utf-8")
    with fh_ctx as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                rows[int(r["order"])] = r
    return rows


def stored_bytes(s):
    """Pruning: unstructured mask+value estimate; quantization: packed bytes; FP16: dense bytes."""
    if s["family"] == "prune":
        assert s["packed_bytes"] == s["unstructured_sparse_bytes"]
    return s["packed_bytes"]


def total_mse(s):
    vals = [p.get("mse") for p in s["projections"]]
    return None if not vals or any(v is None for v in vals) else float(sum(vals))


def layer_of(module):
    return int(module.split(".")[2])


def proj_of(module):
    return module.split(".")[-1]


def grid(values: dict):
    g = np.full((len(PROJ), N_LAYERS), np.nan)
    for m, v in values.items():
        g[PROJ.index(proj_of(m)), layer_of(m)] = v
    return g


def signed(v, digits):
    """Signed number with a math minus; an exact zero is unsigned and a value that rounds to zero is shown as
    0.00 without a sign (its magnitude is in the appendix grid)."""
    s = f"{v:+.{digits}f}"
    if float(s) == 0.0:
        return f"{0:.{digits}f}"
    return s.replace("-", "$-$")


def pp(x, digits=1, sign=True):
    return signed(100 * x, digits) if sign else f"{100 * x:.{digits}f}"


def ppl_fmt(x):
    if x >= 1e5:
        e = int(np.floor(np.log10(x)))
        return f"${x / 10**e:.1f}{{\\times}}10^{{{e}}}$"
    if x >= 1000:
        return f"{x:,.0f}".replace(",", "{,}")
    return f"{x:.2f}"


# --------------------------------------------------------------------------- data
def collect():
    S = {c: summary(c) for c in ORDER}
    assert load("index.json")["conditions"] and set(load("index.json")["conditions"]) == set(ORDER)
    assert not any(s.get("smoke") for s in S.values())
    fp_rows = hs_rows("fp16")
    D = {}
    fp = S["fp16"]["quality"]
    for c, s in S.items():
        q = s["quality"]
        rows = hs_rows(c)
        orders = sorted(rows)
        assert len(orders) == q["hellaswag"]["n_examples"]
        if len(orders) == 512:
            assert orders == list(range(512))
        acc = np.mean([rows[o]["correct"] for o in orders])
        accn = np.mean([rows[o]["correct_norm"] for o in orders])
        assert abs(acc - q["hellaswag"]["accuracy"]) < 1e-12 and abs(accn - q["hellaswag"]["acc_norm"]) < 1e-12
        f_acc = np.mean([fp_rows[o]["correct"] for o in orders])
        f_accn = np.mean([fp_rows[o]["correct_norm"] for o in orders])
        lat = s["latency"]
        assert lat["execution"] == "dense_fp16" and lat["packed_or_sparse_kernel"] is False
        D[c] = {
            "bytes": stored_bytes(s), "dense": s["dense_fp16_bytes"],
            "wiki": q["wikitext"]["perplexity"], "c4": q["c4_validation"]["perplexity"],
            "wiki_nll": q["wikitext"]["mean_nll"], "c4_nll": q["c4_validation"]["mean_nll"],
            "wiki_n": q["wikitext"]["n_tokens"], "c4_n": q["c4_validation"]["n_tokens"],
            "wiki_w": q["wikitext"]["n_windows"], "c4_w": q["c4_validation"]["n_windows"],
            "d_wiki": q["wikitext"]["mean_nll"] - fp["wikitext"]["mean_nll"],
            "d_c4": q["c4_validation"]["mean_nll"] - fp["c4_validation"]["mean_nll"],
            "acc": acc, "accn": accn, "n": len(orders), "d_acc": acc - f_acc, "d_accn": accn - f_accn,
            "fp_acc": f_acc, "fp_accn": f_accn,
            "mse": total_mse(s), "nz": s["achieved_nonzero_fraction"],
            "cal": s.get("calibration_seconds", 0.0), "shared": s.get("shared_activation_seconds"),
            "unique": s.get("unique_calibration_seconds"), "sel": s.get("selection_seconds"),
            "pre512": 1e3 * lat["prefill"]["512"]["median_seconds"],
            "pre2k": 1e3 * lat["prefill"]["2048"]["median_seconds"],
            "dec": 1e3 * lat["decode_64"]["median_seconds"],
            "peak512": lat["prefill"]["512"]["peak_allocated_bytes"],
            "peak2k": lat["prefill"]["2048"]["peak_allocated_bytes"],
            "peakdec": lat["decode_64"]["peak_allocated_bytes"],
            "reps": lat["repeats"], "warm": lat["warmup"],
            "storage": s.get("storage", {}),
        }
        if s["projections"]:
            D[c]["avg_bits"] = (sum(p["bits"] * p["numel"] for p in s["projections"]) /
                                sum(p["numel"] for p in s["projections"])) if "bits" in s["projections"][0] else None
    return S, D


# --------------------------------------------------------------------------- figures
def quality_figure(S, D, path):
    fig, axes = plt.subplots(1, 4, figsize=(6.6, 1.65))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.26, top=0.88, wspace=0.55)
    fpw = D["fp16"]["wiki"]
    # (a) pruning vs sparsity
    ax = axes[0]
    for m, lab in (("p1", "P1 magnitude"), ("p2", "P2 Wanda")):
        xs = [0, 0.25, 0.5, 0.75]
        ys = [fpw] + [D[f"{m}_s{s}"]["wiki"] for s in (25, 50, 75)]
        ax.plot(xs, ys, marker="o", ms=2.5, color=C[m], label=lab)
    ax.plot([0.5, 0.75], [D["p3_s50"]["wiki"], D["p3_s75"]["wiki"]], marker="s", ms=2.8, color=C["p3"], ls="--",
            label="P3 non-uniform")
    ax.plot([0.5], [D["p2_2to4"]["wiki"]], marker="D", ms=3, color=C["2to4"], ls="none", label="P2 2:4")
    ax.axhline(fpw, color="gray", lw=0.6, ls=":")
    ax.set_yscale("log")
    ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.set_xticklabels(["0", "25", "50", "75"])
    ax.set_xlabel("eligible-weight sparsity (%)")
    ax.set_ylabel("WikiText-2 perplexity")
    ax.set_title("(a) pruning")
    ax.legend(frameon=False, loc="upper left", fontsize=5.2, handlelength=1.6)
    # (b) quantization vs packed bytes; the failed v1 ladder is far off-scale and drawn as arrows at the top.
    ax = axes[1]
    for m, lab in (("q1", "Q1 RTN"), ("q2", "Q2 AWQ-style"), ("q3m", "Q3m knapsack")):
        cs = [f"{m}_b{b}" for b in ((3, 4, 8) if m != "q3m" else (3, 4))]
        ax.plot([D[c]["bytes"] / GIB for c in cs], [D[c]["wiki"] for c in cs], marker="s" if m == "q3m" else "o",
                ms=2.8, color=C[m], ls="--" if m == "q3m" else "-", label=lab)
    ax.plot([D["fp16"]["bytes"] / GIB], [fpw], marker="*", ms=5, color="k", ls="none", label="FP16")
    ax.axhline(fpw, color="gray", lw=0.6, ls=":")
    top = 60
    for b in (3, 4):
        x = D[f"q3_b{b}"]["bytes"] / GIB
        ax.annotate("", xy=(x, top), xytext=(x, top * 0.78), arrowprops=dict(arrowstyle="->", lw=0.9, color=C["q3"]))
    ax.plot([], [], marker="x", color=C["q3"], ls="none", label="Q3 v1 (off-scale)")
    ax.set_ylim(14, top)
    ax.set_yscale("log")
    ax.set_yticks([15, 20, 30, 50])
    ax.set_yticklabels(["15", "20", "30", "50"])
    ax.minorticks_off()
    ax.set_xlabel("packed bytes (GiB)")
    ax.set_ylabel("WikiText-2 perplexity", labelpad=1)
    ax.set_title("(b) quantization")
    ax.legend(frameon=False, loc="upper right", fontsize=5.2, handlelength=1.6)
    # (c) HellaSwag acc_norm vs stored bytes, full 2,000-ID conditions only
    ax = axes[2]
    full = [c for c in ORDER if D[c]["n"] == 2000]
    for c in full:
        fam = c.split("_")[0]
        col = C.get(fam, "k")
        mk = "o" if fam in ("p1", "p2", "q1", "q2") else ("s" if fam in ("p3", "q3m") else ("x" if fam == "q3" else "*"))
        face = "none" if c.startswith("p") else col
        ax.plot(D[c]["bytes"] / GIB, 100 * D[c]["accn"], marker=mk, ms=3.2 if mk != "*" else 5, color=col,
                mfc=face, ls="none")
    ax.axhline(25, color="gray", lw=0.6, ls="--")
    ax.text(2.9, 26.5, "chance", fontsize=5.2, color="gray", ha="right")
    ax.set_xlabel("stored bytes (GiB)")
    ax.set_ylabel("HellaSwag acc\\_norm (%)".replace("\\_", "_"))
    ax.set_title("(c) HellaSwag, n=2000")
    ax.text(0.60, 0.99, "open: pruning, 50%\nfilled: quantization\nx: Q3 v1", transform=ax.transAxes,
            fontsize=5.0, ha="center", va="top")
    # (d) calibration criterion vs held-out NLL
    ax = axes[3]
    for m, mk in (("q1", "o"), ("q2", "o"), ("q3", "x"), ("q3m", "s")):
        for b, ls in ((4, "-"), (3, "--")):
            c = f"{m}_b{b}"
            ax.plot(D[c]["mse"], D[c]["wiki_nll"], marker=mk, ms=3.2, color=C[m], ls="none",
                    mfc=C[m] if b == 4 else "none")
    for b in (4, 3):
        ax.annotate("", xy=(D[f"q3m_b{b}"]["mse"], D[f"q3m_b{b}"]["wiki_nll"]),
                    xytext=(D[f"q2_b{b}"]["mse"], D[f"q2_b{b}"]["wiki_nll"]),
                    arrowprops=dict(arrowstyle="->", lw=0.6, color=C["q3m"]))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([3, 5, 10])
    ax.set_yticklabels(["3", "5", "10"])
    ax.minorticks_off()
    ax.set_xlabel("summed calibration MSE")
    ax.set_ylabel("WikiText-2 NLL (nats/token)", labelpad=1)
    ax.set_title("(d) calibration vs. test")
    ax.text(0.03, 0.97, "filled: INT4 bytes\nopen: INT3 bytes\narrow: Q2$\\to$Q3m", transform=ax.transAxes,
            fontsize=5.0, va="top")
    fig.savefig(path)
    plt.close(fig)


def alloc_figure(S, D, path):
    sens50 = load("allocation/p3_sensitivity.json")["0.5"]
    q3 = load("allocation/q3_b4.json")
    q3m4 = load("allocation/q3m_b4.json")
    q3m3 = load("allocation/q3m_b3.json")
    p3 = {p["module"]: p["sparsity"] for p in S["p3_s50"]["projections"]}
    fig = plt.figure(figsize=(6.6, 2.0))
    gl = fig.add_gridspec(2, 1, left=0.055, right=0.44, bottom=0.12, top=0.93, hspace=0.42)
    gr = fig.add_gridspec(3, 1, left=0.525, right=0.915, bottom=0.12, top=0.93, hspace=0.62)
    ticks = list(range(0, N_LAYERS, 3))

    def heat(ax, g, cmap, norm, title, xlabel=False):
        im = ax.imshow(g, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_yticks(range(len(PROJ)))
        ax.set_yticklabels([PROJ_SHORT[p] for p in PROJ], fontsize=4.8)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks] if xlabel else [], fontsize=5)
        if xlabel:
            ax.set_xlabel("layer", fontsize=6, labelpad=1)
        ax.set_title(title, fontsize=6.5, pad=2)
        ax.tick_params(length=1.5, pad=1)
        for sp in ax.spines.values():
            sp.set_visible(False)
        return im

    g = grid(sens50)
    ax = fig.add_subplot(gl[0, 0])
    im = heat(ax, g, "cividis", LogNorm(vmin=np.nanmin(g), vmax=np.nanmax(g)),
              "(a) P3 sensitivity $\\varepsilon$ (isolated Wanda 50%, rel. MSE)")
    for m, s in p3.items():
        if s > 0.6:
            ax.plot(layer_of(m), PROJ.index(proj_of(m)), marker="x", color="#D55E00", ms=3.5, mew=1.0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01)
    cb.ax.tick_params(labelsize=4.8, length=1.5)
    g = grid(q3["sensitivity"])
    ax = fig.add_subplot(gl[1, 0])
    im = heat(ax, g, "cividis", LogNorm(vmin=np.nanmin(g), vmax=np.nanmax(g)),
              "(b) Q3 sensitivity: Q2 INT4 calibration output MSE", xlabel=True)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01)
    cb.ax.tick_params(labelsize=4.8, length=1.5)

    cmap = ListedColormap(["#440154", "#3b528b", "#21918c", "#fde725"])
    norm = BoundaryNorm([1.5, 2.5, 3.5, 6, 9], cmap.N)
    hist = lambda b: ", ".join(f"{k}:{v}" for k, v in sorted(Counter(b.values()).items()))  # noqa: E731
    for i, (alloc, title) in enumerate(((q3, "(c) Q3 v1 bits, INT4 budget"), (q3m4, "(d) Q3m bits, INT4 budget"),
                                        (q3m3, "(e) Q3m bits, INT3 budget"))):
        ax = fig.add_subplot(gr[i, 0])
        im = heat(ax, grid(alloc["bits"]), cmap, norm, f"{title}  [{hist(alloc['bits'])}]", xlabel=(i == 2))
    cax = fig.add_axes([0.93, 0.25, 0.012, 0.5])
    cb = fig.colorbar(im, cax=cax, ticks=[2, 3, 4.75, 7.5])
    cb.ax.set_yticklabels(["2", "3", "4", "8"], fontsize=5)
    cb.ax.set_title("bits", fontsize=5.5)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- tables
SHORT = {"fp16": "FP16", "p1_s25": "P1 25\\%", "p1_s50": "P1 50\\%", "p1_s75": "P1 75\\%",
         "p2_s25": "P2 25\\%", "p2_s50": "P2 50\\%", "p2_s75": "P2 75\\%", "p2_2to4": "P2 2:4",
         "p3_s50": "P3 50\\%", "p3_s75": "P3 75\\%", "q1_b8": "Q1 INT8", "q1_b4": "Q1 INT4", "q1_b3": "Q1 INT3",
         "q2_b8": "Q2 INT8", "q2_b4": "Q2 INT4", "q2_b3": "Q2 INT3", "q3_b4": "Q3 v1 @4", "q3_b3": "Q3 v1 @3",
         "q3m_b4": "Q3m @4", "q3m_b3": "Q3m @3"}


def main_table(D):
    """Two side-by-side halves: FP16 + pruning on the left, quantization on the right."""
    def row(c):
        d = D[c]
        dag = r"$^\dagger$" if d["n"] == 512 else ""
        if c == "fp16":
            dn, da = "ref.", "ref."
        else:
            dn = f"{signed(d['d_wiki'], 2)}/{signed(d['d_c4'], 2)}"
            da = pp(d["d_accn"])
        return (f"{SHORT[c]} & {100 * d['bytes'] / d['dense']:.1f} & {ppl_fmt(d['wiki'])} & {ppl_fmt(d['c4'])} & "
                f"{dn} & {pp(d['accn'], sign=False)}{dag} & {da}")

    left = ["fp16", "p1_s25", "p1_s50", "p1_s75", "p2_s25", "p2_s50", "p2_s75", "p2_2to4", "p3_s50", "p3_s75"]
    right = ["q1_b8", "q1_b4", "q1_b3", "q2_b8", "q2_b4", "q2_b3", "q3_b4", "q3_b3", "q3m_b4", "q3m_b3"]
    head = r"Cond. & \% & Wiki & C4 & $\Delta$NLL W/C4 & acc\_n & $\Delta$"
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{All conditions. \%: $B_\text{sparse}$ or $B$ vs.\ FP16 (2.875\,GiB). Wiki, C4: perplexity; "
             r"$\Delta$NLL: change from FP16 (nats/token). acc\_n: HellaSwag acc\_norm (\%), 2{,}000 IDs or the first "
             r"512 ($^\dagger$; FP16 54.5\% there); $\Delta$: paired change from FP16 (pp). @4/@3: at Q2 INT4/INT3 "
             r"bytes. Full grid: Table~\ref{tab:t1full}.}",
             r"\label{tab:t1main}", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
             r"\begin{tabular}{lrrrcrr@{\hspace{8pt}}lrrrcrr}", r"\toprule",
             head + " & " + head + r" \\", r"\midrule"]
    for a, b in zip(left, right):
        lines.append(row(a) + " & " + row(b) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def ci(x, scale=1.0, digits=3):
    a, b, c = (signed(scale * v, digits) for v in x)
    return f"{a} [{b}, {c}]"


def boot_rows(B, keys):
    out = []
    for key, label in keys:
        b = B[key]
        w, c4 = b["wikitext"], b["c4_validation"]
        a, an = b["hellaswag_accuracy"], b["hellaswag_acc_norm"]
        out.append(f"{label} & {ci((w['nll_diff'], w['nll_diff_ci_low'], w['nll_diff_ci_high']))} & "
                   f"{ci((c4['nll_diff'], c4['nll_diff_ci_low'], c4['nll_diff_ci_high']))} & "
                   f"{ci((a['mean_diff'], a['ci_low'], a['ci_high']), 100, 2)} & "
                   f"{ci((an['mean_diff'], an['ci_low'], an['ci_high']), 100, 2)} & {b['n_hellaswag']} \\\\")
        assert b["wikitext"]["n_resamples"] == 2000 and not b["smoke"]
    return out


MAIN_PAIRS = [("P3-P2 at 50% sparsity", "P3 $-$ P2, 50\\%"), ("P3-P2 at 75% sparsity", "P3 $-$ P2, 75\\%"),
              ("Q3-Q2 at the uniform INT4 byte budget", "Q3 v1 $-$ Q2 @4"),
              ("Q3-Q2 at the uniform INT3 byte budget", "Q3 v1 $-$ Q2 @3"),
              ("Q3m-Q2 at the uniform INT4 byte budget", "Q3m $-$ Q2 @4"),
              ("Q3m-Q2 at the uniform INT3 byte budget", "Q3m $-$ Q2 @3")]


def boot_table(B):
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Required paired differences, mean [95\% CI] over 2{,}000 bootstrap resamples \cite{efron} of "
             r"whole windows (NLL in nats/token, pooled NLL recomputed; 437 WikiText, 177 C4) or of $n$ HellaSwag IDs (pp).}",
             r"\label{tab:t1boot}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular}{lccccr}", r"\toprule",
             r"Pair & $\Delta$NLL WikiText & $\Delta$NLL C4 & $\Delta$acc (pp) & $\Delta$acc\_norm (pp) & $n$ \\",
             r"\midrule"]
    lines += boot_rows(B, MAIN_PAIRS)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def appendix(S, D, B):
    out = ["% Auto-generated by scripts/task1_figures.py. Do not edit by hand.", "",
           r"\section{Task 1 protocol details and supplementary grids}\label{app:t1}", ""]
    cen, rt, fq = S["fp16"]["census"], S["fp16"]["runtime"], S["fp16"]["quality"]
    tau = load("allocation/p3_tau.json")
    f = lambda v: f"{v:,}".replace(",", "{,}")  # noqa: E731
    z50 = sum(r["zeros"] for r in S["p3_s50"]["projections"])
    z75 = sum(r["zeros"] for r in S["p3_s75"]["projections"])
    assert z50 == sum(r["zeros"] for r in S["p2_s50"]["projections"])
    assert z75 == sum(r["zeros"] for r in S["p2_s75"]["projections"])
    out.append(
        r"\paragraph{Model and storage census.} "
        f"\\texttt{{{rt['model_id']}}} in FP16 (torch {rt['torch']}, transformers {rt['transformers']}, "
        f"\\texttt{{{rt['attn_implementation']}}} attention, seed {rt['seed']}, data commit "
        f"\\texttt{{{rt['data_repo_commit'][:7]}}}). Eligible: {cen['n_eligible_matrices']} matrices, "
        f"{f(cen['n_eligible'])} weights; excluded: {f(cen['n_excluded'])} parameters, of which the embedding "
        f"({f(cen['tied'][0]['numel'])}) is shared with the LM head and counted once; FP16 total "
        f"{f(S['fp16']['dense_fp16_bytes'])} bytes. Every condition restores the original weights first; quality, "
        r"latency and memory are measured on the reconstructed dense FP16 weights (no sparse or low-bit kernel)."
        "\n\n"
        r"\paragraph{Evaluation.} Perplexity is $\exp(\sum_t -\log p(x_t\mid x_{<t})/N)$ over the locked windows "
        f"({D['fp16']['wiki_w']} WikiText-2 test, "
        f"{D['fp16']['c4_w']} C4 validation; $N{{=}}{f(D['fp16']['wiki_n'])}$ each), documents tokenized separately, "
        r"no state carried across windows, the first token of each window unscored. HellaSwag uses the locked "
        r"\texttt{Rowan/hellaswag} validation rows; the query is the preprocessed concatenation of "
        r"\texttt{activity\_label}, a colon and space, \texttt{ctx\_a}, a space and \texttt{ctx\_b.capitalize()}, "
        r"and each ending is "
        r"\texttt{preprocess(ending)} with the lm-evaluation-harness bracket cleanup; the score is the summed token "
        r"log-likelihood of the ending given the query, and acc\_norm divides it by the ending's character length."
        "\n\n"
        r"\paragraph{Pruning details.} Ties in a row zero the lower column index. P3's zero budget is the sum of P2's "
        f"per-row counts ({f(z50)} at 50\\%, {f(z75)} at 75\\%), reached exactly. Zeros inside a P3 projection are "
        r"spread over rows as evenly as possible, each row dropping its lowest Wanda scores. The $\tau$ score is "
        r"the pooled development NLL of the 50\% and 75\% models (32 sequences, first token of each dropped); ties "
        f"keep the smaller $\\tau$ (winner $\\tau{{=}}{tau['winner']}$). $\\tau$ and the sensitivities were frozen before any test file "
        r"was opened."
        "\n\n"
        r"\paragraph{Quantization details.} $z=\mathrm{clip}(\mathrm{round}(-w_{\min}/\delta),0,2^b{-}1)$; round is "
        r"half-to-even; a degenerate group ($w_{\max}{=}w_{\min}$) uses $\delta{=}1$. Codes are bit-packed little-endian "
        r"and padded to a byte at the end of each tensor; metadata is an FP16 scale, a uint8 zero-point and one "
        r"alignment byte per group. Q2 sets $m_j^0{=}1$, replaces non-positive scales by 1, and folds $1/c$ into "
        r"\texttt{input\_layernorm} (read by \texttt{q,k,v}) or \texttt{post\_attention\_layernorm} (\texttt{gate,up}) "
        r"only when all readers chose the same $c$; \texttt{o} and \texttt{down} always store FP16 channel scales "
        r"(2 bytes per input channel). Calibration MSE is measured in the original output space. Q3 and Q3m reuse "
        r"Q2's INT4 $\alpha$ and fold/store plan at every width, so only the widths differ from Q2; the Q3m greedy "
        r"breaks ties by module name, then the smaller width, and stops when no positive-gain upgrade fits.")
    # Full grid.
    lines = [r"\begin{table}[h]", r"\centering",
             r"\caption{Full Task 1 grid. NLL: pooled nats per scored token ($N{=}50{,}000$ per suite over 437 WikiText-2 "
             r"and 177 C4 windows of $\le$512 tokens). HS: HellaSwag accuracy / acc\_norm (\%) on $n$ IDs. Nonzero: "
             r"fraction of eligible weights that are nonzero after compression. Sparse: unstructured estimate (1 mask "
             r"bit per eligible weight + 16 bits per nonzero, byte-padded, + excluded FP16), GiB; Packed: reported "
             r"storage, GiB (FP16 2.875). $\Sigma$MSE: summed per-projection calibration output MSE. Act./Comp.: shared activation pass and per-condition compression + "
             r"calibration-error time (s). Prefill and decode: dense FP16, median of 5 synchronized repetitions after 2 "
             r"warm-ups (ms); decode = 16-token prompt + 64 greedy cached steps. Peak allocated memory is identical for "
             r"every condition (Section~\ref{sec:t1}).}",
             r"\label{tab:t1full}", r"\tiny", r"\setlength{\tabcolsep}{2.2pt}",
             r"\begin{tabular}{lrrrrrrrrrrrrr}", r"\toprule",
             r"Condition & NLL Wiki & NLL C4 & HS acc / norm & $n$ & Nonzero & Bits & Sparse & Packed & $\Sigma$MSE & Act. & "
             r"Comp. & pre-512 & pre-2k / dec \\", r"\midrule"]
    for c in ORDER:
        d = D[c]
        bits = "16" if c == "fp16" else ("--" if d.get("avg_bits") is None else f"{d['avg_bits']:.3f}")
        sh = "--" if d["shared"] is None else f"{d['shared']:.1f}"
        un = "--" if d["unique"] is None else f"{d['unique']:.0f}"
        mse = "--" if d["mse"] is None else f"{d['mse']:.3f}"
        lines.append(f"{c.replace('_', r'\_')} & {d['wiki_nll']:.4f} & {d['c4_nll']:.4f} & "
                     f"{pp(d['acc'], sign=False)} / {pp(d['accn'], sign=False)} & {d['n']} & {d['nz']:.4f} & {bits} & "
                     f"{S[c]['unstructured_sparse_bytes'] / GIB:.3f} & {d['bytes'] / GIB:.3f} & {mse} & {sh} & {un} & "
                     f"{d['pre512']:.1f} & {d['pre2k']:.1f} / {d['dec']:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out.append("\n".join(lines))
    # Byte breakdown for quantization.
    lines = [r"\begin{table}[h]", r"\centering",
             r"\caption{Packed-byte account of the quantized models (bytes). Payload: little-endian bit-packed codes; "
             r"metadata: 4 bytes per 128-weight group (FP16 scale, uint8 zero-point, 1 alignment byte); scales: "
             r"serialized FP16 AWQ channel scales of projections whose inverse scale is not folded into an RMSNorm; "
             r"excluded: embeddings (tied with the LM head, counted once), norms and biases in FP16. Budget: Q2 uniform "
             r"bytes that Q3/Q3m must not exceed.}",
             r"\label{tab:t1bytes}", r"\scriptsize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Condition & payload & metadata & scales & excluded FP16 & packed total & budget slack \\", r"\midrule"]
    budgets = {4: S["q2_b4"]["packed_bytes"], 3: S["q2_b3"]["packed_bytes"]}
    for c in ORDER[10:]:
        st = S[c]["storage"]
        slack = "--"
        if c.startswith("q3"):
            slack = f"{budgets[int(c[-1])] - st['packed_bytes']:,}".replace(",", "{,}")
        f = lambda v: f"{v:,}".replace(",", "{,}")  # noqa: E731
        lines.append(f"{c.replace('_', r'\_')} & {f(st['payload_bytes'])} & {f(st['metadata_bytes'])} & "
                     f"{f(st['serialized_scale_bytes'])} & {f(st['excluded_fp16_bytes'])} & {f(st['packed_bytes'])} & "
                     f"{slack} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out.append("\n".join(lines))
    # Further bootstrap pairs.
    lines = [r"\begin{table}[h]", r"\centering",
             r"\caption{Q3m against the failed v1 ladder at the same budgets; protocol as Table~\ref{tab:t1boot}.}",
             r"\label{tab:t1boot2}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lccccr}", r"\toprule",
             r"Pair & $\Delta$NLL WikiText & $\Delta$NLL C4 & $\Delta$acc (pp) & $\Delta$acc\_norm (pp) & $n$ \\",
             r"\midrule"]
    lines += boot_rows(B, [("Q3m-Q3 at the uniform INT4 byte budget", "Q3m $-$ Q3 v1 @4"),
                           ("Q3m-Q3 at the uniform INT3 byte budget", "Q3m $-$ Q3 v1 @3")])
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out.append("\n".join(lines))
    # Per projection type calibration error.
    lines = [r"\begin{table}[h]", r"\centering",
             r"\caption{Median calibration relative output error $\|(W-\hat W)X\|^2/\|WX\|^2$ over the 28 layers by "
             r"projection type (each projection fed its unchanged-model input on the 128$\times$512 calibration "
             r"tokens), and the median per-projection ratio magnitude/Wanda.}",
             r"\label{tab:t1types}", r"\scriptsize", r"\setlength{\tabcolsep}{3.2pt}",
             r"\begin{tabular}{l" + "rrr" * 3 + "}", r"\toprule",
             r" & \multicolumn{3}{c}{25\%} & \multicolumn{3}{c}{50\%} & \multicolumn{3}{c}{75\%} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             r"Type & P1 & P2 & P1/P2 & P1 & P2 & P1/P2 & P1 & P2 & P1/P2 \\", r"\midrule"]
    rel = {c: {p["module"]: p["relative_mse"] for p in S[c]["projections"]} for c in
           ("p1_s25", "p2_s25", "p1_s50", "p2_s50", "p1_s75", "p2_s75")}
    for t in PROJ:
        cells = []
        for s in (25, 50, 75):
            a, b = rel[f"p1_s{s}"], rel[f"p2_s{s}"]
            ms = [m for m in a if proj_of(m) == t]
            cells += [f"{np.median([a[m] for m in ms]):.4f}", f"{np.median([b[m] for m in ms]):.4f}",
                      f"{np.median([a[m] / b[m] for m in ms]):.2f}"]
        lines.append(f"{PROJ_SHORT[t]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out.append("\n".join(lines))
    # Allocation summaries.
    tau = load("allocation/p3_tau.json")
    alpha = load("allocation/q2_alpha_search.json")
    lines = [r"\begin{table}[h]", r"\centering",
             r"\caption{Selection records (calibration/development data only). P3: pooled development NLL "
             r"(32 sequences, 16{,}352 scored tokens per sparsity) for each $\tau$. Q2: chosen $\alpha$ per projection "
             r"and fold/store plan. Q3/Q3m: bit histograms by projection type (counts of 2/3/4/8-bit projections, 28 "
             r"layers each) and summed calibration output MSE of the map (Q2 at the same budget for reference).}",
             r"\label{tab:t1alloc}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lp{11.4cm}@{}}", r"\toprule"]
    tau_cells = "; ".join(
        f"$\\tau{{=}}{t}$: {tau['development'][t]['per_sparsity']['0.5']['mean_nll']:.3f} / "
        f"{tau['development'][t]['per_sparsity']['0.75']['mean_nll']:.3f} (pooled {tau['development'][t]['mean_nll']:.3f})"
        for t in ("0.5", "1.0", "2.0"))
    lines.append(f"P3 dev.\\ NLL 50\\%/75\\% & {tau_cells}; winner $\\tau{{=}}{tau['winner']}$ \\\\")
    for b in ("8", "4", "3"):
        cnt = Counter(alpha["bits"][b]["alphas"].values())
        comp = Counter(p["compensation"] for p in S[f"q2_b{b}"]["projections"])
        lines.append(f"Q2 INT{b} $\\alpha$ & " + ", ".join(f"$\\alpha{{=}}{k:g}$: {cnt[k]}" for k in (0.0, 0.5, 1.0))
                     + f"; folded {comp['fold']}, stored {comp['store']} \\\\")
    for c in ("q3_b4", "q3_b3", "q3m_b4", "q3m_b3"):
        a = load(f"allocation/{c}.json")
        by = defaultdict(Counter)
        for m, v in a["bits"].items():
            by[proj_of(m)][v] += 1
        cells = ", ".join(f"{PROJ_SHORT[t]} " + "/".join(str(by[t][k]) for k in (2, 3, 4, 8)) for t in PROJ)
        bq = c[-1]
        lines.append(f"{c.replace('_', r'\_')} & {cells}; $\\Sigma$MSE {D[c]['mse']:.2f} (Q2 {D['q2_b' + bq]['mse']:.2f}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out.append("\n".join(lines))
    # Qualitative.
    qual = load("qualitative_hellaswag.json")
    show = ["fp16", "p1_s50", "p2_s50", "p3_s50", "p2_2to4", "q1_b4", "q2_b4", "q3_b4", "q3m_b4", "q1_b3", "q2_b3",
            "q3m_b3"]
    lines = [r"\begin{table}[h]", r"\centering",
             r"\caption{Qualitative HellaSwag cases: the first eight locked validation IDs (orders 0--7, fixed before "
             r"any result, not chosen by outcome). Each cell gives the ending chosen by raw / length-normalized "
             r"log-likelihood (0--3); bold marks a normalized choice equal to the gold ending.}",
             r"\label{tab:t1qual}", r"\scriptsize", r"\setlength{\tabcolsep}{2.6pt}",
             r"\begin{tabular}{rr" + "c" * len(show) + "}", r"\toprule",
             r"order & gold & " + " & ".join(c.replace("_", r"\_") for c in show) + r" \\", r"\midrule"]
    for e in qual:
        cells = []
        for c in show:
            v = e["conditions"][c]
            cell = f"{v['prediction']}/{v['prediction_norm']}"
            cells.append(f"\\textbf{{{cell}}}" if v["prediction_norm"] == e["text"]["gold"] else cell)
        lines.append(f"{e['order']} & {e['text']['gold']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out.append("\n".join(lines))
    # Candidate scores for order 0.
    e = qual[0]
    t = e["text"]

    def esc(s):
        return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")

    sc = ["fp16", "p2_s50", "p3_s50", "q2_b4", "q1_b3", "q2_b3", "q3_b4", "q3m_b3"]
    lines = [r"\begin{table}[h]", r"\centering",
             r"\caption{Candidate scores for order 0 (gold ending 3). Query: ``" + esc(t["query"]) + r"'' Entries: "
             r"summed log-likelihood of the ending / divided by its character length; bold = acc\_norm choice.}",
             r"\label{tab:t1qual0}", r"\tiny", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular}{p{3.3cm}" + "c" * len(sc) + "}", r"\toprule",
             r"Ending & " + " & ".join(c.replace("_", r"\_") for c in sc) + r" \\", r"\midrule"]
    for i, ch in enumerate(t["choices"]):
        cells = []
        for c in sc:
            v = e["conditions"][c]
            ll, n = v["loglikelihoods"][i], v["n_chars"][i]
            cell = f"{ll:.1f} / {ll / n:.2f}"
            cells.append(f"\\textbf{{{cell}}}" if v["prediction_norm"] == i else cell)
        lines.append(f"{i}: {esc(ch)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out.append("\n".join(lines))
    # Flush the Task 1 floats before the next appendix section starts.
    out.append(r"\clearpage")
    return "\n\n".join(out) + "\n"


# --------------------------------------------------------------------------- prose numbers
def report_numbers(S, D, B):
    print("\n[Conditions]")
    for c in ORDER:
        d = D[c]
        print(f"  {c:7s} bytes {d['bytes']:>11d} ({d['bytes'] / GIB:.3f} GiB, {100 * d['bytes'] / d['dense']:.1f}%) "
              f"wiki {d['wiki']:.3f} c4 {d['c4']:.3f} dNLL {d['d_wiki']:+.4f}/{d['d_c4']:+.4f} "
              f"HS {100 * d['acc']:.2f}/{100 * d['accn']:.2f} (n={d['n']}, d {100 * d['d_acc']:+.2f}/{100 * d['d_accn']:+.2f}) "
              f"sumMSE {d['mse']} cal {d['cal']:.1f} unique {d['unique']} pre512 {d['pre512']:.1f} "
              f"pre2k {d['pre2k']:.1f} dec {d['dec']:.0f} nz {d['nz']:.4f}")
    fp = D["fp16"]
    print(f"  FP16 on first 512 IDs: acc {100 * D['p1_s25']['fp_acc']:.2f} acc_norm {100 * D['p1_s25']['fp_accn']:.2f}")
    print("  peaks (GiB): prefill512", {round(D[c]["peak512"] / GIB, 3) for c in ORDER},
          "prefill2k", {round(D[c]["peak2k"] / GIB, 3) for c in ORDER},
          "decode", {round(D[c]["peakdec"] / GIB, 3) for c in ORDER},
          "calibration", {round(S[c].get("calibration_peak_allocated_bytes", 0) / GIB, 3) for c in ORDER[1:]})
    others = [c for c in ORDER if c != "fp16"]
    print(f"  prefill2k range {min(D[c]['pre2k'] for c in others):.1f}-{max(D[c]['pre2k'] for c in others):.1f} "
          f"(FP16 {fp['pre2k']:.1f}); decode range {min(D[c]['dec'] for c in others):.0f}-"
          f"{max(D[c]['dec'] for c in others):.0f} (FP16 {fp['dec']:.0f}); prefill512 range "
          f"{min(D[c]['pre512'] for c in others):.1f}-{max(D[c]['pre512'] for c in others):.1f} (FP16 {fp['pre512']:.1f})")
    for grp in (["p1_s25", "p2_s25"], ["p1_s50", "p2_s50", "p3_s50", "p2_2to4"], ["p1_s75", "p2_s75", "p3_s75"]):
        print("  prefill2k", {c: round(D[c]["pre2k"], 1) for c in grp})
    cen = S["fp16"]["census"]
    print("  census", cen)
    print("  runtime", {k: S["fp16"]["runtime"][k] for k in ("model_id", "torch", "transformers", "data_repo_commit",
                                                            "attn_implementation", "seed")})
    print("  wiki windows", fp["wiki_w"], "c4 windows", fp["c4_w"], "N", fp["wiki_n"], fp["c4_n"])
    print("\n[Bootstrap]")
    for k, b in B.items():
        w, c4 = b["wikitext"], b["c4_validation"]
        print(f"  {k}: wiki {w['nll_diff']:+.4f} [{w['nll_diff_ci_low']:+.4f},{w['nll_diff_ci_high']:+.4f}] "
              f"c4 {c4['nll_diff']:+.4f} [{c4['nll_diff_ci_low']:+.4f},{c4['nll_diff_ci_high']:+.4f}] "
              f"acc {100 * b['hellaswag_accuracy']['mean_diff']:+.2f} [{100 * b['hellaswag_accuracy']['ci_low']:+.2f},"
              f"{100 * b['hellaswag_accuracy']['ci_high']:+.2f}] accn {100 * b['hellaswag_acc_norm']['mean_diff']:+.2f} "
              f"[{100 * b['hellaswag_acc_norm']['ci_low']:+.2f},{100 * b['hellaswag_acc_norm']['ci_high']:+.2f}] "
              f"n={b['n_hellaswag']}")
    print("\n[P3]")
    tau = load("allocation/p3_tau.json")
    print("  tau dev", {t: (round(v["per_sparsity"]["0.5"]["mean_nll"], 4), round(v["per_sparsity"]["0.75"]["mean_nll"], 4),
                         round(v["mean_nll"], 4), v["n_tokens"]) for t, v in tau["development"].items()},
          "winner", tau["winner"], tau["tie_break"])
    for c in ("p3_s50", "p3_s75"):
        p = S[c]["projections"]
        sp = Counter(round(r["sparsity"], 4) for r in p)
        hi = [(r["module"], round(r["sparsity"], 4), f"{r['sensitivity']:.2e}") for r in p if r["sparsity"] > 0.8]
        z = sum(r["zeros"] for r in p)
        zb = sum(r["zeros"] for r in S["p2_s" + c[-2:]]["projections"])
        print(f"  {c}: sparsities {dict(sp)} high {hi} zeros {z} vs P2 {zb} equal={z == zb}; "
              f"sens range {min(r['sensitivity'] for r in p):.2e}-{max(r['sensitivity'] for r in p):.2e}")
    sens = load("allocation/p3_sensitivity.json")["0.5"]
    med = {t: np.median([v for m, v in sens.items() if proj_of(m) == t]) for t in PROJ}
    print("  P3 sensitivity 50% median by type", {t: round(v, 4) for t, v in med.items()})
    lay = [np.median([v for m, v in sens.items() if layer_of(m) == l]) for l in range(N_LAYERS)]
    print("  P3 sensitivity 50% median by layer", [round(x, 4) for x in lay])
    print("  P2 vs P3 mean calibration MSE 50%", D["p2_s50"]["mse"] / 196, D["p3_s50"]["mse"] / 196,
          "75%", D["p2_s75"]["mse"] / 196, D["p3_s75"]["mse"] / 196)
    for s in (25, 50, 75):
        a = {p["module"]: p["relative_mse"] for p in S[f"p1_s{s}"]["projections"]}
        b = {p["module"]: p["relative_mse"] for p in S[f"p2_s{s}"]["projections"]}
        print(f"  s={s}: P2<P1 in {sum(b[m] < a[m] for m in a)}/196, median rel P1 {np.median(list(a.values())):.4f} "
              f"P2 {np.median(list(b.values())):.4f} median ratio {np.median([a[m] / b[m] for m in a]):.2f}")
    t24 = {p["module"]: p["relative_mse"] for p in S["p2_2to4"]["projections"]}
    print(f"  2:4 median rel {np.median(list(t24.values())):.4f}")
    print("\n[Quantization]")
    alpha = load("allocation/q2_alpha_search.json")
    print("  alpha grid", alpha["grid"], alpha["selection"])
    for b in ("8", "4", "3"):
        print(f"  INT{b}: alphas {dict(Counter(alpha['bits'][b]['alphas'].values()))} "
              f"Q1 sumMSE {D['q1_b' + b]['mse']:.4f} Q2 sumMSE {D['q2_b' + b]['mse']:.4f} "
              f"scale bytes {S['q2_b' + b]['storage']['serialized_scale_bytes']} "
              f"Q2-Q1 bytes {S['q2_b' + b]['packed_bytes'] - S['q1_b' + b]['packed_bytes']}")
    q2s = load("allocation/q3_b4.json")["sensitivity"]
    print("  Q2 INT4 MSE median by type", {t: round(float(np.median([v for m, v in q2s.items() if proj_of(m) == t])), 5)
                                           for t in PROJ})
    print("  Q2 INT4 MSE median by layer", [round(float(np.median([v for m, v in q2s.items() if layer_of(m) == l])), 4)
                                            for l in range(N_LAYERS)])
    for c in ("q3_b4", "q3_b3", "q3m_b4", "q3m_b3"):
        a = load(f"allocation/{c}.json")
        by = defaultdict(Counter)
        for m, v in a["bits"].items():
            by[proj_of(m)][v] += 1
        print(f"  {c}: budget {a['budget_bytes']} final {a['final_bytes']} slack {a['budget_bytes'] - a['final_bytes']} "
              f"hist {dict(Counter(a['bits'].values()))} steps {len(a['steps'])} sumMSE {D[c]['mse']:.4f} "
              f"avg bits {D[c]['avg_bits']:.4f}")
        print("     by type", {t: dict(by[t]) for t in PROJ})
        if "v1_total_calibration_mse" in a:
            print(f"     q2 total {a['q2_uniform_total_calibration_mse']:.4f} v1 total {a['v1_total_calibration_mse']:.4f} "
                  f"start bytes {a['start_bytes']}")
    for f in ("q3_development_diagnostic", "q3m_development_diagnostic"):
        print(f"  {f}", load(f"allocation/{f}.json"))
    shapes = {proj_of(p["module"]): (p["rows"], p["cols"]) for p in S["q2_b4"]["projections"]}
    print("  shapes", shapes)
    print("  Q3m selection seconds", S["q3m_b4"]["selection_seconds"], S["q3m_b4"]["selection_note"])
    st = S["q2_b4"]["storage"]
    print(f"  INT4 packed: excluded FP16 share {st['excluded_fp16_bytes'] / st['packed_bytes']:.3f}, metadata bits/weight "
          f"{8 * st['metadata_bytes'] / st['eligible_params']:.3f}, scales share {st['serialized_scale_bytes'] / st['packed_bytes']:.5f}")
    sp = S["p2_s50"]["storage"]
    print(f"  50% sparse: eligible sparse bytes {sp['eligible_sparse_bytes']} excluded {sp['excluded_fp16_bytes']} "
          f"mask bits/eligible weight 1, value bits {sp['nonzero_value_bits']}")
    r24, r50, rfp = hs_rows("p2_2to4"), hs_rows("p2_s50"), hs_rows("fp16")
    o = sorted(r24)
    print(f"  first-512 acc_norm: 2:4 {100 * np.mean([r24[i]['correct_norm'] for i in o]):.2f} "
          f"P2 50% {100 * np.mean([r50[i]['correct_norm'] for i in o]):.2f} FP16 {100 * np.mean([rfp[i]['correct_norm'] for i in o]):.2f}; "
          f"acc 2:4 {100 * np.mean([r24[i]['correct'] for i in o]):.2f} P2 50% {100 * np.mean([r50[i]['correct'] for i in o]):.2f}")
    k = S["q2_b4"]["projections"]
    sz = {proj_of(p["module"]): p["numel"] for p in k}
    print("  numel ratio down/k", sz["down_proj"] / sz["k_proj"], "q/k", sz["q_proj"] / sz["k_proj"])


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    S, D = collect()
    B = load("bootstrap.json")
    quality_figure(S, D, FIG_DIR / "t1_quality.pdf")
    alloc_figure(S, D, FIG_DIR / "t1_alloc.pdf")
    tables = ["% Auto-generated by scripts/task1_figures.py. Do not edit by hand.", main_table(D), boot_table(B)]
    TABLE_TEX.write_text("\n\n".join(tables) + "\n", encoding="utf-8")
    APPENDIX_TEX.write_text(appendix(S, D, B), encoding="utf-8")
    report_numbers(S, D, B)
    print(f"\nwrote {FIG_DIR / 't1_quality.pdf'}, {FIG_DIR / 't1_alloc.pdf'}, {TABLE_TEX}, {APPENDIX_TEX}")


if __name__ == "__main__":
    main()
