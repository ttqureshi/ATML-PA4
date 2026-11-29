"""Task 2 figures and tables for the PA4 report.

Reads only saved result files and writes:
  report/figures/t2_attention.pdf    exact attention cost + MQAR forward sweep
  report/figures/t2_mqar.pdf         MQAR learning curves + distance-by-load heatmap
  report/sections/task2_tables.tex   LaTeX tables used by sections/task2.tex
  report/sections/appendix_task2.tex supplementary grids (Part A, pack benchmark, per-seed MQAR)
It also prints every number quoted in the prose of sections/task2.tex.

Results directory: <repo>/task2/results_export by default,
override with the environment variable PA4_T2_RESULTS.
Run with plain `python scripts/task2_figures.py`.
"""

from __future__ import annotations

import glob
import json
import math
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path(os.environ.get("PA4_T2_RESULTS", Path(__file__).resolve().parents[2] / "task2/results_export"))
REPORT = Path(__file__).resolve().parents[1]
FIG_DIR = REPORT / "figures"
TABLE_TEX = REPORT / "sections" / "task2_tables.tex"
APPENDIX_TEX = REPORT / "sections" / "appendix_task2.tex"

# Qwen2.5-1.5B-Instruct KV dimensions. Checked below against the FP16 byte records.
N_LAYERS, H_KV, D_H = 28, 2, 128
GROUP, INDEX_BYTES, SINK, RECENT = 64, 4, 8, 64
# MQAR model parameter counts, from task2/src/model.py (MQARModel(kind) trainable parameters).
PARAMS = {"linear": 460032, "gated": 460296}
BOOT_RESAMPLES, BOOT_SEED = 2000, 6304

BINS = ["[0,32)", "[32,64)", "[64,128)", "[128,256)"]
UPDATES = [500, 1000, 1500, 2000, 3000, 4500]
NAMES = {"dense": "Dense", "window": "Window $W{=}64$", "mixed": "Local/dilated",
         "linear": "Linear (ELU+1)", "gated": "Gated linear (B3)"}
PLAIN = {"dense": "Dense", "window": "Window", "mixed": "Local/dilated", "linear": "Linear", "gated": "Gated lin."}
COLORS = {"dense": "#1f77b4", "window": "#ff7f0e", "mixed": "#2ca02c", "linear": "#d62728", "gated": "#9467bd",
          "tiled": "#ff7f0e", "sdpa": "#2ca02c"}
KV_METHODS = ["fp16", "sink_recent", "question", "int4_token", "int4_channel", "hybrid"]
KV_NAMES = {"fp16": "FP16 reference", "sink_recent": "Sink+recent FP16", "question": "Question-aware FP16",
            "int4_token": "INT4 token-K/token-V", "int4_channel": "INT4 channel-K/token-V",
            "hybrid": "Hybrid FP16 + INT2"}

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "lines.linewidth": 1.1,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def mean_std(values):
    values = list(values)
    return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0)


def pct(m, s=None, digits=1):
    if s is None:
        return f"{100 * m:.{digits}f}"
    return f"{100 * m:.{digits}f}$\\pm${100 * s:.{digits}f}"


# --------------------------------------------------------------------------- Part A
def part_a(fig_axes):
    rows = load("attention.json")
    ax_t, ax_m = fig_axes
    for method, label in (("dense", "Dense (explicit)"), ("tiled", "Tiled online softmax"), ("sdpa", "PyTorch SDPA")):
        for dtype, ls, mk in (("float16", "-", "o"), ("float32", "--", "s")):
            sel = sorted((r for r in rows if r["method"] == method and r["dtype"] == dtype and r["status"] == "ok"),
                         key=lambda r: r["length"])
            L = [r["length"] for r in sel]
            t = [1e3 * np.mean(r["forward_backward"]["seconds_samples"]) for r in sel]
            e = [1e3 * np.std(r["forward_backward"]["seconds_samples"], ddof=1) for r in sel]
            mem = [r["forward_backward"]["peak_allocated_bytes"] / 2**20 for r in sel]
            lab = f"{label}, {'FP16' if dtype == 'float16' else 'FP32'}"
            ax_t.errorbar(L, t, yerr=e, color=COLORS.get(method, "#1f77b4"), ls=ls, marker=mk, ms=2.5, label=lab,
                          capsize=1.5)
            ax_m.plot(L, mem, color=COLORS.get(method, "#1f77b4"), ls=ls, marker=mk, ms=2.5, label=lab)
    for ax in (ax_t, ax_m):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("sequence length $L$ (tokens)")
        ax.set_xticks([256, 1024, 4096, 8192])
        ax.set_xticklabels(["256", "1k", "4k", "8k"])
    ax_t.set_ylabel("forward+backward time (ms)")
    ax_t.set_title("(a) fwd+bwd time, mean$\\pm$sd, n=10")
    ax_m.set_ylabel("peak allocated (MiB)")
    ax_m.set_title("(b) peak allocated, fwd+bwd")
    ax_m.annotate("dense not run\nat $L$=8192", xy=(4096, 4400), xytext=(256, 1800), fontsize=5.5,
                  arrowprops=dict(arrowstyle="->", lw=0.5))
    return rows


def part_a_table(rows):
    def get(method, dtype, length):
        for r in rows:
            if r["method"] == method and r["dtype"] == dtype and r["length"] == length:
                return r
        return None

    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Exact attention ($B{=}2$, $H{=}4$, $d_h{=}64$, T4): max absolute error vs.\ dense FP32 at $L{=}4096$ "
             r"($\nabla Q$ on FP32 copies), mean time of 10 runs, peak allocated memory in forward+backward.}",
             r"\label{tab:t2attn}", r"\scriptsize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{llcccrrrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{max $|\Delta|$ at $L{=}4096$} & \multicolumn{2}{c}{FP16, $L{=}4096$} "
             r"& \multicolumn{2}{c}{FP16, $L{=}8192$} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"Operator & Backend & out FP32 & out FP16 & $\nabla Q$ & fwd / f+b (ms) & peak (MiB) "
             r"& fwd / f+b (ms) & peak (MiB) \\", r"\midrule"]
    for method, label in (("dense", "Dense explicit"), ("tiled", "Tiled (tile 128)"), ("sdpa", "SDPA")):
        a32, a16, b16 = get(method, "float32", 4096), get(method, "float16", 4096), get(method, "float16", 8192)
        backend = {"dense": "matmul+softmax", "tiled": "Python loop, autograd"}.get(method, a16.get("backend", ""))
        backend = backend.replace("_", r"\_")
        def tm(r):
            return f"{1e3 * r['forward']['seconds_mean']:.2f} / {1e3 * r['forward_backward']['seconds_mean']:.1f}"
        e32 = "ref." if method == "dense" else f"{a32['output_error']['max_abs']:.1e}"
        g = "ref." if method == "dense" else f"{a32['grad_error']['query']['max_abs']:.1e}"
        tail = ("\\multicolumn{2}{c}{skipped (not forced)}" if b16["status"] != "ok"
                else f"{tm(b16)} & {b16['forward_backward']['peak_allocated_bytes'] / 2**20:.0f}")
        lines.append(f"{label} & {backend} & {e32} & {a16['output_error']['max_abs']:.1e} & {g} & {tm(a16)} & "
                     f"{a16['forward_backward']['peak_allocated_bytes'] / 2**20:.0f} & {tail} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    print("\n[Part A]")
    for r in rows:
        if r["status"] != "ok":
            print("  not run:", r["method"], r["dtype"], r["length"], r.get("note"))
    for method in ("dense", "tiled", "sdpa"):
        for dt in ("float32", "float16"):
            errs = [r["output_error"]["max_abs"] for r in rows if r["method"] == method and r["dtype"] == dt
                    and r["status"] == "ok" and "max_abs" in r.get("output_error", {})]
            gq = [max(r["grad_error"][k]["max_abs"] for k in ("query", "key", "value")) for r in rows
                  if r["method"] == method and r["dtype"] == dt and "grad_error" in r]
            print(f"  {method} {dt}: max out err over L<=4096 {max(errs):.2e}; max grad err (fp32 recompute) "
                  f"{max(gq):.2e}")
    for L in (4096, 8192):
        s, t, d = get("sdpa", "float16", L), get("tiled", "float16", L), get("dense", "float16", L)
        print(f"  L={L} fp16 f+b ms: sdpa {1e3 * s['forward_backward']['seconds_mean']:.2f}, tiled "
              f"{1e3 * t['forward_backward']['seconds_mean']:.1f}, dense "
              f"{'-' if d['status'] != 'ok' else round(1e3 * d['forward_backward']['seconds_mean'], 1)}; "
              f"peak MiB fwd-only tiled {t['forward']['peak_allocated_bytes'] / 2**20:.0f} f+b tiled "
              f"{t['forward_backward']['peak_allocated_bytes'] / 2**20:.0f} sdpa "
              f"{s['forward_backward']['peak_allocated_bytes'] / 2**20:.0f}"
              + ("" if d["status"] != "ok" else f" dense {d['forward_backward']['peak_allocated_bytes'] / 2**20:.0f}"))
    print("  SDPA backends:", sorted({r.get("backend") for r in rows if r["method"] == "sdpa"}))
    d, s = get("dense", "float16", 4096), get("sdpa", "float16", 4096)
    print(f"  L=4096 fp16 dense/SDPA: time x{d['forward_backward']['seconds_mean'] / s['forward_backward']['seconds_mean']:.1f},"
          f" peak x{d['forward_backward']['peak_allocated_bytes'] / s['forward_backward']['peak_allocated_bytes']:.1f}")
    return "\n".join(lines)


def forward_sweep(ax):
    sweep = load("forward_sweep.json")
    by = defaultdict(list)
    for r in sweep["rows"]:
        by[r["kind"]].append(r)
    print("\n[Forward sweep, B=1, fixed random tokens]")
    for kind in ("dense", "window", "mixed", "linear", "gated"):
        sel = sorted(by[kind], key=lambda r: r["length"])
        ok = [r for r in sel if r["status"] == "ok"]
        ax.plot([r["length"] for r in ok], [1e3 * r["seconds_mean"] for r in ok], marker="o", ms=2.5,
                color=COLORS[kind], label=PLAIN[kind])
        for r in sel:
            print(f"  {kind:6s} T={r['length']:5d} {1e3 * r.get('seconds_mean', float('nan')):9.2f} ms  "
                  f"n={len(r.get('seconds_samples', []))} peak {r.get('peak_allocated_bytes', 0) / 2**20:8.1f} MiB "
                  f"[{r['storage']}]")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([256, 1024, 4096, 8192])
    ax.set_xticklabels(["256", "1k", "4k", "8k"])
    ax.set_xlabel("sequence length $T$ (tokens)")
    ax.set_ylabel("forward time (ms), B=1")
    ax.set_title("(c) MQAR model, forward only")
    ax.legend(frameon=False, loc="upper left")
    return sweep


# --------------------------------------------------------------------------- Part B
def load_curves():
    jobs = defaultdict(list)
    for path in sorted(glob.glob(str(RESULTS / "learning_curves" / "*.json"))):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        jobs[(d["kind"], d["K"], d["regime"])].append(d)
    for key, ds in jobs.items():
        assert len(ds) == 3, (key, len(ds))
        assert sorted(d["seed"] for d in ds) == [6304, 6305, 6306]
        assert all(d["updates"] == 4500 for d in ds)
    return jobs


JOB_ORDER = [("dense", 4, "mixed"), ("dense", 8, "mixed"), ("dense", 16, "mixed"), ("dense", 16, "near"),
             ("window", 4, "near"), ("window", 8, "near"), ("window", 16, "near"), ("window", 16, "mixed"),
             ("mixed", 4, "mixed"), ("mixed", 16, "mixed"),
             ("linear", 4, "mixed"), ("linear", 8, "mixed"), ("linear", 16, "mixed"), ("gated", 16, "mixed")]


def mqar_figure(jobs, path):
    fig = plt.figure(figsize=(6.6, 2.1))
    gs = fig.add_gridspec(1, 3, left=0.065, right=0.56, bottom=0.34, top=0.90, wspace=0.32)
    gh = fig.add_gridspec(1, 1, left=0.745, right=0.94, bottom=0.18, top=0.90)
    for i, K in enumerate((4, 8, 16)):
        ax = fig.add_subplot(gs[0, i])
        for (kind, k, regime) in JOB_ORDER:
            if k != K:
                continue
            ds = jobs[(kind, k, regime)]
            acc = np.array([[c["development"]["accuracy"] for c in d["learning_curve"]] for d in ds])
            ls = "-" if regime == "mixed" else ":"
            if kind == "dense" and K == 16 and regime == "mixed":
                for row in acc:
                    ax.plot(UPDATES, row, color=COLORS[kind], ls=ls, lw=0.8)
                continue
            ax.plot(UPDATES, acc.mean(0), color=COLORS[kind], ls=ls, marker="o", ms=1.8)
            ax.fill_between(UPDATES, acc.min(0), acc.max(0), color=COLORS[kind], alpha=0.18, lw=0)
        ax.axhline(1 / K, color="gray", lw=0.6, ls="--")
        ax.set_ylim(0, 1.04)
        ax.set_xticks([500, 2000, 4500])
        ax.set_xticklabels(["0.5k", "2k", "4.5k"])
        ax.set_xlabel("optimizer update")
        if i == 0:
            ax.set_ylabel("development accuracy")
        else:
            ax.set_yticklabels([])
        ax.set_title(f"({'abc'[i]}) K={K}")
    handles = [plt.Line2D([], [], color=COLORS[k], lw=1.4, label=PLAIN[k])
               for k in ("dense", "window", "mixed", "linear", "gated")]
    handles += [plt.Line2D([], [], color="k", ls="-", lw=1, label="trained mixed"),
                plt.Line2D([], [], color="k", ls=":", lw=1, label="trained near"),
                plt.Line2D([], [], color="gray", ls="--", lw=0.6, label="1/K chance")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=4, frameon=False,
               fontsize=5.6, handlelength=1.8, columnspacing=1.0)
    ax = fig.add_subplot(gh[0, 0])
    mat, labels = [], []
    short = {"mixed": "mix", "near": "near"}
    for key in JOB_ORDER:
        ds = jobs[key]
        mat.append([np.mean([d["test"]["by_bin"][b]["accuracy"] for d in ds]) for b in BINS])
        labels.append(f"{PLAIN[key[0]]} K{key[1]} {short[key[2]]}")
    mat = np.array(mat)
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            ax.text(c, r, f"{100 * mat[r, c]:.0f}", ha="center", va="center", fontsize=4.8,
                    color="black" if mat[r, c] > 0.6 else "white")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["0-31", "32-63", "64-127", "128+"], fontsize=5.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=5)
    ax.set_xlabel("source-query distance (tokens)")
    ax.set_title("(d) test acc. (%) by distance")
    ax.axvline(1.5, color="white", lw=0.6, ls=":")
    cax = fig.add_axes([0.95, 0.18, 0.012, 0.72])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=5)
    fig.savefig(path)
    plt.close(fig)
    return mat


def mqar_table(jobs):
    theory = load("analysis.json")["theory_T256"]
    access = {"dense": f"{theory['dense_pairs_per_layer']:,} pairs".replace(",", "{,}"),
              "window": f"{theory['window_pairs_per_layer']:,} pairs".replace(",", "{,}"),
              "mixed": f"{theory['mixed_pairs_per_layer']:,} pairs".replace(",", "{,}"),
              "linear": f"{theory['linear_state_bytes'] // 2:,} B state".replace(",", "{,}"),
              "gated": f"{theory['gated_state_bytes'] // 2:,} B state".replace(",", "{,}")}
    head = r"Model (train) & $K$ & Near & Far & Mixed & Loss"
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{MQAR final-test accuracy (\%), mean$\pm$sd over 3 seeds, each model at its training $K$ "
             r"($1{,}024K$ queries per regime). Chance: 1.6\% (labels), $100/K$\% (values present). Loss: training loss at update 4{,}500.}",
             r"\label{tab:t2mqar}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lrrrrr@{\hspace{10pt}}lrrrrr}", r"\toprule",
             head + " & " + head + r" \\", r"\midrule"]
    short = {"dense": "Dense", "window": "Window", "mixed": "Loc./dil.", "linear": "Linear", "gated": "Gated B3"}
    print("\n[MQAR test accuracy, mean/sd over 3 seeds; final-update train loss]")
    rows = []
    for key in JOB_ORDER:
        kind, K, regime = key
        ds = jobs[key]
        cells = []
        for reg in ("near", "far", "mixed"):
            m, s = mean_std(d["test"]["by_regime"][reg]["accuracy"] for d in ds)
            cells.append(pct(m, s))
        lm, ls_ = mean_std(d["learning_curve"][-1]["train_loss"] for d in ds)
        n = {reg: ds[0]["test"]["by_regime"][reg]["n"] for reg in ("near", "far", "mixed")}
        rows.append(f"{short[kind]} ({regime}) & {K} & {' & '.join(cells)} & {lm:.2f}")
        seeds = {d["seed"]: round(d["test"]["accuracy"], 4) for d in ds}
        print(f"  {kind:6s} K={K:2d} {regime:5s} near/far/mixed {cells} loss {lm:.3f}+-{ls_:.3f} "
              f"(ln K={math.log(K):.3f}) n={n} overall by seed {seeds}")
    half = (len(rows) + 1) // 2
    for left, right in zip(rows[:half], rows[half:] + [" & & & & & "] * (2 * half - len(rows))):
        lines.append(f"{left} & {right} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    print("  cost column (text):", access)
    print("  theory T=256:", theory)
    print(f"  gated extra params: {PARAMS['gated'] - PARAMS['linear']} "
          f"({100 * (PARAMS['gated'] - PARAMS['linear']) / PARAMS['linear']:.3f}% of {PARAMS['linear']})")
    # B3 pre-registered contrast: gated minus linear at K=16, far and near.
    for reg in ("far", "near"):
        g = [d["test"]["by_regime"][reg]["accuracy"] for d in sorted(jobs[("gated", 16, "mixed")], key=lambda d: d["seed"])]
        l = [d["test"]["by_regime"][reg]["accuracy"] for d in sorted(jobs[("linear", 16, "mixed")], key=lambda d: d["seed"])]
        diff = [a - b for a, b in zip(g, l)]
        print(f"  B3 {reg}: gated {np.mean(g):.4f} linear {np.mean(l):.4f} diff per seed "
              f"{[round(100 * x, 2) for x in diff]} pp, mean {100 * np.mean(diff):.2f} pp")
    for key in [("dense", 16, "mixed"), ("gated", 16, "mixed"), ("linear", 16, "mixed")]:
        for d in sorted(jobs[key], key=lambda d: d["seed"]):
            print(f"  curve {key} seed {d['seed']}: " + ", ".join(
                f"{c['update']}:{c['train_loss']:.2f}/{c['development']['accuracy']:.3f}" for c in d["learning_curve"]))
    return "\n".join(lines)


# --------------------------------------------------------------------------- Part C
def eviction_bytes(n):
    return N_LAYERS * 2 * H_KV * D_H * n * 2 + N_LAYERS * n * INDEX_BYTES


def grouped_per_channel(L, bits):
    return (L // GROUP) * (GROUP * bits // 8 + 4) + 2 * (L % GROUP)


def budget(L):
    return 2 * N_LAYERS * H_KV * D_H * grouped_per_channel(L, 4)


def fp16_bytes(L):
    return 4 * N_LAYERS * H_KV * D_H * L


def hybrid_alloc(L):
    best = None
    for g in range(L // GROUP + 1):
        q = g * GROUP
        f = L - q
        if f < SINK + RECENT:
            continue
        total = fp16_bytes(f) + (2 * N_LAYERS * H_KV * D_H * grouped_per_channel(q, 2) if q else 0) \
            + N_LAYERS * (f + q) * INDEX_BYTES
        if total <= budget(L) and (best is None or f > best[0]):
            best = (f, q, total)
    return best


def largest_keep(L):
    b, best, lo, hi = budget(L), 0, 0, L
    while lo <= hi:
        mid = (lo + hi) // 2
        if eviction_bytes(mid) <= b:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best


def paired_boot(a, b, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.integers(0, len(a), size=(BOOT_RESAMPLES, len(a)))
    diffs = (a[idx] - b[idx]).mean(1)
    return float((a - b).mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def kv_tables():
    rows = load("kv_records.json")
    analysis = load("analysis.json")["kv"]
    by = {m: {r["id"]: r for r in rows if r["method"] == m} for m in KV_METHODS}
    ids = sorted(by["fp16"])
    assert all(len(by[m]) == 180 for m in KV_METHODS)
    # Byte accounting checks against the formulas in the text.
    keep, alloc = {}, {}
    for i in ids:
        L = by["fp16"][i]["context_tokens"]
        assert by["fp16"][i]["serialized_bytes"] == fp16_bytes(L)
        assert by["int4_channel"][i]["serialized_bytes"] == budget(L) == by["int4_token"][i]["serialized_bytes"]
        keep[i] = largest_keep(L)
        assert by["question"][i]["serialized_bytes"] == eviction_bytes(keep[i]) <= budget(L)
        alloc[i] = hybrid_alloc(L)
        assert by["hybrid"][i]["serialized_bytes"] == alloc[i][2] <= budget(L)
    boots = {(b["left"], b["right"]): b for b in analysis["paired_bootstrap"]}
    rng = np.random.default_rng(BOOT_SEED)
    extra = {("question", "sink_recent"): None, ("int4_channel", "int4_token"): None}
    for key in extra:
        extra[key] = paired_boot([by[key[0]][i]["exact"] for i in ids], [by[key[1]][i]["exact"] for i in ids], rng)
    nll_boot = {m: paired_boot([by[m][i]["nll"] for i in ids], [by["fp16"][i]["nll"] for i in ids], rng)
                for m in KV_METHODS[1:]}

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    def fmt(x, f):
        return "--" if x is None else f.format(x)

    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{KV cache at budget $M_4(L)$, 180 prompts. $\Delta$EM: paired difference from FP16 (pp), 95\% CI "
             r"from 2{,}000 prompt resamples \cite{efron}.NLL: nats per answer token. KL: $\mathrm{KL}(p_{16}\|p)$ after the prompt and mean "
             r"along the forced answer. Evid.: gold evidence tokens kept in FP16. $|\Delta K|,|\Delta V|$: mean absolute error. Bytes: \% of FP16, mean (range). Lower "
             r"block: EM by factor (90/60/60 prompts per level, descriptive); omitted methods are constant.}",
             r"\label{tab:t2kv}", r"\scriptsize", r"\setlength{\tabcolsep}{2.3pt}",
             r"\begin{tabular}{lrcrrrrrrc}", r"\toprule",
             r"Method & EM & $\Delta$EM [95\% CI] (pp) & NLL & KL prompt & KL forced & Evid. & $|\Delta K|$ "
             r"& $|\Delta V|$ & Bytes \% \\", r"\midrule"]
    print("\n[KV, 180 prompts]")
    for m in KV_METHODS:
        R = [by[m][i] for i in ids]
        em = mean(r["exact"] for r in R)
        if m == "fp16":
            d = "ref."
        else:
            b = boots[(m, "fp16")]
            d = f"${100 * b['mean_diff']:+.1f}$ [${100 * b['ci_low']:+.1f}$, ${100 * b['ci_high']:+.1f}$]"
            assert b["n_resamples"] >= 2000 and b["n"] == 180
        frac = [r["serialized_bytes"] / by["fp16"][r["id"]]["serialized_bytes"] for r in R]
        fr = f"{100 * np.mean(frac):.1f} ({100 * min(frac):.1f}--{100 * max(frac):.1f})" if m != "fp16" else "100"
        lines.append(" & ".join([KV_NAMES[m], f"{100 * em:.1f}", d, fmt(mean(r["nll"] for r in R), "{:.4f}")
                                 if m in ("fp16", "question", "int4_channel", "hybrid")
                                 else fmt(mean(r["nll"] for r in R), "{:.2f}"),
                                 fmt(mean(r["post_prefill_kl"] for r in R) if m != "fp16" else None, "{:.1e}"),
                                 fmt(mean(r["teacher_forced_kl"] for r in R) if m != "fp16" else None, "{:.1e}"),
                                 fmt(None if m == "fp16" else mean(r["evidence_fraction"] for r in R), "{:.3f}"),
                                 fmt(mean(r["k_mean_abs"] for r in R) if m.startswith("int4") or m == "hybrid" else None,
                                     "{:.3f}"),
                                 fmt(mean(r["v_mean_abs"] for r in R) if m.startswith("int4") or m == "hybrid" else None,
                                     "{:.3f}"),
                                 fr]) + r" \\")
        print(f"  {m:12s} EM {em:.4f} NLL {mean(r['nll'] for r in R):.4f} (median {np.median([r['nll'] for r in R]):.4f})"
              f" KLp {mean(r['post_prefill_kl'] for r in R):.2e} KLf {mean(r['teacher_forced_kl'] for r in R):.2e}"
              f" evid {mean(r['evidence_fraction'] for r in R)} min evid "
              f"{min([r['evidence_fraction'] for r in R if r['evidence_fraction'] is not None], default=None)}"
              f" bytes% {100 * np.mean(frac):.2f} [{100 * min(frac):.2f},{100 * max(frac):.2f}]"
              f" live MiB {mean(r['live_bytes'] for r in R) / 2**20:.1f} gpuKV MiB {mean(r['gpu_kv_bytes'] for r in R) / 2**20:.1f}"
              f" score s {mean(r['score_seconds'] for r in R):.3f} prefill s {mean(r['prefill_seconds'] for r in R):.2f}"
              f" decode s {mean(r['decode_seconds'] for r in R):.2f} peak GiB {max(r['peak_allocated_bytes'] for r in R) / 2**30:.2f}")
        if m != "fp16":
            print(f"      NLL diff vs fp16 {nll_boot[m][0]:+.4f} CI [{nll_boot[m][1]:+.4f},{nll_boot[m][2]:+.4f}]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\vspace{3pt}"]
    factors = [("target_tokens", [2048, 4096]), ("position", ["start", "middle", "end"]), ("distractors", [0, 2, 8])]
    lines += [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
              r" & \multicolumn{2}{c}{target context} & \multicolumn{3}{c}{evidence position} "
              r"& \multicolumn{3}{c}{distractor records} \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
              r"EM (\%) by factor & 2{,}048 & 4{,}096 & start & middle & end & 0 & 2 & 8 \\", r"\midrule"]
    for m in KV_METHODS:
        R = [by[m][i] for i in ids]
        cells = [f"{100 * mean(r['exact'] for r in R if r[f] == lv):.1f}" for f, levels in factors for lv in levels]
        if len(set(cells)) == 1:
            print(f"  {m}: EM constant across factors ({cells[0]})")
            continue
        lines.append(KV_NAMES[m] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    for key, (d, lo, hi) in extra.items():
        print(f"  EM {key[0]} - {key[1]}: {100 * d:+.1f} pp [{100 * lo:+.1f},{100 * hi:+.1f}]")
    for b in analysis["paired_bootstrap"]:
        print(f"  analysis.json {b['contrast']}: {100 * b['mean_diff']:+.1f} [{100 * b['ci_low']:+.1f},"
              f"{100 * b['ci_high']:+.1f}] n={b['n']} B={b['n_resamples']}")
    ctx = defaultdict(list)
    for i in ids:
        ctx[by["fp16"][i]["target_tokens"]].append(by["fp16"][i]["context_tokens"])
    for t, v in sorted(ctx.items()):
        ks = [keep[i] for i in ids if by["fp16"][i]["target_tokens"] == t]
        al = [alloc[i] for i in ids if by["fp16"][i]["target_tokens"] == t]
        print(f"  target {t}: context tokens {min(v)}-{max(v)} mean {np.mean(v):.0f}; eviction keeps "
              f"{min(ks)}-{max(ks)} positions ({100 * np.mean([k / l for k, l in zip(ks, v)]):.1f}% of context); "
              f"hybrid FP16 {min(a[0] for a in al)}-{max(a[0] for a in al)}, INT2 "
              f"{min(a[1] for a in al)}-{max(a[1] for a in al)} "
              f"(FP16 share {100 * np.mean([a[0] / l for a, l in zip(al, v)]):.1f}%)")
    print("  question tokens:", sorted({by['fp16'][i]['question_tokens'] for i in ids}))
    fails = [(i, by["hybrid"][i]["generation"], round(by["hybrid"][i]["evidence_fraction"], 3))
             for i in ids if not by["hybrid"][i]["exact"]]
    print("  hybrid misses:", fails)
    sr = [by["sink_recent"][i] for i in ids]
    print("  sink_recent evidence by position:",
          {p: round(mean(r["evidence_fraction"] for r in sr if r["position"] == p), 3) for p in ("start", "middle", "end")})
    print("  question evidence min/mean:", min(by["question"][i]["evidence_fraction"] for i in ids),
          mean(by["question"][i]["evidence_fraction"] for i in ids))
    print("  q-aware finite logits all:", all(r["finite_logits"] for r in rows))
    shared = [(by["fp16"][i]["question_fp16_bytes"] + by["fp16"][i]["generated_fp16_bytes"]) / 2**20 for i in ids]
    print(f"  shared FP16 decode component MiB: {min(shared):.2f}-{max(shared):.2f}")
    return "\n".join(lines)


def pack_benchmark():
    rows = load("kv_pack_benchmark.json")
    print("\n[Pack benchmark: medians of 10 warmed-up reps]")
    for r in rows:
        med = {k: 1e3 * float(np.median(r[k])) for k in ("pack_seconds", "unpack_seconds", "fp16_decode_seconds",
                                                         "unpack_decode_seconds")}
        print(f"  B={r['batch']} L={r['length']}: serialized {r['serialized_bytes'] / 2**20:.1f} MiB, dequantized "
              f"{r['dequantized_bytes'] / 2**20:.1f} MiB; pack {med['pack_seconds']:.0f} ms, unpack "
              f"{med['unpack_seconds']:.0f} ms, ref decode {med['fp16_decode_seconds']:.3f} ms, unpack+decode "
              f"{med['unpack_decode_seconds']:.0f} ms (x{med['unpack_decode_seconds'] / med['fp16_decode_seconds']:.0f})"
              f"; n={len(r['pack_seconds'])}")


def appendix_tables(attn_rows, jobs):
    """Supplementary grids for sections/appendix_task2.tex."""
    out = ["% Auto-generated by scripts/task2_figures.py. Do not edit by hand.",
           r"\section{Task 2 supplementary grids}\label{app:t2}"]
    # Full Part A grid.
    lines = [r"\begin{table}[h]", r"\centering",
             r"\caption{Part A full grid (Tesla T4, $B{=}2$, $H{=}4$, $d_h{=}64$). Times are means of 10 warmed-up "
             r"repetitions (ms); peaks are allocated MiB; errors are max absolute differences from dense FP32 "
             r"(gradient of $Q$, $K$, $V$ on FP32 copies, maximum over the three).}",
             r"\label{tab:t2attnfull}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{rllrrrrrr}", r"\toprule",
             r"$L$ & dtype & operator & fwd & f+b & peak fwd & peak f+b & out err & grad err \\", r"\midrule"]
    for r in sorted(attn_rows, key=lambda r: (r["length"], r["dtype"], ["dense", "tiled", "sdpa"].index(r["method"]))):
        dt = "FP16" if r["dtype"] == "float16" else "FP32"
        if r["status"] != "ok":
            lines.append(f"{r['length']} & {dt} & {r['method']} & \\multicolumn{{6}}{{l}}{{not run: {r.get('note', r['status'])}}} \\\\")
            continue
        oe = r.get("output_error", {})
        ge = r.get("grad_error")
        oe_s = f"{oe['max_abs']:.1e}" if "max_abs" in oe else "--"
        ge_s = f"{max(ge[k]['max_abs'] for k in ('query', 'key', 'value')):.1e}" if ge else "--"
        lines.append(f"{r['length']} & {dt} & {r['method']} & {1e3 * r['forward']['seconds_mean']:.2f} & "
                     f"{1e3 * r['forward_backward']['seconds_mean']:.2f} & "
                     f"{r['forward']['peak_allocated_bytes'] / 2**20:.0f} & "
                     f"{r['forward_backward']['peak_allocated_bytes'] / 2**20:.0f} & {oe_s} & {ge_s} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out.append("\n".join(lines))
    # Pack benchmark.
    rows = load("kv_pack_benchmark.json")
    lines = [r"\begin{table}[h]", r"\centering",
             r"\caption{Packed INT4 (channel-K/token-V) cache benchmark on synthetic FP32 $K,V$ for all 28 layers; "
             r"medians of 10 warmed-up repetitions (ms). The reference decode step attends to unquantized FP32 tensors "
             r"of one layer; the unpack+decode step first unpacks the whole cache.}",
             r"\label{tab:t2pack}", r"\scriptsize",
             r"\begin{tabular}{rrrrrrrr}", r"\toprule",
             r"Batch & $L$ & packed MiB & unpacked MiB & pack & unpack & ref.\ decode & unpack+decode \\", r"\midrule"]
    for r in rows:
        med = {k: 1e3 * float(np.median(r[k])) for k in ("pack_seconds", "unpack_seconds", "fp16_decode_seconds",
                                                         "unpack_decode_seconds")}
        lines.append(f"{r['batch']} & {r['length']} & {r['serialized_bytes'] / 2**20:.1f} & "
                     f"{r['dequantized_bytes'] / 2**20:.1f} & {med['pack_seconds']:.0f} & {med['unpack_seconds']:.0f} & "
                     f"{med['fp16_decode_seconds']:.2f} & {med['unpack_decode_seconds']:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out.append("\n".join(lines))
    # Per-seed MQAR.
    lines = [r"\begin{table}[h]", r"\centering",
             r"\caption{MQAR final-test accuracy (\%, all regimes pooled) per seed, with the development accuracy "
             r"at each checkpoint (500, 1k, 1.5k, 2k, 3k, 4.5k updates) for seed 6304.}",
             r"\label{tab:t2seeds}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lrrrrl}", r"\toprule",
             r"Model (train) & $K$ & 6304 & 6305 & 6306 & dev.\ curve, seed 6304 \\", r"\midrule"]
    for key in JOB_ORDER:
        ds = sorted(jobs[key], key=lambda d: d["seed"])
        acc = " & ".join(f"{100 * d['test']['accuracy']:.1f}" for d in ds)
        curve = ", ".join(f"{100 * c['development']['accuracy']:.0f}" for c in ds[0]["learning_curve"])
        lines.append(f"{PLAIN[key[0]]} ({key[2]}) & {key[1]} & {acc} & {curve} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.65))
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.24, top=0.86, wspace=0.42)
    attn_rows = part_a(axes[:2])
    axes[0].legend(frameon=False, fontsize=4.8, loc="upper left", ncol=1, handlelength=2.2)
    forward_sweep(axes[2])
    fig.savefig(FIG_DIR / "t2_attention.pdf")
    plt.close(fig)

    jobs = load_curves()
    mqar_figure(jobs, FIG_DIR / "t2_mqar.pdf")
    tables = ["% Auto-generated by scripts/task2_figures.py. Do not edit by hand.",
              part_a_table(attn_rows), mqar_table(jobs), kv_tables()]
    pack_benchmark()
    TABLE_TEX.write_text("\n\n".join(tables) + "\n", encoding="utf-8")
    APPENDIX_TEX.write_text(appendix_tables(attn_rows, jobs), encoding="utf-8")
    print(f"\nwrote {FIG_DIR / 't2_attention.pdf'}, {FIG_DIR / 't2_mqar.pdf'}, {TABLE_TEX}, {APPENDIX_TEX}")


if __name__ == "__main__":
    main()
