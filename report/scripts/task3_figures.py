"""Task 3 figures and tables for the PA4 report.

Reads only saved result files and writes:
  report/figures/t3_speed.pdf        measured vs analytical speedup, per-token time split, length bins
  report/figures/t3_distill.pdf      distillation loss, common-prefix acceptance by domain, standalone accuracy
  report/sections/task3_tables.tex   LaTeX tables used by sections/task3.tex
  report/sections/appendix_task3.tex supplementary grids (workload, banks, consistency, cost, diagnostics)
It also prints every number quoted in the prose of sections/task3.tex.

Results directory: <repo>/task3/results_export by default (the committed slim
export of the clean Kaggle run), override with the environment variable PA4_T3_RESULTS.
Run with plain `python scripts/task3_figures.py`.
"""

from __future__ import annotations

import gzip
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path(os.environ.get("PA4_T3_RESULTS", Path(__file__).resolve().parents[2] / "task3/results_export"))
REPORT = Path(__file__).resolve().parents[1]
FIG_DIR = REPORT / "figures"
TABLE_TEX = REPORT / "sections" / "task3_tables.tex"
APPENDIX_TEX = REPORT / "sections" / "appendix_task3.tex"

DRAFTS = ["original", "off_policy_seed6304", "off_policy_seed6305", "on_policy_seed6304", "on_policy_seed6305"]
TRAINED = DRAFTS[1:]
NAMES = {"original": "Original 0.5B", "off_policy_seed6304": "Off-policy 6304", "off_policy_seed6305": "Off-policy 6305",
         "on_policy_seed6304": "On-policy 6304", "on_policy_seed6305": "On-policy 6305"}
SHORT = {"original": "orig.", "off_policy_seed6304": "off-6304", "off_policy_seed6305": "off-6305",
         "on_policy_seed6304": "on-6304", "on_policy_seed6305": "on-6305"}
# Okabe-Ito colours (colour-blind safe).
COL = {"original": "#000000", "off_policy_seed6304": "#0072B2", "off_policy_seed6305": "#56B4E9",
       "on_policy_seed6304": "#D55E00", "on_policy_seed6305": "#E69F00"}
MARK = {"original": "o", "off_policy_seed6304": "s", "off_policy_seed6305": "D", "on_policy_seed6304": "^",
        "on_policy_seed6305": "v"}
DOMAINS = ["math", "familiar", "shifted"]
DOMAIN_NAMES = {"math": "math", "familiar": "familiar extr.", "shifted": "shifted extr.", "all": "all 120"}
BANK_NAMES = {"teacher": "teacher (supplied)", "original_draft": "original draft (supplied)",
              "exact_spec_original_gamma4": "exact spec., $\\gamma{=}4$", "teacher_no_rep_penalty": "teacher, no rep.\\ penalty",
              "student_off_policy_seed6304": "own: off-6304", "student_off_policy_seed6305": "own: off-6305",
              "student_on_policy_seed6304": "own: on-6304", "student_on_policy_seed6305": "own: on-6305"}
BOOT_RESAMPLES, BOOT_SEED = 2000, 6304

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "lines.linewidth": 1.1,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    path = RESULTS / name
    if name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def paired_boot(a, b):
    """Same percentile bootstrap as shared/bootstrap.py (2,000 resamples, seed 6304)."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(diff), size=(BOOT_RESAMPLES, len(diff)))
    means = diff[draws].mean(axis=1)
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def ci(m, lo, hi, scale=1.0, digits=3, sign=True):
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    return f"{f.format(scale * m)} [{f.format(scale * lo)}, {f.format(scale * hi)}]"


def tex_ci(d, scale=1.0, digits=3, sign=True):
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    return (f"${f.format(scale * d['mean_diff'])}$ [${f.format(scale * d['ci_low'])}$, "
            f"${f.format(scale * d['ci_high'])}$]")


def tex_escape(text):
    out = []
    for ch in text:
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch in "_{}#%&$":
            out.append("\\" + ch)
        elif ch == "^":
            out.append(r"\^{}")
        elif ch == "~":
            out.append(r"\~{}")
        elif ch == "\n":
            out.append(r"\textbackslash{}n")
        elif ord(ch) > 126:
            out.append("?")
        else:
            out.append(ch)
    return "".join(out)


# --------------------------------------------------------------------------- per-prompt measured acceptance
def per_prompt_acceptance(rows, gamma):
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        if int(r["gamma"]) != gamma:
            continue
        by[r["prompt_id"]][0] += r["speculative"]["accepted"]
        by[r["prompt_id"]][1] += r["speculative"]["examined"]
    return {k: (a / e if e else 0.0) for k, (a, e) in by.items()}


def measured_alpha_diffs(ev):
    out = {}
    orig = ev["benchmarks"]["original"]["rows"]
    for name in TRAINED:
        rows = ev["benchmarks"][name]["rows"]
        for gamma in (2, 4):
            mine, base = per_prompt_acceptance(rows, gamma), per_prompt_acceptance(orig, gamma)
            ids = sorted(set(mine) & set(base))
            out[(name, gamma)] = paired_boot([mine[i] for i in ids], [base[i] for i in ids])
    return out


# --------------------------------------------------------------------------- speed figure
def speedup_curve(alpha, gamma, c, v):
    alpha = np.asarray(alpha, float)
    num = np.where(alpha < 1, (1 - alpha ** (gamma + 1)) / np.maximum(1 - alpha, 1e-12), gamma + 1.0)
    return num / (gamma * c + v)


def speed_figure(an, path):
    es, wl = an["eval_speed"], an["eval_workload"]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.8), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})
    ax = axes[0]
    xs = np.linspace(0.6, 1.0, 200)
    for gamma, ls in ((2, "-"), (4, "--")):
        o = es["original"][str(gamma)]
        ax.plot(xs, speedup_curve(xs, gamma, o["c"], o["v_gamma"]), color="#999999", ls=ls, lw=0.9)
        ax.text(0.903, float(speedup_curve(0.903, gamma, o["c"], o["v_gamma"])) + 0.012, f"$\\hat S$, $\\gamma{{=}}{gamma}$",
                fontsize=5.5, color="#555555", rotation=18 if gamma == 2 else 27)
        if o["break_even_alpha"] is not None:
            ax.axvline(o["break_even_alpha"], color="#999999", ls=":", lw=0.7)
        for name in DRAFTS:
            e = es[name][str(gamma)]
            b = e["bootstrap"]["throughput_ratio_mean"]
            ax.errorbar(e["alpha"], b["mean_diff"], yerr=[[b["mean_diff"] - b["ci_low"]], [b["ci_high"] - b["mean_diff"]]],
                        color=COL[name], marker=MARK[name], ms=3, ls="none", capsize=1.2, lw=0.7,
                        mfc=COL[name] if gamma == 2 else "white")
            ax.plot([e["alpha"]], [e["predicted_speedup"]], color=COL[name], marker="+", ms=4, ls="none", mew=0.7)
    ax.axhline(1.0, color="#000000", lw=0.5)
    ax.set_xlim(0.84, 0.95)
    ax.set_ylim(0.76, 1.08)
    ax.set_xlabel(r"pooled acceptance $\alpha$ (accepted/examined)")
    ax.set_ylabel("speedup vs. target-only")
    ax.set_title("(a) speedup vs. acceptance")
    kinds = [plt.Line2D([], [], color="#555555", marker="o", ls="none", ms=3),
             plt.Line2D([], [], color="#555555", marker="o", mfc="white", ls="none", ms=3),
             plt.Line2D([], [], color="#555555", marker="+", ls="none", ms=4)]
    first = ax.legend(kinds, [r"$S$, $\gamma{=}2$", r"$S$, $\gamma{=}4$", r"$\hat S$ (own $c,v$)"], loc="upper left",
                      frameon=False, fontsize=5, handlelength=0.8, handletextpad=0.3)
    ax.add_artist(first)
    handles = [plt.Line2D([], [], color=COL[n], marker=MARK[n], ls="none", ms=3) for n in DRAFTS]
    ax.legend(handles, [SHORT[n] for n in DRAFTS], loc="lower right", frameon=False, ncol=2, fontsize=5,
              handlelength=0.8, columnspacing=0.4, handletextpad=0.2)

    ax = axes[1]
    parts = [("draft_proposal_s", "draft proposals", "#E69F00"), ("target_verification_s", "target verify / decode", "#0072B2"),
             ("other", "accept+rollback+host", "#CC79A7"), ("prefill_s", "prefill", "#999999")]
    bars = []
    t = es["original"]["2"]["target_only_seconds_per_output_token"]
    bars.append(("target\nonly", {"draft_proposal_s": 0.0, "target_verification_s": t["decode_s"], "other": 0.0,
                                  "prefill_s": t["prefill_s"]}))
    for gamma in (2, 4):
        s = es["original"][str(gamma)]["seconds_per_output_token"]
        bars.append((f"spec.\n$\\gamma{{=}}{gamma}$", {"draft_proposal_s": s["draft_proposal_s"],
                                                     "target_verification_s": s["target_verification_s"],
                                                     "other": s["acceptance_residual_s"] + s["cache_rollback_s"] + s["host_overhead_s"],
                                                     "prefill_s": s["prefill_s"]}))
    for i, (label, comp) in enumerate(bars):
        bottom = 0.0
        for key, plabel, color in parts:
            val = 1e3 * comp[key]
            ax.bar(i, val, bottom=bottom, color=color, width=0.6, label=plabel if i == 1 else None)
            bottom += val
        ax.text(i, bottom + 0.5, f"{bottom:.1f}", ha="center", fontsize=5.5)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars])
    ax.set_ylabel("ms per output token")
    ax.set_ylim(0, 68)
    ax.set_title("(b) time per token, original draft")
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=5, columnspacing=0.6, handlelength=0.9,
              handletextpad=0.3)

    ax = axes[2]
    bins = ["1-16", "17-32", "33-63", "64+"]
    counts = None
    for gamma, ls in ((2, "-"), (4, "--")):
        cell = wl["original"][str(gamma)]["by_output_length"]
        vals = [cell[b]["mean_throughput_ratio"] for b in bins]
        ns = [cell[b]["n_rows"] for b in bins]
        ax.plot(np.arange(4), vals, color="#000000", ls=ls, marker="o", ms=2.5, mfc="white" if gamma == 4 else "#000000",
                label=f"$\\gamma{{=}}{gamma}$")
        counts = ns if counts is None else [f"{a}/{b}" for a, b in zip(counts, ns)]
    ax.axhline(1.0, color="#000000", lw=0.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{b}\n({c})" for b, c in zip(bins, counts)])
    ax.set_xlabel("output tokens (runs at $\\gamma{=}2$/$4$)")
    ax.set_ylabel("mean tok/s ratio (spec./target)")
    ax.set_ylim(0.65, 1.05)
    ax.set_title("(c) by output length, original")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- distillation figure
def distill_figure(logs, an, al, path):
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.8), gridspec_kw={"width_ratios": [1.1, 1.15, 1.0]})
    ax = axes[0]
    for name in TRAINED:
        pts = logs[name]["loss_vs_teacher_scored_tokens"]
        x = np.array([p[0] for p in pts]) / 1e3
        y = np.array([p[1] for p in pts])
        k = 10
        ys = np.convolve(y, np.ones(k) / k, mode="valid")
        ax.plot(x[k - 1:], ys, color=COL[name], lw=0.9, label=SHORT[name])
    ax.axvline(30, color="#999999", ls=":", lw=0.7)
    ax.text(30.5, 0.06, "math $\\to$ short", fontsize=5.5, color="#555555")
    ax.set_ylim(0.04, 0.42)
    ax.set_xlabel("teacher-scored tokens (k)")
    ax.set_ylabel("forward KL per token (nats)")
    ax.set_title("(a) loss, 10-update running mean")
    ax.legend(loc="upper left", frameon=False, ncol=2, handlelength=1.2, columnspacing=0.8)

    ax = axes[1]
    tb = al["summary"]["teacher"]["drafts"]
    meas = an["bank_vs_measured_acceptance"]
    width = 0.15
    for j, name in enumerate(DRAFTS):
        xs = np.arange(3) + (j - 2) * width
        vals = [tb[name]["by_domain"][d]["expected_acceptance"] for d in DOMAINS]
        ax.bar(xs, vals, width=width * 0.95, color=COL[name], label=SHORT[name])
        mv = [meas[name]["measured"]["2"]["by_domain"][d] for d in DOMAINS]
        ax.plot(xs, mv, ls="none", marker="_", ms=4, mew=1.0, color="#000000" if name != "original" else "#999999")
    ax.set_xticks(range(3))
    ax.set_xticklabels(DOMAINS)
    ax.set_ylim(0.70, 0.95)
    ax.set_ylabel(r"$1-\mathrm{TV}$ / measured $\alpha$")
    ax.set_title("(b) teacher-bank $1{-}$TV, measured $\\alpha$ (ticks)")
    ax.legend(loc="upper center", frameon=False, ncol=5, fontsize=5, handlelength=0.8, columnspacing=0.5,
              bbox_to_anchor=(0.5, 1.02))

    ax = axes[2]
    st = an["standalone"]
    groups = ["math", "familiar", "shifted", "all"]
    for j, name in enumerate(TRAINED):
        xs = np.arange(4) + (j - 1.5) * 0.18
        d = [st[name][g]["accuracy_minus_original"] for g in groups]
        m = np.array([100 * x["mean_diff"] for x in d])
        lo = np.array([100 * x["ci_low"] for x in d])
        hi = np.array([100 * x["ci_high"] for x in d])
        ax.errorbar(xs, m, yerr=[m - lo, hi - m], color=COL[name], marker=MARK[name], ms=2.8, ls="none", capsize=1.2,
                    lw=0.7, label=SHORT[name])
    ax.axhline(0, color="#000000", lw=0.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["math\n(60)", "familiar\n(30)", "shifted\n(30)", "all\n(120)"])
    ax.set_ylabel("$\\Delta$ accuracy vs. original (pp)")
    ax.set_title("(c) standalone accuracy")
    ax.set_ylim(-48, 34)
    ax.legend(loc="lower right", frameon=False, fontsize=5, handlelength=0.8, ncol=2, columnspacing=0.5)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- main tables
def speed_table(an):
    es = an["eval_speed"]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Exact speculative sampling, 120 prompts $\times$ 2 repetitions, 64-token EOS-aware cap. "
             r"$\alpha$: accepted/examined; $\alpha_\text{prop}$: accepted/proposed; $\bar\tau$: tokens per target pass; "
             r"$\alpha^*$: break-even of $\hat S$; $S$: mean per-prompt tokens/s ratio to the adjacent target-only run, "
             r"paired-bootstrap 95\% CI (2{,}000 resamples); $S_\text{pool}$: total tokens over total time; "
             r"draft: share of time in draft proposals.}",
             r"\label{tab:t3speed}", r"\scriptsize", r"\setlength{\tabcolsep}{2.6pt}",
             r"\begin{tabular}{lcccccccccccc}", r"\toprule",
             r"Draft & $\gamma$ & $\alpha$ & $\alpha_\text{prop}$ & $\bar\tau$ & passes/tok & $c$ & $v_\gamma$ & $\alpha^*$ "
             r"& $\hat S$ & $S$ [95\% CI] & $S_\text{pool}$ & draft \% \\", r"\midrule"]
    for gamma in (2, 4):
        for name in DRAFTS:
            e = es[name][str(gamma)]
            b = e["bootstrap"]["throughput_ratio_mean"]
            be = "none" if e["break_even_alpha"] is None else f"{e['break_even_alpha']:.3f}"
            lines.append(
                f"{NAMES[name]} & {gamma} & {e['alpha']:.3f} & {e['alpha_accepted_over_proposed']:.3f} & "
                f"{e['mean_emitted_per_round']:.2f} & {e['target_passes_per_output_token']:.3f} & {e['c']:.3f} & "
                f"{e['v_gamma']:.3f} & {be} & {e['predicted_speedup']:.3f} & {b['mean_diff']:.3f} "
                f"[{b['ci_low']:.3f}, {b['ci_high']:.3f}] & {e['measured_speedup_pooled']:.3f} & "
                f"{100 * e['time_shares']['draft_proposal_s']:.1f} \\\\")
        if gamma == 2:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return lines


def draft_table(an, al, alpha_diffs):
    tb = al["summary"]["teacher"]
    st = an["standalone"]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{The five drafts. Left: token-weighted metrics on the supplied teacher prefix bank (3{,}728 "
             r"prefixes, 120 prompts, identical for every draft) and the paired difference in expected acceptance "
             r"$1{-}\mathrm{TV}$ from the original draft (prompt-clustered bootstrap; measured $\Delta\alpha$ in "
             r"Table~\ref{tab:t3dalpha}). Right: standalone accuracy of the draft as a model (512-token math, 32-token "
             r"extraction caps) and its paired difference from the original draft (per-domain grid in "
             r"Table~\ref{tab:t3standalone}). Bootstraps: 2{,}000 resamples.}",
             r"\label{tab:t3drafts}", r"\scriptsize", r"\setlength{\tabcolsep}{1.9pt}",
             r"\begin{tabular}{lcccccccc}", r"\toprule",
             r" & \multicolumn{4}{c}{teacher bank (common prefixes)} & \multicolumn{4}{c}{standalone accuracy (\%)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"Draft & fwd KL & rev KL & $1{-}$TV & $\Delta(1{-}\mathrm{TV})$ [95\% CI] & "
             r"math & $\Delta$ [95\% CI] (pp) & all & $\Delta$ [95\% CI] (pp) \\", r"\midrule"]
    for name in DRAFTS:
        o = tb["drafts"][name]["overall"]
        s = st[name]
        if name == "original":
            dtv, dm, dall = "ref.", "ref.", "ref."
        else:
            dtv = tex_ci(tb["paired_differences"][f"{name}_minus_original"]["expected_acceptance"], digits=3)
            dm = tex_ci(s["math"]["accuracy_minus_original"], scale=100, digits=1)
            dall = tex_ci(s["all"]["accuracy_minus_original"], scale=100, digits=1)
        lines.append(f"{NAMES[name]} & {o['forward_kl']:.3f} & {o['reverse_kl']:.3f} & {o['expected_acceptance']:.3f} & "
                     f"{dtv} & {100 * s['math']['accuracy']:.1f} & {dm} & {100 * s['all']['accuracy']:.1f} & {dall} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return lines


# --------------------------------------------------------------------------- appendix
def appendix(an, al, logs, merges, ev, toy, smoke, banks_build, alpha_diffs):
    L = ["% Auto-generated by scripts/task3_figures.py. Do not edit by hand.", "",
         r"\section{Task 3 supplementary grids}\label{app:t3}", ""]
    # A: workload by domain
    wl = an["eval_workload"]
    L += [r"\begin{table}[h]", r"\centering",
          r"\caption{Speculative execution by workload (120 prompts $\times$ 2 repetitions; 120 math, 60 familiar and "
          r"60 shifted runs per cell). $\alpha$: pooled accepted/examined; passes: target passes per output token; "
          r"$S$: mean per-run tokens/s ratio to target-only; EOS: fraction of speculative runs ending in EOS; "
          r"len: mean output tokens.}",
          r"\label{tab:t3workload}", r"\scriptsize", r"\setlength{\tabcolsep}{2.6pt}",
          r"\begin{tabular}{lc" + "ccccc" * 3 + "}", r"\toprule",
          r" & & \multicolumn{5}{c}{math} & \multicolumn{5}{c}{familiar extraction} & \multicolumn{5}{c}{shifted extraction} \\",
          r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}\cmidrule(lr){13-17}",
          r"Draft & $\gamma$" + r" & $\alpha$ & passes & $S$ & EOS & len" * 3 + r" \\", r"\midrule"]
    for gamma in (2, 4):
        for name in DRAFTS:
            cells = []
            for d in DOMAINS:
                c = wl[name][str(gamma)]["by_domain"][d]
                cells.append(f"{c['alpha_accepted_over_examined']:.3f} & {c['target_passes_per_output_token']:.3f} & "
                             f"{c['mean_throughput_ratio']:.3f} & {c['eos_rate']:.2f} & {c['mean_output_tokens']:.1f}")
            L.append(f"{NAMES[name]} & {gamma} & " + " & ".join(cells) + r" \\")
        if gamma == 2:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # B: alignment on all banks
    S = al["summary"]
    banks = ["teacher", "original_draft", "exact_spec_original_gamma4", "teacher_no_rep_penalty",
             "student_off_policy_seed6304", "student_off_policy_seed6305", "student_on_policy_seed6304",
             "student_on_policy_seed6305"]
    L += [r"\begin{table}[h]", r"\centering",
          r"\caption{Common-prefix alignment of every draft on every bank (token-weighted over the same prefix IDs and "
          r"positions for all drafts): forward KL $D_\mathrm{KL}(p\|q)$ / reverse KL / expected acceptance $1{-}\mathrm{TV}$. "
          r"$n$: scored prefixes. ``own'' banks are each trained student's frozen rollouts (producer checkpoint recorded), "
          r"scored by all five drafts.}",
          r"\label{tab:t3banks}", r"\tiny", r"\setlength{\tabcolsep}{2.4pt}",
          r"\begin{tabular}{lr" + "c" * 5 + "}", r"\toprule",
          "Bank & $n$ & " + " & ".join(SHORT[d] for d in DRAFTS) + r" \\", r"\midrule"]
    for bank in banks:
        cells = []
        for d in DRAFTS:
            o = S[bank]["drafts"][d]["overall"]
            cells.append(f"{o['forward_kl']:.3f}/{o['reverse_kl']:.3f}/{o['expected_acceptance']:.3f}")
        n = S[bank]["drafts"]["original"]["overall"]["n_tokens"]
        L.append(f"{BANK_NAMES[bank]} & {n:,} & ".replace(",", "{,}") + " & ".join(cells) + r" \\")
    L += [r"\midrule"]
    # position split on teacher bank
    for key, label in (("positions_1_64", "teacher, pos.\\ 1--64"), ("positions_65_192", "teacher, pos.\\ 65--192")):
        cells = []
        for d in DRAFTS:
            o = S["teacher"]["drafts"][d][key]
            cells.append(f"{o['forward_kl']:.3f}/{o['reverse_kl']:.3f}/{o['expected_acceptance']:.3f}")
        n = S["teacher"]["drafts"]["original"][key]["n_tokens"]
        L.append(f"{label} & {n:,} & ".replace(",", "{,}") + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # C: on - off paired differences, all banks
    L += [r"\begin{table}[h]", r"\centering",
          r"\caption{On-policy minus off-policy (same seed) paired difference in expected acceptance $1{-}\mathrm{TV}$ "
          r"and forward KL per bank, prompt-clustered bootstrap 95\% CI.}",
          r"\label{tab:t3onoff}", r"\tiny", r"\setlength{\tabcolsep}{3pt}",
          r"\begin{tabular}{lcccc}", r"\toprule",
          r" & \multicolumn{2}{c}{seed 6304} & \multicolumn{2}{c}{seed 6305} \\",
          r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
          r"Bank & $\Delta(1{-}\mathrm{TV})$ & $\Delta$fwd KL & $\Delta(1{-}\mathrm{TV})$ & $\Delta$fwd KL \\", r"\midrule"]
    for bank in banks:
        pdx = S[bank]["paired_differences"]
        cells = []
        for seed in (6304, 6305):
            x = pdx[f"on_policy_seed{seed}_minus_off_policy_seed{seed}"]
            cells += [tex_ci(x["expected_acceptance"], digits=3), tex_ci(x["forward_kl"], digits=3)]
        L.append(f"{BANK_NAMES[bank]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # D: consistency checks
    L += [r"\begin{table}[h]", r"\centering",
          r"\caption{Distributional consistency of exact speculative prefixes ($\gamma{=}4$, original draft) against "
          r"target-generated prefixes at matched prompts, caps and positions: bank A minus bank B, paired over the 120 "
          r"prompts (2{,}000 resamples). Statistics: per-prompt target entropy at the saved positions, the original "
          r"draft's forward KL and $1{-}\mathrm{TV}$ there, and source response length. Last column: intervals excluding "
          r"0 among all 32 overall/domain/bin comparisons.}",
          r"\label{tab:t3consist}", r"\tiny", r"\setlength{\tabcolsep}{1.2pt}",
          r"\begin{tabular}{lccccc}", r"\toprule",
          r"Bank A vs.\ exact spec. & target entropy & fwd KL & $1{-}\mathrm{TV}$ & length (tokens) & excl.\ 0 \\",
          r"\midrule"]
    for key, label in (("target_vs_speculative_consistency", "supplied teacher (penalty 1.1)"),
                       ("target_law_control_consistency", "unpenalized teacher (control)")):
        c = an[key]["overall"]
        L.append(f"{label} & {tex_ci(c['teacher_entropy'], digits=3)} & {tex_ci(c['forward_kl'], digits=3)} & "
                 f"{tex_ci(c['expected_acceptance'], digits=4)} & {tex_ci(c['source_length'], digits=1)} & "
                 f"{an[key]['n_ci_excluding_zero']}/{an[key]['n_comparisons']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # D1: measured acceptance difference vs original
    L += [r"\begin{table}[h]", r"\centering",
          r"\caption{Measured speculative acceptance $\alpha$ of each trained draft minus the original draft's on the same "
          r"120 prompts and seeds (per-prompt pooled accepted/examined over the two repetitions; paired bootstrap, "
          r"2{,}000 resamples).}",
          r"\label{tab:t3dalpha}", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
          r"\begin{tabular}{lcc}", r"\toprule", r"Draft & $\Delta\alpha$, $\gamma{=}2$ [95\% CI] & "
          r"$\Delta\alpha$, $\gamma{=}4$ [95\% CI] \\", r"\midrule"]
    for name in TRAINED:
        cells = []
        for gamma in (2, 4):
            m, lo, hi = alpha_diffs[(name, gamma)]
            cells.append(f"${m:+.4f}$ [${lo:+.4f}$, ${hi:+.4f}$]")
        L.append(f"{NAMES[name]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # D2: standalone grid
    st = an["standalone"]
    assert all(st[n][g]["unextractable"] == 0 and st[n][g]["degenerate_repetition"] == 0 for n in DRAFTS for g in st[n])
    L += [r"\begin{table}[h]", r"\centering",
          r"\caption{Standalone draft accuracy (\%) by domain (512-token math, 32-token extraction caps; 60/30/30 "
          r"prompts). strict: extracted answer equals the gold answer (math: boxed answer, then a \texttt{\#\#\#\#} "
          r"marker, then the last number; extraction: first line); lenient: gold answer appears as a whole word; fmt: "
          r"explicit final-answer marker (math) or one line of at most three words (extraction); trunc: runs that hit "
          r"the cap; len: mean generated tokens. No run was unextractable or flagged as degenerate repetition.}",
          r"\label{tab:t3standalone}", r"\scriptsize", r"\setlength{\tabcolsep}{2.6pt}",
          r"\begin{tabular}{l" + "cccc" * 3 + "c}", r"\toprule",
          r" & \multicolumn{4}{c}{math} & \multicolumn{4}{c}{familiar extraction} & "
          r"\multicolumn{4}{c}{shifted extraction} & all \\",
          r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(lr){14-14}",
          r"Draft & strict & fmt & trunc & len" + r" & strict & lenient & fmt & trunc" * 2 + r" & strict \\",
          r"\midrule"]
    for name in DRAFTS:
        m, f, sh, a = (st[name][g] for g in ("math", "familiar", "shifted", "all"))
        cells = [f"{100 * m['accuracy']:.1f} & {100 * m['format_compliance']:.1f} & {m['truncated']} & "
                 f"{m['mean_generated_tokens']:.0f}"]
        cells += [f"{100 * x['accuracy']:.1f} & {100 * x['accuracy_lenient']:.1f} & {100 * x['format_compliance']:.1f} & "
                  f"{x['truncated']}" for x in (f, sh)]
        L.append(f"{NAMES[name]} & " + " & ".join(cells) + f" & {100 * a['accuracy']:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # E: training and deployment cost
    tr = an["training"]["runs"]
    dep = an["deployment_break_even"]
    L += [r"\begin{table}[h]", r"\centering",
          r"\caption{Distillation cost and deployment break-even (seconds on one T4). Generation: offline teacher-response "
          r"pool (off-policy) or interleaved student rollouts (on-policy). Loss: mean of the first and last 10 updates "
          r"of each category. Saved/request: mean per-prompt latency of the original-draft speculative run minus this "
          r"draft's, and of target-only minus this draft's (negative = slower); a cost is recovered only when this is "
          r"positive.}",
          r"\label{tab:t3cost}", r"\scriptsize", r"\setlength{\tabcolsep}{1.7pt}",
          r"\begin{tabular}{lrrrrrrccccc}", r"\toprule",
          r" & & & & & & & math loss & short loss & \multicolumn{2}{c}{saved/request vs.\ orig.\ (s)} & \\",
          r"\cmidrule(lr){10-11}",
          r"Run & generation & scoring & fwd+loss & backward & merge & upfront & first$\to$last & first$\to$last & "
          r"$\gamma{=}2$ & $\gamma{=}4$ & skipped \\", r"\midrule"]
    for name in TRAINED:
        comp = dep[name]["components_s"]
        gen = comp["offline_teacher_response_preparation"] + comp["student_rollout"]
        m, s = loss_by_category(logs[name])
        pg = dep[name]["per_gamma"]
        L.append(f"{NAMES[name]} & {gen:.0f} & {comp['teacher_scoring']:.1f} & {comp['student_forward_and_loss']:.1f} & "
                 f"{comp['backward']:.1f} & {comp['adapter_merge']:.2f} & {dep[name]['upfront_seconds']:.0f} & "
                 f"{m[0]:.3f}$\\to${m[1]:.3f} & {s[0]:.3f}$\\to${s[1]:.3f} & "
                 f"${pg['2']['seconds_saved_per_request_vs_original_draft']:+.3f}$ & "
                 f"${pg['4']['seconds_saved_per_request_vs_original_draft']:+.3f}$ & "
                 f"{tr[name]['skipped_or_overflowed_steps']}/{tr[name]['optimizer_steps']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # F: ignore-EOS diagnostic + merge error
    di = an["eval_diagnostic_ignore_eos_speed"]
    L += [r"\begin{table}[h]", r"\centering",
          r"\caption{Left: fixed-64-token math diagnostic (24 prompts $\times$ 2 repetitions, EOS ignored for timing "
          r"only). Right: merged-vs-unmerged logit error of each merged FP16 draft on the 8-prompt probe batch "
          r"(334 positions).}",
          r"\label{tab:t3diag}", r"\scriptsize", r"\setlength{\tabcolsep}{2.6pt}",
          r"\begin{tabular}{lcccc@{\hspace{10pt}}cccc}", r"\toprule",
          r" & \multicolumn{2}{c}{$\gamma{=}2$} & \multicolumn{2}{c}{$\gamma{=}4$} & \multicolumn{4}{c}{merge check} \\",
          r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-9}",
          r"Draft & $\hat S$ & $S$ [95\% CI] & $\hat S$ & $S$ [95\% CI] & max $|\Delta z|$ & mean $|\Delta z|$ & "
          r"max $|\Delta p|$ & argmax agr. \\", r"\midrule"]
    for name in DRAFTS:
        cells = []
        for gamma in ("2", "4"):
            e = di[name][gamma]
            b = e["bootstrap"]["throughput_ratio_mean"]
            cells.append(f"{e['predicted_speedup']:.3f} & {b['mean_diff']:.3f} [{b['ci_low']:.3f}, {b['ci_high']:.3f}]")
        if name == "original":
            mcells = "-- & -- & -- & --"
        else:
            mg = merges[name]
            mcells = (f"{mg['max_abs_logit_error']:.3f} & {mg['mean_abs_logit_error']:.4f} & "
                      f"{mg['max_abs_probability_error']:.4f} & {100 * mg['argmax_agreement']:.1f}\\%")
        L.append(f"{NAMES[name]} & " + " & ".join(cells) + f" & {mcells} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # G: aligned disagreements (fixed rule; first teacher-bank familiar and shifted example)
    picks = []
    for ex in al["aligned_disagreements"]["examples"]:
        if ex["bank"] == "teacher" and ex["domain"] in ("familiar", "shifted"):
            if ex["domain"] not in [p["domain"] for p in picks]:
                picks.append(ex)
    L += [r"\begin{table}[h]", r"\centering",
          r"\caption{Aligned prefix-level disagreements, chosen by the fixed rule of the alignment code (largest "
          r"$\mathrm{TV}$ between target and original draft among greedy disagreements, per bank and domain, fixed "
          r"before inspecting text); the first familiar and shifted examples of the teacher bank. Top-2 next tokens "
          r"with probabilities.}",
          r"\label{tab:t3examples}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
          r"\begin{tabular}{lllll}", r"\toprule",
          r"Prompt, position & prefix tail & target & original draft & on-policy 6305 \\", r"\midrule"]

    def top2(items):
        return ", ".join(f"\\texttt{{{tex_escape(repr(t)[1:-1])}}} {p:.2f}" for t, p in items[:2])

    for ex in picks:
        tail = tex_escape(ex["prefix_tail_text"][-28:]) if ex["prefix_tail_text"] else "(empty)"
        L.append(f"\\texttt{{{tex_escape(ex['prompt_id'])}}}, {ex['position']} & ``{tail}'' & {top2(ex['target_top'])} & "
                 f"{top2(ex['drafts']['original']['top'])} & {top2(ex['drafts']['on_policy_seed6305']['top'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return L, picks


def loss_by_category(log):
    u = log["updates"]
    math = [x["loss"] for x in u if x["tokens_by_category"].get("math", 0) > 0]
    short = [x["loss"] for x in u if x["tokens_by_category"].get("math", 0) == 0]
    return (np.mean(math[:10]), np.mean(math[-10:])), (np.mean(short[:10]), np.mean(short[-10:]))


# --------------------------------------------------------------------------- prints
def report_numbers(an, al, logs, merges, ev, toy, smoke, bb, alpha_diffs):
    p = print
    p("\n[Sampler checks]")
    p(f"  toy: n={toy['n_sequences']} len={toy['length']} gamma={toy['gamma']} df={toy['df']} min_expected={toy['min_expected_count']}")
    p(f"  correct chi2={toy['correct_positive_residual']['statistic']:.2f} p={toy['correct_positive_residual']['p_value']:.3f}; "
      f"wrong (residual from p) chi2={toy['wrong_residual_from_target']['statistic']:.1f} p={toy['wrong_residual_from_target']['p_value']}")
    f32, f16 = smoke["fp32"], smoke["fp16_diagnostic"]
    p(f"  smoke FP32 gate {smoke['fp32_gate']} passed={smoke['passed']}: split-prefill {f32['split_prefill_max_abs']:.2e}, "
      f"next-logit {f32['cache']['next_logit_max_abs']:.2e}, target KV {f32['cache']['target_kv_max_abs']:.1e}, "
      f"draft KV {f32['cache']['draft_kv_max_abs']:.1e}, rounds {f32['cache']['rounds']} rej {f32['cache']['rounds_with_rejection']}")
    p(f"  smoke FP16 diag: split-prefill {f16['split_prefill_max_abs']:.3f}, next-logit {f16['cache']['next_logit_max_abs']:.4f}, "
      f"KV {f16['cache']['target_kv_max_abs']}/{f16['cache']['draft_kv_max_abs']}")
    g = bb["generate_equivalence_check"]
    p(f"  bank generate-equivalence max prob gap: teacher {g['teacher']['max_abs_prob_gap']:.2e}, draft "
      f"{g['original_draft']['max_abs_prob_gap']:.2e} over {g['teacher']['n_steps']} steps; records {bb['n_records']}; "
      f"summary {bb['summary']}; versions {bb['versions']}; gen s {bb['generation_seconds']}")

    p("\n[Baseline isolated costs]")
    for gamma in ("2", "4"):
        b = an["baseline_isolated_costs"][gamma]
        p(f"  gamma {gamma}: c={b['c']:.4f} v={b['v_gamma']:.4f} v_tokens_only={b['v_gamma_tokens_only']:.4f} "
          f"draft_step={['%.4f' % x for x in b['draft_step_s']]} target_step={['%.4f' % x for x in b['target_step_s']]} "
          f"verify={['%.4f' % x for x in b['verify_s']]} verify_gamma_tokens={['%.4f' % x for x in b['verify_gamma_tokens_s']]} "
          f"per_len={ {k: (round(v['c'], 3), round(v['v_gamma'], 3)) for k, v in b['per_prompt_length'].items()} }")
        bs = an["baseline_speed"][gamma]
        p(f"  baseline stage original gamma {gamma}: alpha {bs['alpha']:.4f} S {bs['mean_per_prompt_throughput_ratio']:.4f} "
          f"pred {bs['predicted_speedup']:.4f} be {bs['break_even_alpha']:.4f}")
    ws = an["baseline_warm_setup"]
    p(f"  warm setup (gamma {ws['gamma']}, {ws['prompt_tokens']} prompt tokens, {ws['max_new_tokens']} new): first {ws['first']} second {ws['second']}")
    same_acc = same_tok = n = 0
    base = {(r["prompt_id"], r["gamma"], r["repetition"]): r for r in load("baseline.json.gz")["primary"]["rows"]}
    for r in ev["benchmarks"]["original"]["rows"]:
        b = base[(r["prompt_id"], r["gamma"], r["repetition"])]
        n += 1
        same_acc += b["speculative"]["accepted"] == r["speculative"]["accepted"]
        same_tok += b["speculative"]["tokens"] == r["speculative"]["tokens"]
    p(f"  eval-stage original vs baseline-stage original: identical accepted {same_acc}/{n}, identical tokens {same_tok}/{n}")

    p("\n[Eval speed: measured vs predicted]")
    es = an["eval_speed"]
    for gamma in ("2", "4"):
        for name in DRAFTS:
            e = es[name][gamma]
            b = e["bootstrap"]
            a = e["alpha"]
            gm = int(gamma)
            model_tau = (1 - a ** (gm + 1)) / (1 - a)
            s_max = (gm + 1) / (gm * e["c"] + e["v_gamma"])
            s = e["seconds_per_output_token"]
            per_draft_fwd = s["draft_proposal_s"] / e["draft_forwards_per_output_token"]
            per_verify = s["target_verification_s"] / e["target_passes_per_output_token"]
            p(f"  {name:20s} g{gamma}: alpha {a:.4f} prop {e['alpha_accepted_over_proposed']:.4f} c {e['c']:.4f} v {e['v_gamma']:.4f} "
              f"be {e['break_even_alpha']} pred {e['predicted_speedup']:.4f} S {b['throughput_ratio_mean']['mean_diff']:.4f} "
              f"[{b['throughput_ratio_mean']['ci_low']:.4f},{b['throughput_ratio_mean']['ci_high']:.4f}] pooled "
              f"{e['measured_speedup_pooled']:.4f} tps {e['measured_tokens_per_second_speculative']:.2f}/{e['measured_tokens_per_second_target']:.2f} "
              f"dtps {ci(b['throughput_spec_minus_target']['mean_diff'], b['throughput_spec_minus_target']['ci_low'], b['throughput_spec_minus_target']['ci_high'], digits=2)} "
              f"dlat(target-spec) {ci(b['latency_target_minus_spec']['mean_diff'], b['latency_target_minus_spec']['ci_low'], b['latency_target_minus_spec']['ci_high'])}")
            p(f"      tau meas {e['mean_emitted_per_round']:.3f} model {model_tau:.3f}; accepted/round {e['mean_accepted_per_round']:.3f}; "
              f"passes/tok {e['target_passes_per_output_token']:.4f}; draft fwd/tok {e['draft_forwards_per_output_token']:.4f}; "
              f"S_hat(alpha=1) {s_max:.4f}; in-loop s per draft fwd {per_draft_fwd:.4f}, per verify {per_verify:.4f}; "
              f"shares { {k: round(100 * v, 2) for k, v in e['time_shares'].items()} }; ms/tok "
              f"{ {k: round(1e3 * v, 2) for k, v in s.items()} } target-only ms/tok "
              f"{ {k: round(1e3 * v, 2) for k, v in e['target_only_seconds_per_output_token'].items()} }")
            p(f"      eos spec {e['eos_rate']['speculative']:.3f} target {e['eos_rate']['target_only']:.3f}; capped "
              f"{e['length_capped_rate']['speculative']:.3f}/{e['length_capped_rate']['target_only']:.3f}; peak GB "
              f"spec max {e['peak_memory_bytes']['speculative']['max'] / 1e9:.3f} mean {e['peak_memory_bytes']['speculative']['mean'] / 1e9:.3f}"
              f" target max {e['peak_memory_bytes']['target_only']['max'] / 1e9:.3f} mean {e['peak_memory_bytes']['target_only']['mean'] / 1e9:.3f}")
    rows0 = ev["benchmarks"]["original"]["rows"]
    p(f"  resident bytes spec==target in all original rows: "
      f"{all(r['speculative']['resident_memory_bytes'] == r['target_only']['resident_memory_bytes'] for r in rows0)}; "
      f"value {rows0[0]['speculative']['resident_memory_bytes'] / 1e9:.3f} GB")
    p("  measured alpha diff vs original (per-prompt pooled, paired bootstrap):")
    for (name, gamma), v in alpha_diffs.items():
        p(f"    {name} g{gamma}: {ci(*v, digits=4)}")
    p("  workload, original:")
    for gamma in ("2", "4"):
        for k, v in an["eval_workload"]["original"][gamma]["by_output_length"].items():
            p(f"    g{gamma} len {k}: n {v['n_rows']} alpha {v['alpha_accepted_over_examined']:.3f} S {v['mean_throughput_ratio']:.3f} "
              f"passes {v['target_passes_per_output_token']:.3f}")
        for k, v in an["eval_workload"]["original"][gamma]["by_domain"].items():
            p(f"    g{gamma} {k}: alpha {v['alpha_accepted_over_examined']:.3f} S {v['mean_throughput_ratio']:.3f} eos {v['eos_rate']:.3f} len {v['mean_output_tokens']:.1f}")
    p("  ignore-EOS diagnostic (eval stage):")
    for name in DRAFTS:
        for gamma in ("2", "4"):
            e = an["eval_diagnostic_ignore_eos_speed"][name][gamma]
            b = e["bootstrap"]["throughput_ratio_mean"]
            p(f"    {name} g{gamma}: alpha {e['alpha']:.4f} pred {e['predicted_speedup']:.4f} S {b['mean_diff']:.4f} [{b['ci_low']:.4f},{b['ci_high']:.4f}] be {e['break_even_alpha']}")

    p("\n[Wrapper overhead (unmerged PEFT vs merged, off_policy_seed6304)]")
    for gamma in ("2", "4"):
        w = an["wrapper_overhead"][gamma]
        d = w["latency_unmerged_minus_merged"]
        p(f"  g{gamma}: n {w['n_rows']} s/fwd merged {w['merged_draft_seconds_per_forward']:.4f} unmerged {w['unmerged_draft_seconds_per_forward']:.4f} "
          f"ratio {w['draft_forward_overhead_ratio']:.3f} latency {w['mean_latency_s']} dlat {ci(d['mean_diff'], d['ci_low'], d['ci_high'])} "
          f"tps {w['mean_tokens_per_second']} same tokens {w['same_tokens_fraction']:.4f}")

    p("\n[Merge]")
    for name in TRAINED:
        m = merges[name]
        p(f"  {name}: max|dz| {m['max_abs_logit_error']:.4f} mean {m['mean_abs_logit_error']:.4f} max|dp| {m['max_abs_probability_error']:.4f} "
          f"argmax {m['argmax_agreement']:.4f} n {m['n_positions']} merge_cost {m['merge_cost_s']:.2f}s")

    p("\n[Training]")
    for name in TRAINED:
        lg = logs[name]
        tr = an["training"]["runs"][name]
        m, s = loss_by_category(lg)
        gen_tok = sum(lg["rollouts"][c]["generated_tokens_total"] for c in lg["rollouts"])
        gen_s = lg["offline_teacher_response_preparation_s"] + lg["student_rollout_s"]
        p(f"  {name}: steps {tr['optimizer_steps']} skipped {tr['skipped_or_overflowed_steps']} {lg['skipped_steps']} scored {tr['teacher_scored_tokens']} "
          f"(math {lg['math_scored_tokens']}, short {lg['short_scored_tokens']}) e2e {tr['end_to_end_cost_s']:.1f}s peak {tr['peak_memory_bytes'] / 1e9:.3f} GB")
        p(f"      loss math first10 {m[0]:.4f} last10 {m[1]:.4f}; short first10 {s[0]:.4f} last10 {s[1]:.4f}; final_last10 {tr['final_loss_mean_last10']:.4f}")
        p(f"      generation {gen_s:.1f}s for {gen_tok} tokens = {gen_tok / gen_s:.2f} tok/s; phases {lg['phase_seconds']}")
        for cat in ("math", "short"):
            r = lg["rollouts"][cat]
            p(f"      {cat}: presentations {r['n_presentations']} unique {r['n_unique_prompts']} at cap {r['at_response_cap']} "
              f"mean len {r['generated_tokens_mean']:.1f} median {r['generated_tokens_median']} term {r['termination_reasons']}")
    pc = an["training"]["runs"]["off_policy_seed6304"]["parameter_counts"]
    p(f"  params: {pc} adapter share of student backbone {100 * pc['adapter_trainable'] / pc['student_backbone_frozen']:.3f}%")
    p(f"  seed dispersion: {json.dumps(an['training']['seed_dispersion'])}")
    p("  deployment:")
    for name in TRAINED:
        d = an["deployment_break_even"][name]
        p(f"    {name}: upfront {d['upfront_seconds']:.1f} comps { {k: (round(v, 2) if v is not None else None) for k, v in d['components_s'].items()} }")
        for gamma, v in d["per_gamma"].items():
            p(f"      g{gamma}: {v}")

    p("\n[Alignment, overall per bank]")
    S = al["summary"]
    for bank in S:
        for d in DRAFTS:
            o = S[bank]["drafts"][d]["overall"]
            p(f"  {bank:30s} {d:20s} n {o['n_tokens']} fkl {o['forward_kl']:.4f} rkl {o['reverse_kl']:.4f} tv {o['tv']:.4f} "
              f"acc {o['expected_acceptance']:.4f} greedy {o['greedy_agreement']:.4f}")
        for k, v in S[bank]["paired_differences"].items():
            p(f"    {k}: " + "; ".join(f"{m} {ci(x['mean_diff'], x['ci_low'], x['ci_high'], digits=4)}" for m, x in v.items()))
    p("  by domain (teacher, exact_spec, no-rep):")
    for bank in ("teacher", "exact_spec_original_gamma4", "teacher_no_rep_penalty"):
        for d in DRAFTS:
            x = S[bank]["drafts"][d]
            p(f"    {bank} {d}: " + ", ".join(f"{k} acc {v['expected_acceptance']:.4f} fkl {v['forward_kl']:.3f} n {v['n_tokens']}"
                                           for k, v in x["by_domain"].items())
              + f" | 1-64 {x['positions_1_64']['expected_acceptance']:.4f} 65+ {x['positions_65_192']['expected_acceptance']:.4f}")
    p("  bank vs measured (original):", json.dumps(an["bank_vs_measured_acceptance"]["original"]))
    for name in TRAINED:
        bm = an["bank_vs_measured_acceptance"][name]
        p(f"    {name}: teacher bank {bm['bank_expected_acceptance']['teacher']['by_domain']} measured g2 {bm['measured']['2']['by_domain']}")
    for key in ("target_vs_speculative_consistency", "target_law_control_consistency"):
        c = an[key]
        p(f"  {key}: {c['bank_a']} vs {c['bank_b']} excl0 {c['n_ci_excluding_zero']}/{c['n_comparisons']}")
        for m, v in c["overall"].items():
            p(f"    {m}: A {v['mean_a']:.4f} B {v['mean_b']:.4f} diff {ci(v['mean_diff'], v['ci_low'], v['ci_high'], digits=4)} consistent {v['consistent']}")

    p("\n[Standalone]")
    for name in DRAFTS:
        for g in ("all", "math", "familiar", "shifted"):
            s = an["standalone"][name][g]
            d = s.get("accuracy_minus_original")
            ds = "" if d is None else f" diff {ci(d['mean_diff'], d['ci_low'], d['ci_high'], scale=100, digits=1)} pp"
            p(f"  {name:20s} {g:8s}: acc {100 * s['accuracy']:.1f} lenient {100 * s['accuracy_lenient']:.1f} fmt {100 * s['format_compliance']:.1f} "
              f"trunc {s['truncated']} unextr {s['unextractable']} degen {s['degenerate_repetition']} mean tokens {s['mean_generated_tokens']:.1f}{ds}")


def main():
    an = load("analyze.json")
    al = load("alignment.json")
    ev = load("eval.json.gz")
    toy = load("toy_sampler_chisquare.json")
    smoke = load("smoke.json")
    bb = load("prefix_banks_build.json")
    logs = {n: load(f"distill/{n}/train_log.json") for n in TRAINED}
    merges = {n: load(f"merge/{n}/merge_error.json") for n in TRAINED}
    assert an.get("missing") == [] and an.get("gpu_stages_remaining") == [], "analyze.json reports missing outputs"
    FIG_DIR.mkdir(exist_ok=True)

    alpha_diffs = measured_alpha_diffs(ev)
    speed_figure(an, FIG_DIR / "t3_speed.pdf")
    distill_figure(logs, an, al, FIG_DIR / "t3_distill.pdf")

    tables = ["% Auto-generated by scripts/task3_figures.py. Do not edit by hand.", ""]
    tables += speed_table(an) + [""] + draft_table(an, al, alpha_diffs)
    TABLE_TEX.write_text("\n".join(tables) + "\n", encoding="utf-8")
    app, picks = appendix(an, al, logs, merges, ev, toy, smoke, bb, alpha_diffs)
    APPENDIX_TEX.write_text("\n".join(app) + "\n", encoding="utf-8")

    report_numbers(an, al, logs, merges, ev, toy, smoke, bb, alpha_diffs)
    p = print
    p("\n[Appendix examples]")
    for ex in picks:
        p(f"  {ex['prompt_id']} pos {ex['position']} target {ex['target_top'][:2]} orig {ex['drafts']['original']['top'][:2]} "
          f"on6305 {ex['drafts']['on_policy_seed6305']['top'][:2]}")
    p(f"\nwrote {FIG_DIR / 't3_speed.pdf'}, {FIG_DIR / 't3_distill.pdf'}, {TABLE_TEX}, {APPENDIX_TEX}")


if __name__ == "__main__":
    main()
