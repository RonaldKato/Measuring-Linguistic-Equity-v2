"""All paper figures, drawn from results produced by the pipeline."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb"
COL = {"English": "#8a8984", "Swahili": "#2a78d6", "Luganda": "#eb6834", "Runyankore": "#1baf7a",
       "Hausa": "#eda100", "Zulu": "#e87ba4", "French": "#6250d6", "Amharic": "#008300"}
ABBR = {"English": "EN", "Swahili": "SW", "Luganda": "LG", "Runyankore": "RN"}
SHORT = {"Healthcare access": "Access", "Medical history & lifestyle": "Med. hist.", "Mental-health support": "Mental",
         "Recovery: baby care": "Baby care", "Recovery: own health": "Recovery", "Symptoms & concerns": "Symptoms",
         "Traditional practices": "Trad. pract.", "Community & cultural": "Community"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titlesize": 8,
                     "legend.frameon": False, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "ps.fonttype": 42})  # embed TrueType, not Type 3 (ACL pubcheck)


def _save(fig, out, name):
    fig.savefig(Path(out) / f"{name}.pdf")
    plt.close(fig)


def corpus_profile(long, langs, out):
    fig = plt.figure(figsize=(6.3, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1, 1], wspace=0.45)
    ax = fig.add_subplot(gs[0])
    tab = long.pivot_table(index="category", columns="language", values="answer", aggfunc="count")[langs]
    im = ax.imshow(tab.values, cmap="Blues", aspect="auto", vmin=0, vmax=tab.values.max() * 1.15)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.values[i, j]
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=6.3, color="white" if v > 600 else INK)
    ax.set_xticks(range(len(langs))); ax.set_xticklabels(langs, fontsize=6.5, rotation=20)
    ax.set_yticks(range(len(tab))); ax.set_yticklabels(tab.index, fontsize=6.5)
    ax.grid(False); ax.set_title("(a) Usable answers per category")
    toks = long.answer.str.lower().str.split()
    long = long.assign(tokens=toks.map(len), ttr=toks.map(lambda w: len(set(w)) / max(len(w), 1)))
    for k, (col, lab, title) in enumerate([("tokens", "Answer length (tokens)", "(b) Answer length"),
                                           ("ttr", "Type–token ratio", "(c) Lexical diversity")]):
        ax = fig.add_subplot(gs[k + 1])
        bp = ax.boxplot([long[long.language == l][col].values for l in langs], widths=0.55, patch_artist=True,
                        showfliers=False, medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=INK2, lw=0.8),
                        capprops=dict(color=INK2, lw=0.8), boxprops=dict(lw=0))
        for p, l in zip(bp["boxes"], langs):
            p.set_facecolor(COL[l])
        ax.set_xticks(range(1, len(langs) + 1)); ax.set_xticklabels([ABBR.get(l, l[:2].upper()) for l in langs])
        ax.set_title(title); ax.set_ylabel(lab, fontsize=7)
        if col == "ttr":
            ax.set_ylim(0.4, 1.02)
    fig.subplots_adjust(left=0.2, right=0.99, bottom=0.2, top=0.88)
    _save(fig, out, "corpus_profile")


def drift(offsets, out, target_color=COL["Runyankore"]):
    cats = [c for c, v in offsets.items() if any(o != 0 for _, o in v)]
    cats = sorted(cats, key=lambda c: -len(offsets[c]))[:4]
    fig, axs = plt.subplots(1, len(cats), figsize=(6.3, 1.55), sharey=True)
    for ax, c in zip(np.atleast_1d(axs), cats):
        xs = [k for k, _ in offsets[c]]; ys = [o for _, o in offsets[c]]
        ax.step(xs, ys, where="post", color=target_color, lw=1.5)
        ax.axhline(0, color=INK2, lw=0.8, ls=(0, (2, 2)))
        ax.set_title(c, fontsize=7.5); ax.set_xlabel("Position in exported list", fontsize=7)
        ax.text(0.04, 0.92, f"{np.mean(np.array(ys) != 0):.0%} misplaced", transform=ax.transAxes, fontsize=7, va="top")
    np.atleast_1d(axs)[0].set_ylabel("Offset from\ntrue row", fontsize=7)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    _save(fig, out, "drift")


def les(les_gold, les_rel, out, target="Runyankore"):
    rows = [(l, les_gold[l], COL[l], None) for l in les_gold if l != target]
    rows += [(f"{target}\n(exported)", les_rel[target], COL[target], "////"),
             (f"{target}\n(gold)", les_gold[target], COL[target], None)]
    comps = [("C", "Completeness $C$"), ("R", "Richness $\\tilde R$"), ("A", "Alignment $A$")]
    alphas, w = [0.35, 0.65, 1.0], 0.25
    fig, ax = plt.subplots(figsize=(3.1, 2.15))
    for k, (key, _) in enumerate(comps):
        for i, (_, v, c, h) in enumerate(rows):
            ax.bar(i + (k - 1) * w, v[key], w - 0.03, color=c, alpha=alphas[k], hatch=h, edgecolor="white", lw=0)
    for i, (_, v, _, _) in enumerate(rows):
        ax.plot([i - 1.5 * w, i + 1.5 * w], [v["LES"]] * 2, color=INK, lw=1.4)
        ax.text(i, 1.05, f"LES {v['LES']:.2f}", ha="center", fontsize=7, fontweight="bold")
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=6.3)
    ax.set_ylim(0, 1.42); ax.set_yticks([0, .2, .4, .6, .8, 1.0]); ax.set_ylabel("Score")
    ax.legend(handles=[Patch(color=INK2, alpha=a, label=l) for (_, l), a in zip(comps, alphas)] +
              [Line2D([0], [0], color=INK, lw=1.4, label="LES (mean)")], ncol=2, loc="upper right", fontsize=6, handlelength=1.2)
    fig.tight_layout(pad=0.3)
    _save(fig, out, "les")


def budget(curve_gold, curve_rel, out, target="Runyankore"):
    fig, ax = plt.subplots(figsize=(3.1, 2.3))
    series = [(l, curve_gold[l], COL[l], "-", l if l != target else f"{target}, gold") for l in curve_gold]
    series.append((target, curve_rel[target], COL[target], (0, (3, 2)), f"{target}, as exported"))
    for _, cv, col, ls, lab in series:
        xs = sorted(int(k) for k in cv); ys = [cv[k] if k in cv else cv[str(k)] for k in xs]
        ax.plot(xs, ys, color=col, ls=ls, lw=2, marker="o", ms=3.5, mec=SURF, mew=0.8)
        ax.annotate(lab, (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", fontsize=6, va="center")
    ax.set_xscale("log"); ax.set_xticks([100, 250, 500, 1000, 2000]); ax.set_xticklabels(["100", "250", "500", "1k", "2k"])
    ax.set_xlim(85, 12000); ax.set_ylim(0, 0.68)
    ax.set_xlabel("Parallel training pairs (log scale)"); ax.set_ylabel("Retrieval P@1 into English")
    fig.tight_layout(pad=0.3)
    _save(fig, out, "budget")


def transfer(zs_gold, zs_rel, out, target="Runyankore"):
    rows = [(l, zs_gold[l], COL[l], None) for l in zs_gold if l != target]
    rows += [(f"{target}\n(exported)", zs_rel[target], COL[target], "////"), (f"{target}\n(gold)", zs_gold[target], COL[target], None)]
    fig, ax = plt.subplots(figsize=(3.1, 1.95))
    for i, (_, v, c, h) in enumerate(rows):
        ax.bar(i - 0.19, v["en_acc"], 0.36, color=COL["English"], lw=0)
        ax.bar(i + 0.19, v["zs_acc"], 0.36, color=c, hatch=h, edgecolor="white", lw=0, yerr=v["zs_acc_sd"],
               error_kw=dict(ecolor=INK, lw=0.8, capsize=2))
        ax.text(i + 0.19, v["zs_acc"] + v["zs_acc_sd"] + 0.015, f"−{v['gap'] * 100:.1f}", ha="center", fontsize=6.5)
    ax.axhline(np.mean([v["majority"] for _, v, _, _ in rows]), color=INK2, ls=(0, (3, 2)), lw=0.9)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=6.3)
    ax.set_ylim(0, 0.7); ax.set_ylabel("Accuracy")
    ax.legend(handles=[Patch(color=COL["English"], label="English (same pairs)"), Patch(color=INK2, label="Target, zero-shot"),
                       Line2D([0], [0], color=INK2, ls=(0, (3, 2)), lw=0.9, label="Majority class")],
              loc="upper left", ncol=3, fontsize=5.8, handlelength=1.4, columnspacing=0.8)
    fig.tight_layout(pad=0.3)
    _save(fig, out, "transfer")


def clspa(align_gold, align_rel, out, target="Runyankore"):
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 1.9), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axs[0]
    for l, a in align_gold.items():
        h = a["clspa"]["history"]
        ax.plot(range(1, len(h) + 1), h, color=COL[l], lw=2, marker="o", ms=3.5, mec=SURF, mew=0.8, label=l)
    ax.set_yscale("log"); ax.set_xlabel("Sinkhorn–Procrustes round"); ax.set_ylabel(r"$\|W_{t}-W_{t-1}\|_F$")
    ax.set_title("(a) CL-SPA update size"); ax.legend(fontsize=6)
    ax = axs[1]
    items = [(l, align_gold[l], None, ABBR.get(l, l[:2].upper())) for l in align_gold if l != target]
    items += [(target, align_rel[target], "////", "RN\n(exported)"), (target, align_gold[target], None, "RN\n(gold)")]
    for i, (l, a, h, _) in enumerate(items):
        for off, m, alpha in [(-0.19, "procrustes", 1.0), (0.19, "clspa", 0.45)]:
            ax.bar(i + off, a[m]["p1"], 0.36, color=COL[l], alpha=alpha, hatch=h, edgecolor="white", lw=0)
            ax.text(i + off, a[m]["p1"] + 0.012, f"{a[m]['p1']:.2f}", ha="center", fontsize=6, color=INK if alpha == 1 else INK2)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([t[3] for t in items], fontsize=6.5)
    ax.set_ylim(0, 0.75); ax.set_ylabel("P@1"); ax.set_title("(b) Plain Procrustes vs. CL-SPA")
    ax.legend(handles=[Patch(color=INK2, label="Procrustes"), Patch(color=INK2, alpha=0.45, label="CL-SPA")], loc="upper right", ncol=2, fontsize=6)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    _save(fig, out, "clspa")


def topics(top, out):
    cats = top["categories"]; sim = np.array(top["similarity"]); short = [SHORT.get(c, c) for c in cats]
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.55), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axs[0]
    ax.imshow(sim, cmap="Blues", vmin=0.8, vmax=1); ax.grid(False)
    for i in range(len(cats)):
        for j in range(len(cats)):
            ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if sim[i, j] > 0.95 else INK)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(short, rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(len(cats))); ax.set_yticklabels(short, fontsize=6)
    ax.set_title("(a) Topic-profile cosine similarity (scale 0.8–1)")
    ax = axs[1]; ax.axis("off")
    G = nx.Graph(); G.add_nodes_from(short)
    for i in range(len(cats)):
        for j in range(i + 1, len(cats)):
            if sim[i, j] >= 0.5:
                G.add_edge(short[i], short[j], w=sim[i, j])
    pos = nx.circular_layout(G)
    nx.draw_networkx_edges(G, pos, ax=ax, width=[0.4 + 3 * (G[u][v]["w"] - 0.5) for u, v in G.edges()], edge_color=INK2, alpha=0.55)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=170, edgecolors=SURF, linewidths=1.5,
                           node_color=[COL["Runyankore"] if n == "Trad. pract." else COL["Swahili"] for n in G.nodes()])
    for n, (x0, y0) in pos.items():
        ax.text(x0 * 1.22, y0 * 1.22, n, fontsize=6.3, ha="center", va="center")
    ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.35, 1.35)
    ax.set_title("(b) Category network (edges: similarity $\\geq$ 0.5)")
    fig.tight_layout(pad=0.3)
    _save(fig, out, "topics")


def in_language(res, out):
    fig, ax = plt.subplots(figsize=(3.1, 1.8))
    for k, (m, c) in enumerate(zip(res["models"], ["#6250d6", "#2a78d6", "#1baf7a"])):
        v = res["models"][m]
        for j, (mu, sd) in enumerate([(v["acc"], v["acc_sd"]), (v["f1"], v["f1_sd"])]):
            ax.bar(j + (k - 1) * 0.26, mu, 0.24, color=c, yerr=sd, error_kw=dict(ecolor=INK, lw=0.8, capsize=2),
                   label=m if j == 0 else None, lw=0)
            ax.text(j + (k - 1) * 0.26, mu + sd + 0.015, f"{mu:.2f}", ha="center", fontsize=6)
    ax.axhline(res["majority"], color=INK2, ls=(0, (3, 2)), lw=0.9)
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([0], [0], color=INK2, ls=(0, (3, 2)), lw=0.9)); l.append("Majority class")
    ax.legend(h, l, fontsize=6, ncol=2, loc="upper right", handlelength=1.2, columnspacing=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Accuracy", "Macro-F1"]); ax.set_ylim(0, 0.8)
    fig.tight_layout(pad=0.3)
    _save(fig, out, "inlanguage")


ABBR.update({"Hausa": "HA", "Zulu": "ZU", "French": "FR", "Amharic": "AM", "Arabic": "AR", "Hindi": "HI"})


def topic_heatmaps(panels, out, name="topics_fidelity"):
    """panels: list of (title, topic_fidelity, topic_effects). Rows = topics sorted by mean P@1,
    labelled with median sentence length; columns = target languages."""
    widths = [len(next(iter([tf]))) for _, tf, _ in panels]
    fig, axs = plt.subplots(1, len(panels), figsize=(6.3, 2.55), gridspec_kw=dict(width_ratios=[max(w, 3) + 3.2 for w in widths]))
    for ax, (title, tf, te) in zip(np.atleast_1d(axs), panels):
        langs = list(tf)
        topics = sorted({t for v in tf.values() for t in v}, key=lambda t: -np.mean([tf[l][t]["p1"] for l in langs]))
        med = {r["topic"]: r["median_tokens"] for r in te["summary"]}
        M = np.array([[tf[l][t]["p1"] for l in langs] for t in topics])
        ax.imshow(M, cmap="Blues", vmin=0, vmax=0.95, aspect="auto"); ax.grid(False)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=6.3,
                        color="white" if M[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(langs))); ax.set_xticklabels([ABBR.get(l, l[:2].upper()) for l in langs], fontsize=6.8)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(topics)))
        ax.set_yticklabels([f"{t}  ({med[t]:.0f} tok)" for t in topics], fontsize=6.5)
        ax.set_title(title, fontsize=7.5, pad=14)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    _save(fig, out, name)


def corruption_and_budget(dod_corr, tico_corr, curve_gold, out, mark=0.7, name="corruption"):
    """(a)(b) P@1 on clean test pairs when a share of TRAINING pairs is mispaired by up to 32 rows;
    (c) P@1 against the number of correctly aligned training pairs."""
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.05), gridspec_kw=dict(width_ratios=[1, 1, 1]))
    for ax, (title, corr) in zip(axs[:2], [("(a) Ugandan answers", dod_corr), ("(b) TICO-19", tico_corr)]):
        ends = []
        for l, cv in corr.items():
            xs = sorted(float(k) for k in cv); ys = [cv[k] if k in cv else cv[str(k)] for k in xs]
            ax.plot([100 * x for x in xs], ys, color=COL[l], lw=1.6, marker="o", ms=2.6, mec=SURF, mew=0.5)
            ends.append([ys[0], ABBR.get(l, l[:2]), COL[l]])
        ends.sort(key=lambda e: e[0])
        for k in range(1, len(ends)):                       # nudge labels apart
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.035)
        for y, lab, c in ends:
            ax.text(-3, y, lab, ha="right", va="center", fontsize=5.8, color=INK)
        ax.axvline(100 * mark, color=INK2, lw=0.8, ls=(0, (2, 2)))
        ax.text(100 * mark + 2, 0.69, "Runyankore\nexport (70%)", fontsize=5.6, color=INK2, va="top")
        ax.set_xlim(-14, 92); ax.set_ylim(0, 0.75); ax.set_xticks([0, 30, 50, 70, 90])
        ax.set_xlabel("Mispaired training pairs (%)", fontsize=7); ax.set_title(title)
    axs[0].set_ylabel("P@1 on clean pairs")
    ax = axs[2]
    for l, cv in curve_gold.items():
        xs = sorted(int(k) for k in cv); ys = [cv[k] if k in cv else cv[str(k)] for k in xs]
        ax.plot(xs, ys, color=COL[l], lw=1.6, marker="o", ms=2.6, mec=SURF, mew=0.5)
        ax.text(xs[-1] * 1.12, ys[-1], ABBR.get(l, l[:2]), fontsize=5.8, va="center")
    ax.set_xscale("log"); ax.set_xticks([100, 250, 500, 1000, 2000]); ax.set_xticklabels(["100", "250", "500", "1k", "2k"])
    ax.set_xlim(80, 3200); ax.set_ylim(0, 0.75); ax.set_xlabel("Correct training pairs (log)", fontsize=7)
    ax.set_title("(c) Translation budget (Ugandan)")
    fig.tight_layout(pad=0.3, w_pad=0.9)
    _save(fig, out, name)
