"""Integrity checks: is the parallel corpus really parallel?

* ``sheet_report``    blanks and non-answers per language and category
* ``drift_offsets``   for a positional export, how far each item sits from its true row
* ``bridge_repair``   blind monotonic re-alignment of a target list against a related bridge list
* ``repair_accuracy`` agreement of the blind repair with the gold row alignment
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def sheet_report(wide, languages):
    rep = {"rows": int(len(wide)), "non_answer_rows": int(wide.non_answer.sum()), "blank_cells": {}, "by_category": {}}
    for lang in languages:
        rep["blank_cells"][lang] = int(wide[lang].isna().sum())
    for cat, g in wide.groupby("category", sort=False):
        rep["by_category"][cat] = {"rows": int(len(g)), **{lang: int(g[lang].notna().sum()) for lang in languages}}
    return rep


def drift_offsets(lists, pivot, target):
    """{category: [(list_index, true_row_offset_in_pivot_positions), ...]} for the positional export."""
    out = {}
    for cat, by_lang in lists.items():
        pos_of_row = {r: i for i, (r, _) in enumerate(by_lang[pivot])}
        out[cat] = [(k, pos_of_row[r] - k) for k, (r, _) in enumerate(by_lang[target]) if r in pos_of_row]
    return out


def _dp_align(S, gap):
    n, m = S.shape
    D = np.full((n + 1, m + 1), -1e9)
    D[0, :] = -gap * np.arange(m + 1)
    D[:, 0] = -gap * np.arange(n + 1)
    B = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        Si, Dp, Dc = S[i - 1], D[i - 1], D[i]
        for j in range(1, m + 1):
            a, b, c = Dp[j - 1] + Si[j - 1], Dp[j] - gap, Dc[j - 1] - gap
            if a >= b and a >= c:
                Dc[j] = a
            elif b >= c:
                Dc[j] = b; B[i, j] = 1
            else:
                Dc[j] = c; B[i, j] = 2
    i, j, pairs = n, m, []
    while i > 0 and j > 0:
        if B[i, j] == 0:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif B[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def bridge_repair(lists, target, bridge, ngram=(2, 4), gap=0.02, quantile=0.90, seed=0):
    """Blindly re-align ``target`` to ``bridge`` within each category using shared character n-grams.

    Returns {category: {target_index: bridge_index}, '_bridge_rows': {category: [row_ids]}}.
    Only matches whose similarity exceeds ``quantile`` of random pairs are kept.
    """
    rng = np.random.default_rng(seed)
    mapping, bridge_rows = {}, {}
    for cat, by_lang in lists.items():
        a = [t for _, t in by_lang[target]]
        b = [t for _, t in by_lang[bridge]]
        bridge_rows[cat] = [r for r, _ in by_lang[bridge]]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, sublinear_tf=True).fit(a + b)
        S = (vec.transform(a) @ vec.transform(b).T).toarray()
        thr = np.quantile(S[rng.integers(0, len(a), 5000), rng.integers(0, len(b), 5000)], quantile)
        mapping[cat] = {i: j for i, j in _dp_align(S - thr, gap) if S[i, j] > thr}
    mapping["_bridge_rows"] = bridge_rows
    return mapping


def repair_accuracy(lists, mapping, target):
    tot = ok = moved = 0
    for cat, m in mapping.items():
        if cat == "_bridge_rows":
            continue
        rows = mapping["_bridge_rows"][cat]
        for k, j in m.items():
            tot += 1
            ok += lists[cat][target][k][0] == rows[j]
            moved += k != j
    n_items = sum(len(by[target]) for by in lists.values())
    return {"target_items": n_items, "matched": tot, "correct": ok, "accuracy": ok / max(tot, 1),
            "moved": moved, "coverage": tot / max(n_items, 1)}
