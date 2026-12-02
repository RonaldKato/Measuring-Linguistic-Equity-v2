"""Kruskal-Wallis test of answer richness across languages, per category, with Holm correction."""
import numpy as np
from scipy.stats import kruskal
from .features import clean_text


def richness_tests(long, languages):
    long = long.assign(rich=long.answer.map(lambda t: (lambda w: len(w) * len(set(w)) / max(len(w), 1))(clean_text(t).split())))
    rows = []
    for cat, g in long.groupby("category"):
        groups = [g[g.language == l].rich.values for l in languages]
        H, p = kruskal(*groups)
        n = sum(len(x) for x in groups)
        eps2 = (H - len(groups) + 1) / (n - len(groups))   # epsilon-squared effect size
        rows.append(dict(category=cat, H=float(H), p=float(p), eps2=float(eps2), n=int(n)))
    order = np.argsort([r["p"] for r in rows])
    m = len(rows)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * rows[i]["p"]))
        rows[i]["p_holm"] = running
    return rows


def topic_effects(long, spaces, cfg, reference=None, method="procrustes"):
    """Why do some topics align worse? Item-level retrieval hits, pooled over languages and splits.

    Returns per-topic P@1 and median pivot length, P@1 by length band, and a logistic regression
    hit ~ topic + log(length) + has_digit + language, reporting odds ratios against ``reference``
    (default: the lowest-scoring topic).
    """
    import pandas as pd
    import statsmodels.formula.api as smf
    from .alignment import split_pairs, anchors, fit_map, _ranks
    P = spaces[cfg.pivot]
    piv = long[long.language == cfg.pivot].set_index("pair_id")
    rec = []
    for lang in cfg.languages:
        if lang == cfg.pivot:
            continue
        S = spaces[lang]
        for sd in cfg.seeds:
            tr, te = split_pairs(S, P, sd, cfg.train_frac)
            above, _ = _ranks(S, P, te, fit_map(*anchors(S, P, tr), method, cfg))
            for p, h in zip(te, above == 0):
                t = piv.loc[p, "answer"]
                rec.append((lang, piv.loc[p, "category"], int(h), max(len(t.split()), 1), int(any(c.isdigit() for c in t))))
    d = pd.DataFrame(rec, columns=["lang", "topic", "hit", "ntok", "digit"])
    summ = d.groupby("topic").agg(p1=("hit", "mean"), median_tokens=("ntok", "median"), n=("hit", "size"))
    reference = reference or summ.p1.idxmin()
    d["band"] = pd.cut(d.ntok, [0, 10, 20, 35, 10 ** 6], labels=["<=10", "11-20", "21-35", ">35"])
    bands = d.pivot_table(index="topic", columns="band", values="hit", aggfunc="mean", observed=False)
    d["loglen"] = np.log(d.ntok)
    m = smf.logit(f'hit ~ C(topic, Treatment("{reference}")) + loglen + digit + C(lang)', d).fit(disp=0)
    odds = {}
    for k in m.params.index:
        if k.startswith("C(topic"):
            odds[k.split("[T.")[1].rstrip("]")] = dict(OR=float(np.exp(m.params[k])), p=float(m.pvalues[k]))
    return dict(reference=reference, summary=summ.reset_index().to_dict("records"),
                bands={t: {str(b): (None if pd.isna(v) else float(v)) for b, v in r.items()} for t, r in bands.iterrows()},
                odds_vs_reference=odds, OR_per_loglen=float(np.exp(m.params["loglen"])),
                OR_digit=float(np.exp(m.params["digit"])))
