"""Classifiers: in-language baselines and leakage-free zero-shot transfer from the pivot."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
from .alignment import split_pairs, anchors, fit_map
from .features import clean_text


def _gb(seed):
    # histogram gradient boosting: same depth / rate / rounds as the original GBDT, ~20x faster
    return HistGradientBoostingClassifier(max_iter=80, learning_rate=0.1, max_depth=2, early_stopping=False, random_state=seed)


def in_language(long, cfg, seeds=(0, 1, 2)):
    en = long[long.language == cfg.pivot]
    X = TruncatedSVD(60, random_state=42).fit_transform(
        TfidfVectorizer(max_features=4000, min_df=2, sublinear_tf=True).fit_transform(en.answer.map(clean_text)))
    y = en.category.values
    models = {"Logistic regression": lambda s: LogisticRegression(C=2.0, class_weight="balanced", max_iter=2000),
              "Random forest": lambda s: RandomForestClassifier(150, random_state=s),
              "Gradient boosting": _gb}
    res, maj = {m: [] for m in models}, []
    for s in seeds:
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=s, stratify=y)
        maj.append(float(np.mean(yb == pd.Series(ya).mode()[0])))
        for m, f in models.items():
            p = f(s).fit(Xa, ya).predict(Xb)
            res[m].append((accuracy_score(yb, p), f1_score(yb, p, average="macro")))
    return {"models": {m: dict(acc=float(np.mean([a for a, _ in v])), acc_sd=float(np.std([a for a, _ in v])),
                               f1=float(np.mean([f for _, f in v])), f1_sd=float(np.std([f for _, f in v])))
                       for m, v in res.items()},
            "majority": float(np.mean(maj))}


def zero_shot(spaces, cfg, method="procrustes"):
    """Train on pivot items outside the test pairs; test on held-out pairs only (no translation leakage)."""
    P = spaces[cfg.pivot]
    out = {}
    for lang in cfg.languages:
        if lang == cfg.pivot:
            continue
        S = spaces[lang]

        def one(sd):
            tr, te = split_pairs(S, P, sd, cfg.train_frac)
            W = fit_map(*anchors(S, P, tr), method, cfg)
            test = set(te)
            ptr = [p for p in P["ids"] if p not in test]
            ytr = [P["cat"][P["idx"][p]] for p in ptr]
            clf = _gb(sd).fit(P["Z"][[P["idx"][p] for p in ptr]], ytr)
            yte = [P["cat"][P["idx"][p]] for p in te]
            pe = clf.predict(P["Z"][[P["idx"][p] for p in te]])
            pz = clf.predict(S["Z"][[S["idx"][p] for p in te]] @ W)
            return [accuracy_score(yte, pe), accuracy_score(yte, pz), f1_score(yte, pe, average="macro"),
                    f1_score(yte, pz, average="macro"), np.mean(np.array(yte) == pd.Series(ytr).mode()[0])]
        r = np.array(Parallel(n_jobs=-1)(delayed(one)(sd) for sd in cfg.seeds))
        out[lang] = dict(en_acc=r[:, 0].mean(), zs_acc=r[:, 1].mean(), zs_acc_sd=r[:, 1].std(),
                         en_f1=r[:, 2].mean(), zs_f1=r[:, 3].mean(), gap=(r[:, 0] - r[:, 1]).mean(),
                         gap_sd=(r[:, 0] - r[:, 1]).std(), majority=r[:, 4].mean())
    return out
