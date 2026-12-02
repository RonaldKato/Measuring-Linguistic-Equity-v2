"""Map each language into the pivot space and measure retrieval fidelity."""
import numpy as np
from scipy.linalg import orthogonal_procrustes


def sinkhorn(C, reg, iters):
    K = np.clip(np.exp(-C / reg), 1e-12, None)
    n, m = C.shape
    u, v = np.ones(n) / n, np.ones(m) / m
    for _ in range(iters):
        u = (1 / n) / (K @ v + 1e-12)
        v = (1 / m) / (K.T @ u + 1e-12)
    return u[:, None] * K * v[None, :]


def fit_map(X, Y, method, cfg, history=None):
    if method == "none":
        return np.eye(X.shape[1])
    W = orthogonal_procrustes(X, Y)[0]
    if method == "procrustes":
        return W
    if method == "clspa":   # Sinkhorn-refined Procrustes
        for _ in range(cfg.clspa_rounds):
            P = sinkhorn(1 - (X @ W) @ Y.T, cfg.sinkhorn_reg, cfg.sinkhorn_iters)
            Wn = orthogonal_procrustes(X, (P / P.sum(1, keepdims=True)) @ Y)[0]
            delta = float(np.linalg.norm(Wn - W))
            if history is not None:
                history.append(delta)
            W = Wn
            if delta < 1e-4:
                break
        return W
    raise ValueError(method)


def split_pairs(S, P, seed, frac, n_train=None):
    shared = sorted(set(S["ids"]) & set(P["ids"]))
    perm = np.random.default_rng(seed).permutation(len(shared))
    shared = [shared[i] for i in perm]
    nt = int(frac * len(shared))
    train, test = shared[:nt], shared[nt:]
    return (train[:n_train] if n_train else train), test


def anchors(S, P, ids):
    return S["Z"][[S["idx"][p] for p in ids]], P["Z"][[P["idx"][p] for p in ids]]


def _ranks(S, P, test, W):
    sims = (S["Z"][[S["idx"][p] for p in test]] @ W) @ P["Z"].T
    g = sims[np.arange(len(test)), np.array([P["idx"][p] for p in test])][:, None]
    above = (sims > g + 1e-9).sum(1)               # strictly better candidates
    ties = (np.abs(sims - g) <= 1e-9).sum(1)       # candidates identical to the gold (incl. itself)
    return above, ties


def retrieval(S, P, test, W):
    """P@1, P@5, MRR against ALL pivot items, plus strict P@1.

    Text-level (headline): a pivot item with text identical to the gold partner is indistinguishable
    from it, so retrieving it counts as correct. Strict: ties are broken at random (expected value).
    """
    above, ties = _ranks(S, P, test, W)
    return (float(np.mean(above == 0)), float(np.mean(above < 5)), float(np.mean(1 / (above + 1))),
            float(np.mean((above == 0) / ties)))


def run_alignment(spaces, cfg, methods=("none", "procrustes", "clspa")):
    P = spaces[cfg.pivot]
    out = {}
    for lang in cfg.languages:
        if lang == cfg.pivot:
            continue
        S = spaces[lang]
        out[lang] = {}
        for m in methods:
            vals, hist = [], []
            for sd in cfg.seeds:
                tr, te = split_pairs(S, P, sd, cfg.train_frac)
                X, Y = anchors(S, P, tr)
                h = [] if (m == "clspa" and sd == cfg.seeds[0]) else None
                W = fit_map(X, Y, m, cfg, h)
                if h is not None:
                    hist = h
                vals.append(retrieval(S, P, te, W))
            v = np.array(vals)
            out[lang][m] = dict(p1=v[:, 0].mean(), p1_sd=v[:, 0].std(), p5=v[:, 1].mean(), p5_sd=v[:, 1].std(),
                                mrr=v[:, 2].mean(), mrr_sd=v[:, 2].std(), p1_strict=v[:, 3].mean(),
                                n_train=len(tr), n_test=len(te))
            if m == "clspa":
                out[lang][m]["history"] = hist
    return out


def budget_curve(spaces, cfg):
    P = spaces[cfg.pivot]
    out = {}
    for lang in cfg.languages:
        if lang == cfg.pivot:
            continue
        S, out[lang] = spaces[lang], {}
        for nb in cfg.budgets:
            vals = []
            for sd in cfg.seeds:
                tr, te = split_pairs(S, P, sd, cfg.train_frac, nb)
                if len(tr) < nb:
                    continue
                X, Y = anchors(S, P, tr)
                vals.append(retrieval(S, P, te, fit_map(X, Y, "procrustes", cfg))[0])
            if vals:
                out[lang][nb] = float(np.mean(vals))
    return out


def topic_fidelity(spaces, cfg, method="procrustes"):
    """Per-topic P@1: every held-out item is scored in each split, then hits are pooled by topic.

    Returns {language: {topic: {"p1": float, "n": int}}}. Retrieval is still against ALL pivot items,
    so a topic scores low when its items are confused with any other text, not only within the topic.
    """
    P = spaces[cfg.pivot]
    out = {}
    for lang in cfg.languages:
        if lang == cfg.pivot:
            continue
        S, hits = spaces[lang], {}
        for sd in cfg.seeds:
            tr, te = split_pairs(S, P, sd, cfg.train_frac)
            W = fit_map(*anchors(S, P, tr), method, cfg)
            above, _ = _ranks(S, P, te, W)
            for p, h in zip(te, above == 0):
                t = P["cat"][P["idx"][p]]
                a = hits.setdefault(t, [0, 0]); a[0] += int(h); a[1] += 1
        out[lang] = {t: {"p1": h / n, "n": n // len(cfg.seeds)} for t, (h, n) in hits.items()}
    return out


def corruption_curve(spaces, cfg, rates=(0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9), mode="shift", max_shift=32):
    """Train on partly mispaired anchors, evaluate on CLEAN held-out pairs.

    mode="shift": a corrupted anchor is paired with the pivot item 1..max_shift rows away, which is what
                  dropping blank cells and pairing by position does (cf. the Runyankore export).
    mode="random": a corrupted anchor is paired with a random pivot item.
    Returns {language: {rate: mean P@1 over seeds}}.
    """
    P = spaces[cfg.pivot]
    out = {}
    for lang in cfg.languages:
        if lang == cfg.pivot:
            continue
        S, out[lang] = spaces[lang], {}
        for r in rates:
            vals = []
            for sd in cfg.seeds:
                rng = np.random.default_rng(1000 + sd)
                tr, te = split_pairs(S, P, sd, cfg.train_frac)
                X, Y = anchors(S, P, tr)
                Y = Y.copy()
                bad = rng.random(len(tr)) < r
                for i in np.where(bad)[0]:
                    if mode == "shift":
                        k = int(rng.integers(1, max_shift + 1)) * (1 if rng.random() < 0.5 else -1)
                        j = P["idx"].get(tr[i] + k, P["idx"].get(tr[i] - k))
                        if j is None:
                            j = int(rng.integers(len(P["ids"])))
                    else:
                        j = int(rng.integers(len(P["ids"])))
                    Y[i] = P["Z"][j]
                vals.append(retrieval(S, P, te, fit_map(X, Y, "procrustes", cfg))[0])
            out[lang][r] = float(np.mean(vals))
    return out
