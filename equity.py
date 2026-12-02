"""Linguistic Equity Score.

LES(l) = (C_l + R~_l + A_l) / 3
  C_l   completeness: share of answerable sheet rows with a non-blank answer in l
  R~_l  min(rho_l, cap) / cap, rho_l = mean(tokens x TTR) in l relative to the pivot
  A_l   retrieval P@1 into the pivot with the recommended aligner (1 for the pivot)
Note: with cap=1.5 the pivot has R~ = 1/1.5, so its LES ceiling is (2 + 1/1.5)/3 = 0.889.
"""
import numpy as np


def completeness(wide, languages):
    ok = wide[~wide.non_answer]
    return {l: float(ok[l].notna().mean()) for l in languages}


def les(spaces, align, comp, cfg, method="procrustes"):
    rng = np.random.default_rng(0)
    rich = {l: spaces[l]["tokens"] * spaces[l]["ttr"] for l in cfg.languages}
    base = rich[cfg.pivot]
    out = {}
    for l in cfg.languages:
        A = 1.0 if l == cfg.pivot else align[l][method]["p1"]
        rho = rich[l].mean() / base.mean()
        R = min(rho, cfg.richness_cap) / cfg.richness_cap
        boots = []
        for _ in range(cfg.bootstrap):
            r = rng.choice(rich[l], len(rich[l])).mean() / rng.choice(base, len(base)).mean()
            boots.append((comp[l] + min(r, cfg.richness_cap) / cfg.richness_cap + A) / 3)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[l] = dict(C=comp[l], rho=rho, R=R, A=A, LES=(comp[l] + R + A) / 3, lo=lo, hi=hi,
                      LES_no_richness=(comp[l] + A) / 2)
    return out
