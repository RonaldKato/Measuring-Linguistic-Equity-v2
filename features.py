"""Per-language representations learned only from the audited corpus."""
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

_PUNCT = re.compile(r"[^\w\s']", re.UNICODE)


def clean_text(t):
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", t.lower())).strip()


def language_spaces(long, cfg):
    """{language: dict(Z, ids, idx, cat, tokens, ttr)} with L2-normalised SVD embeddings."""
    long = long.assign(clean=long.answer.map(clean_text))
    spaces = {}
    for lang in cfg.languages:
        s = long[long.language == lang].reset_index(drop=True)
        X = TfidfVectorizer(analyzer="char_wb", ngram_range=cfg.char_ngram, max_features=cfg.max_features,
                            min_df=cfg.min_df, sublinear_tf=True).fit_transform(s.clean)
        Z = TruncatedSVD(cfg.svd_dim, random_state=42).fit_transform(X)
        Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        toks = s.clean.str.split()
        spaces[lang] = dict(Z=Z, ids=list(s.pair_id), idx={p: i for i, p in enumerate(s.pair_id)},
                            cat=list(s.category), tokens=toks.map(len).values,
                            ttr=toks.map(lambda w: len(set(w)) / max(len(w), 1)).values)
    return spaces
