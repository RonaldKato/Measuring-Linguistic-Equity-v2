"""Topic diagnostics: NMF topics on pivot answers and the category similarity network (TPCEN)."""
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from .features import clean_text


def topic_network(long, cfg, edge_threshold=0.5):
    en = long[long.language == cfg.pivot].reset_index(drop=True)
    vec = TfidfVectorizer(max_features=4000, min_df=2, sublinear_tf=True, stop_words="english")
    X = vec.fit_transform(en.answer.map(clean_text))
    nmf = NMF(cfg.n_topics, random_state=42, init="nndsvda", max_iter=400)
    W = nmf.fit_transform(X)
    W = W / np.maximum(W.sum(1, keepdims=True), 1e-12)
    prof = pd.DataFrame(W).groupby(en.category).mean()
    prof = prof.div(np.linalg.norm(prof.values, axis=1), axis=0)
    sim = prof.values @ prof.values.T
    cats = list(prof.index)
    G = nx.Graph()
    G.add_nodes_from(cats)
    for i in range(len(cats)):
        for j in range(i + 1, len(cats)):
            if sim[i, j] >= edge_threshold:
                G.add_edge(cats[i], cats[j], w=float(sim[i, j]))
    vocab = np.array(vec.get_feature_names_out())
    terms = [list(vocab[c.argsort()[::-1][:6]]) for c in nmf.components_]
    off = sim[np.triu_indices(len(cats), 1)]
    return dict(categories=cats, similarity=sim.tolist(), terms=terms,
                centrality=nx.eigenvector_centrality_numpy(G, weight="w"),
                sim_min=float(off.min()), sim_max=float(off.max()), sim_mean=float(off.mean()))
