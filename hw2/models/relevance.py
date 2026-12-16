"""Weak supervision from article bodies, separate from the title/lead features."""

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import normalize

from .candidates import text_matrix, pair_cosine

FEATURES = ["graph_rr", "text_rr", "lead", "title", "cosine",
            "joint_likes", "joint_seen", "src_likes", "dst_likes"]


def weak_labels(meta, pairs, seed, dimensions=64):
    body = meta.content.str[350:3350]
    words = text_matrix(body, token_pattern=r"(?u)\b\w{4,}\b", max_features=50000)
    latent = normalize(TruncatedSVD(n_components=dimensions, n_iter=5,
                                    random_state=seed).fit_transform(words))
    src, dst = pairs.src.to_numpy(), pairs.dst.to_numpy()
    lexical = pair_cosine(words, src, dst)
    semantic = np.empty(len(src), dtype="float32")
    for start in range(0, len(src), 16384):
        sl = slice(start, start + 16384)
        semantic[sl] = np.einsum("ij,ij->i", latent[src[sl]], latent[dst[sl]])
    available = (words.getnnz(axis=1) > 0)
    related = (lexical >= 0.08) | ((lexical >= 0.03) & (semantic >= 0.60))
    return np.where(available[src] & available[dst], related.astype(float), np.nan)


def relevance_scores(pairs, labels, seed, folds=4):
    # Exclude both directions of every evaluation pair from its training set.
    n_items = int(pairs[["src", "dst"]].max().max()) + 1
    group = np.random.default_rng(seed).permutation(n_items) % folds
    src_fold, dst_fold = group[pairs.src], group[pairs.dst]
    result = np.empty(len(pairs), dtype="float32")
    x = pairs[FEATURES].to_numpy(dtype="float32")
    for fold in range(folds):
        heldout = src_fold == fold
        train = ~heldout & (dst_fold != fold) & np.isfinite(labels)
        model = HistGradientBoostingClassifier(max_iter=70, learning_rate=0.1,
                    max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1,
                    early_stopping=False, random_state=seed)
        model.fit(x[train], labels[train])
        result[heldout] = model.predict_proba(x[heldout])[:, 1]
    return result


def filter_summary(pairs, threshold, n_items):
    rows = []
    for name, sample in [("До фильтра", pairs), ("После фильтра", pairs[pairs.rel >= threshold])]:
        lengths = np.bincount(sample.src, minlength=n_items)
        rows.append({"Этап": name, "Пар": len(sample), "Размечено": sample.related.count(),
                     "Доля связанных": sample.related.mean(), "Средняя длина": lengths.mean(),
                     "Пустых списков": int((lengths == 0).sum())})
    return pd.DataFrame(rows).set_index("Этап")
