"""Metrics on rated groups and on the whole eligible user target set."""

import numpy as np
import pandas as pd
from scipy import sparse
from .ranking import row


def discounts(k):
    return 1 / np.log2(np.arange(2, k + 2))


def group_ndcg(table, anchors, observed, liked, k=10):
    # An unrated item has no relevance judgement for this diagnostic.
    judgments = np.full(anchors.shape[1], -1, dtype="int8")
    totals = np.zeros(2)
    group_count = user_count = 0
    d = discounts(k)
    for u in range(anchors.shape[0]):
        source = row(anchors, u)
        rated = row(observed, u)
        judgments[rated] = 0
        judgments[row(liked, u)] = 1
        dst = table["dst"][source]
        values = np.where(dst >= 0, judgments[dst], -1)
        keep = (values == 1).any(axis=1) & (values == 0).any(axis=1)
        judgments[rated] = -1
        if not keep.any():
            continue
        group_count += keep.sum()
        user_count += 1
        labels = values[keep]
        ideal = d.cumsum()[np.minimum((labels == 1).sum(axis=1), k) - 1]
        for j, method in enumerate(["rel", "attr"]):
            scores = np.where(labels >= 0, table[method][source[keep]], -np.inf)
            ranking = np.argsort(-scores, axis=1, kind="stable")[:, :k]
            hits = np.take_along_axis(labels, ranking, axis=1) == 1
            totals[j] += np.sum((hits @ d[:hits.shape[1]]) / ideal)
    return pd.DataFrame({"Групп": group_count, "Пользователей": user_count,
                         "NDCG@10": totals / group_count},
                        index=["Релевантность", "Аттрактивность"])


def targets(frame, catalog, known):
    positives = frame.loc[frame.label == 1]
    items = catalog.index.get_indexer(positives.item)
    inside = items >= 0
    users = positives.user.to_numpy()[inside]
    items = items[inside]
    new = np.asarray(known[users, items]).ravel() == 0
    truth = sparse.csr_matrix((np.ones(new.sum(), dtype="int8"),
                               (users[new], items[new])), shape=known.shape)
    audit = {"Пользователей до": known.shape[0],
             "Без единиц": known.shape[0] - positives.user.nunique(),
             "Исключено всего пользователей": int((np.diff(truth.indptr) == 0).sum()),
             "Пользователей в оценке": int((np.diff(truth.indptr) > 0).sum()),
             "Единиц до": len(positives), "Вне каталога": int((~inside).sum()),
             "Уже видели": int((~new).sum()), "Единиц в оценке": truth.nnz}
    return truth, audit


def measure(top, pools, truth):
    counts = np.diff(truth.indptr)
    users = np.flatnonzero(counts)
    k = top["popular"].shape[1]
    d = discounts(k)
    ideal = d.cumsum()[np.minimum(counts[users], k) - 1]
    results = {}
    for key, ranking in top.items():
        hits = truth[users[:, None], ranking[users]].toarray()
        results[key] = {"NDCG@10": np.mean((hits @ d) / ideal),
                        "Recall@10": np.mean(hits.sum(axis=1) / counts[users])}
    return pd.DataFrame(results).T, pool_metrics(pools, truth, k)


def pool_metrics(pools, truth, k=10):
    counts = np.diff(truth.indptr)
    users = np.flatnonzero(counts)
    retrieval = {}
    for key, matrix in pools.items():
        items = matrix[users]
        hits = truth[users[:, None], items].toarray() * (items >= 0)
        retrieval[key] = {"Recall@M": np.mean(hits.sum(axis=1) / counts[users]),
                          "Средний размер пула": np.mean((items >= 0).sum(axis=1)),
                          f"Пул короче {k}": int(((items >= 0).sum(axis=1) < k).sum())}
    return pd.DataFrame(retrieval).T
