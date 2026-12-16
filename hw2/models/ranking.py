"""Estimate P(like destination | liked source, rated destination) with boosting."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .candidates import edge_counts


RANK_FEATURES = [
    "rel", "graph_rr", "text_rr", "lead", "title", "cosine",
    "joint_likes", "joint_seen", "conditional_rate",
    "src_likes", "src_seen", "src_rate", "dst_likes", "dst_seen", "dst_rate",
]


def fit_attractiveness(edges, anchors, observed, positives, seed):
    rated, liked = edge_counts(edges, anchors, observed, positives)
    counts = np.column_stack((rated - liked, liked)).astype("int32")
    # Identical feature vectors are stored once per observed class, weighted by count.
    idx, y = np.nonzero(counts)
    weights = counts[idx, y]
    x = edges[RANK_FEATURES].to_numpy(dtype=np.float32)
    model = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=50,
        l2_regularization=5, early_stopping=False, random_state=seed,
    )
    model.fit(x[idx], y, sample_weight=weights)
    scores = model.predict_proba(x)[:, 1]
    return scores, counts.sum(axis=0)


def pack_lists(edges, n_items):
    """Store each source row in a fixed-width table. -1 denotes padding."""
    a = edges.src.to_numpy()
    sizes = np.bincount(a, minlength=n_items)
    assert np.all(a[1:] >= a[:-1])
    position = np.arange(len(a)) - (sizes.cumsum() - sizes)[a]
    shape = n_items, sizes.max()
    table = {}
    for key in ["dst", "retrieval", "rel", "attr"]:
        if key not in edges:
            continue
        dtype = "int32" if key == "dst" else "float32"
        table[key] = np.full(shape, -1, dtype=dtype)
        table[key][a, position] = edges[key].to_numpy()
    return table


def row(matrix, user):
    return matrix.indices[matrix.indptr[user]:matrix.indptr[user + 1]]


def reduce_pairs(items, scores):
    """Merge occurrences of a candidate and reward support from several anchors."""
    unique, inverse, counts = np.unique(items, return_inverse=True, return_counts=True)
    support = 1 + 0.15 * np.log(counts)
    result = {}
    for key, values in scores.items():
        best = np.zeros(len(unique), dtype=np.float32)
        np.maximum.at(best, inverse, values)
        result[key] = best * support
    return unique, result


def user_candidates(tables, anchors, known, limit, score_keys):
    seen = np.zeros(anchors.shape[1], dtype=bool)
    for u in range(anchors.shape[0]):
        history = row(known, u)
        seen[history] = True
        source = row(anchors, u)
        for stage, table in tables.items():
            dst = table["dst"][source]
            valid = (dst >= 0) & ~seen[dst]
            scores = {key: table[key][source][valid] for key in score_keys if key in table}
            items, merged = reduce_pairs(dst[valid], scores)
            pool = np.argsort(-merged["retrieval"], kind="stable")[:limit]
            pool.sort()  # Restore item ID order for deterministic tie-breaking.
            yield u, stage, items[pool], {key: arr[pool] for key, arr in merged.items()}
        seen[history] = False


def candidate_pools(tables, anchors, known, limit):
    pools = {key: np.full((anchors.shape[0], limit), -1, dtype=np.int32) for key in tables}
    for u, stage, items, _ in user_candidates(tables, anchors, known, limit, ["retrieval"]):
        pools[stage][u, :len(items)] = items
    return pools


def recommend(tables, anchors, known, popularity, limit=100, k=10):
    """Generate all slates without access to any evaluation target."""
    n_users, n_items = anchors.shape
    assert limit >= k
    pop = np.argsort(-popularity, kind="stable")
    methods = ["popular", "raw_rel", "rel", "attr"]
    top = {key: np.empty((n_users, k), dtype=np.int32) for key in methods}
    pools = {key: np.full((n_users, limit), -1, dtype=np.int32) for key in tables}
    for u in range(n_users):
        history = row(known, u)
        popular = pop[:len(history) + k]
        top["popular"][u] = popular[~np.isin(popular, history)][:k]

    keys = ["retrieval", "rel", "attr"]
    for u, stage, items, scores in user_candidates(tables, anchors, known, limit, keys):
        pools[stage][u, :len(items)] = items
        orders = {"raw_rel": "rel"} if stage == "raw" else {"rel": "rel", "attr": "attr"}
        for method, key in orders.items():
            ranked = items[np.argsort(-scores[key], kind="stable")[:k]]
            if len(ranked) < k:
                popular = top["popular"][u]
                reserve = popular[~np.isin(popular, ranked)]
                ranked = np.concatenate((ranked, reserve[:k - len(ranked)]))
            top[method][u] = ranked
    for result in top.values():
        assert (np.diff(np.sort(result, axis=1), axis=1) > 0).all()
        assert known[np.arange(n_users)[:, None], result].nnz == 0
    return top, pools
