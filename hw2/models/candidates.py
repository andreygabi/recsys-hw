"""Item graph, content retrieval and features available before ranking."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def item_graph(liked, beta):
    # Two hops starting at an item, followed by a destination popularity penalty.
    item_user = normalize(liked.T.tocsr(), norm="l1")
    user_item = normalize(liked, norm="l1")
    degree = np.maximum(1, liked.sum(axis=0).A1)
    return item_user, (user_item @ sparse.diags(degree ** -beta)).tocsr()


def top_neighbors(left, right, count, block=256):
    pairs = []
    for start in range(0, left.shape[0], block):
        scores = (left[start:start + block] @ right).toarray()
        rows = np.arange(len(scores))
        scores[rows, rows + start] = 0
        # Columns follow the sorted numeric item IDs, including for tied scores.
        indices = np.argsort(-scores, axis=1, kind="stable")[:, :count]
        values = np.take_along_axis(scores, indices, axis=1)
        source, position = np.nonzero(values > 0)
        pairs.append(pd.DataFrame({
            "src": (start + source).astype("int32"),
            "dst": indices[source, position].astype("int32"),
            "rank": (position + 1).astype("int16"),
        }))
    return pd.concat(pairs, ignore_index=True)


def pair_cosine(matrix, src, dst, batch=8192):
    values = np.empty(len(src), dtype="float32")
    for start in range(0, len(src), batch):
        sl = slice(start, start + batch)
        values[sl] = matrix[src[sl]].multiply(matrix[dst[sl]]).sum(axis=1).A1
    return values


def text_matrix(texts, **options):
    return TfidfVectorizer(min_df=2, max_df=0.25, sublinear_tf=True,
                           dtype=np.float32, **options).fit_transform(texts)


def edge_counts(edges, anchors, observed, positives):
    """Count rated and liked triples for each (source, destination) edge."""
    src, dst = edges.src.to_numpy(), edges.dst.to_numpy()
    assert np.all(src[1:] >= src[:-1])
    counts = np.zeros((2, len(src)), dtype="float32")
    for start in range(0, anchors.shape[1], 256):
        sl = slice(*np.searchsorted(src, [start, start + 256]))
        if sl.start == sl.stop:
            continue
        left = anchors[:, start:start + 256].T.tocsr()
        for out, right in zip(counts, [observed, positives]):
            product = left @ right
            out[sl] = product[src[sl] - start, dst[sl]].A1
    return counts


def build_pairs(meta, liked, seen, n_graph=60, n_content=30, beta=0.5):
    graph = top_neighbors(*item_graph(liked, beta), n_graph)
    lead = meta.title + " " + meta.title + " " + meta.content.str[:350]
    words = text_matrix(lead, token_pattern=r"(?u)\b\w{3,}\b", max_features=60000)
    content = top_neighbors(words, words.T.tocsr(), n_content)
    pairs = graph.merge(content, on=["src", "dst"], how="outer", suffixes=("_g", "_t"))
    src, dst = pairs.src.to_numpy(), pairs.dst.to_numpy()
    pairs["graph_rr"] = (1 / (15 + pairs.pop("rank_g"))).fillna(0)
    pairs["text_rr"] = (1 / (15 + pairs.pop("rank_t"))).fillna(0)
    pairs["retrieval"] = pairs.graph_rr + pairs.text_rr
    pairs["lead"] = pair_cosine(words, src, dst)
    title_chars = text_matrix(meta.title, analyzer="char_wb", ngram_range=(3, 4), max_features=60000)
    pairs["title"] = pair_cosine(title_chars, src, dst)
    positives = liked.sum(axis=0).A1
    exposures = seen.sum(axis=0).A1
    prior = positives.sum() / exposures.sum()
    rates = (positives + 30 * prior) / (exposures + 30)
    for name, idx in [("src", src), ("dst", dst)]:
        pairs[name + "_likes"] = positives[idx]
        pairs[name + "_seen"] = exposures[idx]
        pairs[name + "_rate"] = rates[idx]

    co_seen, co_like = edge_counts(pairs, liked, seen, liked)
    pairs["joint_likes"] = co_like
    pairs["joint_seen"] = co_seen
    pairs["conditional_rate"] = (co_like + 10 * rates[dst]) / (co_seen + 10)
    pairs["cosine"] = co_like / np.sqrt(np.maximum(1, positives[src] * positives[dst]))
    assert (src != dst).all() and not pairs.duplicated(["src", "dst"]).any()
    return pairs
