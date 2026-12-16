"""Read the Dzen snapshot and split each user's train dictionary once."""

import csv
import gzip
import hashlib
import json
import shutil
import tarfile
from array import array
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy import sparse

URL = "https://dl.dropboxusercontent.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz"
SHA256 = "fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3"
CACHE = Path(".cache")


def prepare_files():
    CACHE.mkdir(exist_ok=True)
    archive = CACHE / "zen_dataset.tar.gz"
    downloaded = not archive.exists()
    if downloaded:
        part = archive.with_suffix(".part")
        with urlopen(URL, timeout=120) as response, part.open("wb") as target:
            shutil.copyfileobj(response, target, 2**20)
    source_path = part if downloaded else archive
    with source_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Check the archive checksum and download again: {archive}")
    if downloaded:
        part.replace(archive)
    with tarfile.open(archive, "r:gz") as source:
        for name in ("user_ratings.gz", "item_meta.gz"):
            path = CACHE / name
            info = source.getmember("zen_dataset/" + name)
            if path.exists() and path.stat().st_size == info.size:
                continue
            with source.extractfile(info) as inp, path.open("wb") as out:
                shutil.copyfileobj(inp, out, 2**20)


def ratings(field):
    # The file stores Python dictionaries with quoted integer keys.
    result = json.loads(field.replace("'", '"'))
    if not all(v in (0, 1) for v in result.values()):
        raise ValueError("Unexpected rating")
    return result


def events(seed=42, modulus=5):
    csv.field_size_limit(2**30)
    rng = np.random.default_rng(seed)
    users, items, labels, splits = array("i"), array("q"), array("b"), array("b")
    selected, all_train, all_items = [], set(), set()
    raw_users = raw_train = raw_test = raw_targets = 0
    with gzip.open(CACHE / "user_ratings.gz", "rt", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            uid = int(row["userId"])
            train = ratings(row["trainRatings"])
            test = ratings(row["testRatings"])
            raw_users += 1
            raw_train += len(train)
            raw_test += len(test)
            raw_targets += sum(test.values())
            all_train.update(train)
            all_items.update(test)
            if uid % modulus or len(train) < 50 or sum(train.values()) < 5:
                continue
            user = len(selected)
            selected.append(uid)
            n = len(train)
            order = rng.permutation(n)
            partition = (order >= 3*n//5).astype("int8") + (order >= 4*n//5)
            users.extend([user] * (n + len(test)))
            for group in (train, test):
                items.extend(map(int, group))
                labels.extend(group.values())
            splits.frombytes(partition.tobytes())
            splits.extend([3] * len(test))
    assert len(set(selected)) == len(selected)
    frame = pd.DataFrame({
        "user": np.frombuffer(users, np.int32),
        "item": np.frombuffer(items, np.int64),
        "label": np.frombuffer(labels, np.int8),
        "split": np.frombuffer(splits, np.int8),
    })
    summary = [raw_users, len(all_train | all_items), raw_train, raw_test]
    return frame, summary, raw_targets


def read_catalog(history, limit):
    counts = history.groupby("item").size().sort_values(ascending=False, kind="stable")
    wanted = counts.index[:limit]
    chunks = pd.read_csv(CACHE / "item_meta.gz", usecols=["itemId", "title", "content"],
                         dtype={"itemId": "int64"}, chunksize=5000)
    subset = pd.concat([chunk[chunk.itemId.isin(wanted)] for chunk in chunks])
    meta = subset.drop_duplicates("itemId").set_index("itemId").fillna("")
    return meta.loc[meta.index.intersection(wanted)].sort_index()


def matrices(frame, catalog, n_users):
    """Separate exposure and positive masks, including explicit zeros as seen."""
    col = catalog.index.get_indexer(frame.item)
    keep = col >= 0
    rows = frame.user.to_numpy()[keep]
    cols = col[keep]
    values = frame.label.to_numpy()[keep].astype(np.float32)
    shape = n_users, len(catalog)
    seen = sparse.csr_matrix((np.ones_like(values), (rows, cols)), shape=shape)
    liked = sparse.csr_matrix((values, (rows, cols)), shape=shape)
    liked.eliminate_zeros()
    return seen, liked
