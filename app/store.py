"""Per-topic persistence: data/<topicId>/{chunks.json, vectors.npy}"""

import json
import os
import re
import numpy as np

from . import config as C


def tdir(topic_id: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{12}", topic_id):
        raise ValueError("bad topicId")

    return os.path.join(C.DATA_DIR, topic_id)


def save(topic_id, chunks, vectors):
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)

    with open(os.path.join(d, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    np.save(os.path.join(d, "vectors.npy"), vectors)


_cache = {}


def load(topic_id):
    if topic_id in _cache:
        return _cache[topic_id]

    d = tdir(topic_id)

    chunks_path = os.path.join(d, "chunks.json")
    vectors_path = os.path.join(d, "vectors.npy")

    if not os.path.exists(chunks_path):
        return None

    if not os.path.exists(vectors_path):
        raise ValueError("Topic storage is incomplete")

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    vectors = np.load(vectors_path)

    if len(chunks) != len(vectors):
        raise ValueError("Chunks and vectors do not match")

    obj = (chunks, vectors)
    _cache[topic_id] = obj

    return obj
