"""OpenAI embeddings with on-disk caching.

Embeds query strings via text-embedding-3-small and caches the resulting
matrix to data/embeddings.npz keyed by a hash of the input list.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from openai import OpenAI
from tqdm import tqdm

from .utils import DATA_DIR, load_config, load_env, setup_logging

log = setup_logging()

CACHE_PATH = DATA_DIR / "embeddings.npz"


def _hash_texts(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def _load_cache() -> dict[str, np.ndarray]:
    if not CACHE_PATH.exists():
        return {}
    with np.load(CACHE_PATH, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def _save_cache(cache: dict[str, np.ndarray]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE_PATH, **cache)


def embed_texts(texts: list[str], use_cache: bool = True) -> np.ndarray:
    """Embed a list of texts, returning an (n, d) float32 array."""
    config = load_config()
    emb_cfg = config["embeddings"]
    model = emb_cfg["model"]
    batch_size = emb_cfg["batch_size"]

    cache_key = f"{model}__{_hash_texts(texts)}"
    if use_cache:
        cache = _load_cache()
        if cache_key in cache:
            log.info("Loaded %d embeddings from cache", len(texts))
            return cache[cache_key]

    client = OpenAI(api_key=load_env())
    vectors: list[list[float]] = []

    for start in tqdm(range(0, len(texts), batch_size), desc=f"Embedding ({model})"):
        batch = texts[start : start + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        vectors.extend(item.embedding for item in resp.data)

    arr = np.asarray(vectors, dtype=np.float32)

    if use_cache:
        cache = _load_cache()
        cache[cache_key] = arr
        _save_cache(cache)

    return arr
