#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build an exact FAISS inner-product index from the SapBERT embeddings.

Reads <out-dir>/SapBERT.npy and writes <out-dir>/SapBERT.faiss.
Because the vectors are L2-normalised, inner product equals cosine similarity.
The script then checks that the index and the metadata have the same length.

Usage:
    python src/embedding_index/faiss_indexer.py
    python src/embedding_index/faiss_indexer.py --out-dir /data/indexes/SapBERT
"""

import argparse
import os
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[2]
MODEL_KEY = "SapBERT"
DEFAULT_OUT_DIR = REPO_DIR / "data" / "indexes" / MODEL_KEY


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a FAISS IndexFlatIP from the SapBERT embeddings."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Folder with SapBERT.npy and SapBERT.parquet "
                             "(default: data/indexes/SapBERT).")
    args = parser.parse_args()

    out_dir = args.out_dir
    vec_path   = out_dir / f"{MODEL_KEY}.npy"
    idx_path   = out_dir / f"{MODEL_KEY}.faiss"
    par_path   = out_dir / f"{MODEL_KEY}.parquet"
    jsonl_path = out_dir / f"{MODEL_KEY}.jsonl"

    print(f">>> Loading vectors: {vec_path}")
    vecs = np.load(vec_path)
    if vecs.dtype != np.float32:
        vecs = vecs.astype(np.float32)
    print(f">>> Embeddings shape: {vecs.shape}")

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(idx_path))
    print(f">>> Saved FAISS index -> {idx_path} | entries: {index.ntotal:,d}")

    if os.path.exists(par_path):
        n_meta = len(pd.read_parquet(par_path, engine="pyarrow"))
    elif os.path.exists(jsonl_path):
        n_meta = len(pd.read_json(jsonl_path, lines=True))
    else:
        raise FileNotFoundError(f"No metadata found: expected {par_path} or {jsonl_path}")

    print(f">>> Vectors: {index.ntotal:,d} | metadata rows: {n_meta:,d}")
    if index.ntotal == n_meta:
        print(">>> Index and metadata are aligned")
    else:
        raise SystemExit("!!! Index and metadata have different lengths")


if __name__ == "__main__":
    main()
