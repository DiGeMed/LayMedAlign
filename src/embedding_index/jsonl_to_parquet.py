#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert the fallback metadata JSONL to Parquet.

embedder.py writes SapBERT.jsonl instead of SapBERT.parquet only if
writing the Parquet file fails. This script converts that file; if there is
no JSONL file, there is nothing to do.

Usage:
    python src/embedding_index/jsonl_to_parquet.py
"""

import argparse
from pathlib import Path

import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[2]
MODEL_KEY = "SapBERT"
DEFAULT_OUT_DIR = REPO_DIR / "data" / "indexes" / MODEL_KEY


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert fallback metadata JSONL to Parquet.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Folder with SapBERT.jsonl (default: data/indexes/SapBERT).")
    args = parser.parse_args()

    out_dir = args.out_dir
    jsonl_path   = out_dir / f"{MODEL_KEY}.jsonl"
    parquet_path = out_dir / f"{MODEL_KEY}.parquet"

    if not jsonl_path.exists():
        print(f">>> No fallback JSONL at {jsonl_path}; nothing to convert.")
        return

    df = pd.read_json(jsonl_path, lines=True)
    df.to_parquet(parquet_path, engine="pyarrow", compression="snappy", index=False)
    print(f">>> Saved metadata -> {parquet_path} | rows: {len(df):,d}")


if __name__ == "__main__":
    main()
