#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Embed the UMLS term metadata with SapBERT.

Reads umls_terms.jsonl (from src/umls_preprocess/build_umls_metadata.py) and writes:

  <out-dir>/SapBERT.npy       float32 matrix, one L2-normalised row per term
  <out-dir>/SapBERT.parquet   metadata, row-aligned with the matrix

Each term is tokenized (maximum length 128), mean-pooled over the last hidden
state and L2-normalised. On a GPU the model runs in FP16.

Usage:
    python src/embedding_index/embedder.py
    python src/embedding_index/embedder.py --jsonl /path/to/umls_terms.jsonl --out-dir /path/to/SapBERT
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

REPO_DIR = Path(__file__).resolve().parents[2]

MODEL_KEY      = "SapBERT"
MODEL_NAME     = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
MODEL_REVISION = "090663c3ae57bf35ffe4d0d468a2a88d03051a4d"

DEFAULT_JSONL   = REPO_DIR / "data" / "metadata" / "umls_terms.jsonl"
DEFAULT_OUT_DIR = REPO_DIR / "data" / "indexes" / MODEL_KEY


# ─────────────────────────────────────────────────────────
#  Embedding
# ─────────────────────────────────────────────────────────
def mean_pool(last_hidden, mask):
    mask = mask.unsqueeze(-1).expand(last_hidden.size()).float()
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


def embed_texts(texts, tok, model, device, *, batch_size, max_length, use_fp16) -> np.ndarray:
    vecs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding batches"):
        enc = tok(texts[i : i + batch_size], padding=True, truncation=True,
                  max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_fp16):
                out = model(**enc)

        pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
        vecs.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu())

    return torch.cat(vecs, dim=0).numpy()


# ─────────────────────────────────────────────────────────
#  Metadata
# ─────────────────────────────────────────────────────────
def sanitize_recursive(obj):
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (np.ndarray, torch.Tensor)):
        return json.dumps(obj.tolist(), ensure_ascii=False)
    if isinstance(obj, list):
        return [sanitize_recursive(x) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_recursive(v) for k, v in obj.items()}
    return str(obj)


def load_terms(jsonl_path: Path):
    texts, meta = [], []
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for ln in tqdm(fh, desc="Loading JSONL"):
            rec  = json.loads(ln)
            term = str(rec.get("term", "")).strip()
            if term:
                texts.append(term)
                meta.append(rec)
    return texts, meta


def save_metadata(meta, n_vectors: int, out_dir: Path) -> None:
    clean_meta = [sanitize_recursive(r) for r in meta]
    parquet_path = out_dir / f"{MODEL_KEY}.parquet"
    try:
        df = pd.DataFrame(clean_meta)
        if n_vectors != len(df):
            raise ValueError(f"Mismatch: embeddings {n_vectors} vs metadata {len(df)}")
        df.to_parquet(parquet_path, index=False, engine="pyarrow")
        print(f">>> Saved metadata -> {parquet_path} | rows: {len(df):,d}")
    except Exception as exc:
        fallback = out_dir / f"{MODEL_KEY}.jsonl"
        with open(fallback, "w", encoding="utf-8") as fh:
            for r in clean_meta:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"!!! Parquet creation failed: {exc}")
        print(f">>> Saved metadata as JSONL -> {fallback}")
        print(">>> Convert it with jsonl_to_parquet.py.")


# ─────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Embed UMLS terms with SapBERT.")
    parser.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL,
                        help="Term metadata from build_umls_metadata.py "
                             "(default: data/metadata/umls_terms.jsonl).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Output folder (default: data/indexes/SapBERT).")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Device: {device}")

    print(f">>> Loading {MODEL_NAME} (revision {MODEL_REVISION})")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model = AutoModel.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, use_safetensors=True)
    model = model.to(device).eval()

    use_fp16 = device.type == "cuda"
    if use_fp16:
        model.half()

    texts, meta = load_terms(args.jsonl)
    print(f">>> Embedding {len(texts):,} terms (batch size {args.batch_size})")

    emb = embed_texts(texts, tok, model, device, batch_size=args.batch_size,
                      max_length=args.max_length, use_fp16=use_fp16)

    vec_path = args.out_dir / f"{MODEL_KEY}.npy"
    np.save(vec_path, emb)
    print(f">>> Saved embeddings -> {vec_path} | shape: {emb.shape}")

    save_metadata(meta, emb.shape[0], args.out_dir)


if __name__ == "__main__":
    main()
