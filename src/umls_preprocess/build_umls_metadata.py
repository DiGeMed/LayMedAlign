#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build the UMLS concept table and the term-level metadata.

Reads MRCONSO.RRF, MRDEF.RRF and MRSTY.RRF from a UMLS Metathesaurus release
and writes two files:

  umls_concepts.parquet   one row per CUI with
                            CUI, preferred_name, synonyms, sab_code_pairs,
                            synonym_sources, definitions, semantic_types
                          (nested columns are stored as JSON strings)

  umls_terms.jsonl        one line per synonym and per definition with
                            term, cui, preferred_name, sab_codes, text_type,
                            semantic_types, definition_text

umls_terms.jsonl is the input to src/embedding_index/embedder.py.

Usage:
    python src/umls_preprocess/build_umls_metadata.py
    python src/umls_preprocess/build_umls_metadata.py --meta-dir /data/umls/2025AA/META --out-dir /data/umls_build
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_DIR = Path(__file__).resolve().parents[2]

DEFAULT_META_DIR = REPO_DIR / "data" / "umls" / "2025AA" / "META"
DEFAULT_OUT_DIR  = REPO_DIR / "data" / "metadata"

CONCEPTS_FILE = "umls_concepts.parquet"
TERMS_FILE    = "umls_terms.jsonl"

BATCH_ROWS = 20_000


# ─────────────────────────────────────────────────────────
#  Readers
# ─────────────────────────────────────────────────────────
def read_mrconso(path: str) -> pd.DataFrame:
    """Parse MRCONSO, keep English rows and the columns used downstream."""
    cols = [
        "CUI", "LAT", "TS", "LUI", "STT", "SUI", "ISPREF", "AUI", "SAUI",
        "SCUI", "SDUI", "SAB", "TTY", "CODE", "STR", "SRL", "SUPPRESS", "CVF",
    ]
    df = pd.read_csv(path, sep="|", names=cols, dtype=str, index_col=False)
    df = df[df["LAT"] == "ENG"]
    return df[["CUI", "STR", "ISPREF", "SAB", "CODE"]]


def read_mrdef(path: str) -> pd.DataFrame:
    """Parse MRDEF and collect the distinct definitions of each CUI."""
    cols = ["CUI", "AUI", "ATUI", "SATUI", "SAB", "DEF", "SUPPRESS", "CVF"]
    df = pd.read_csv(path, sep="|", names=cols, dtype=str, index_col=False)
    return (
        df[["CUI", "DEF"]]
        .drop_duplicates()
        .groupby("CUI")["DEF"]
        .apply(list)
        .reset_index()
        .rename(columns={"DEF": "definitions"})
    )


def read_mrsty(path: str) -> pd.DataFrame:
    """Parse MRSTY and collect the semantic types (TUI, STY) of each CUI."""
    cols = ["CUI", "TUI", "STN", "STY", "ATUI", "CVF"]
    df = pd.read_csv(path, sep="|", names=cols, dtype=str, index_col=False)
    return (
        df[["CUI", "TUI", "STY"]]
        .drop_duplicates()
        .groupby("CUI")
        .apply(lambda x: [{"TUI": row["TUI"], "STY": row["STY"]} for _, row in x.iterrows()])
        .reset_index()
        .rename(columns={0: "semantic_types"})
    )


# ─────────────────────────────────────────────────────────
#  Concept table
# ─────────────────────────────────────────────────────────
def build_canonical_concepts(df_conso: pd.DataFrame) -> pd.DataFrame:
    """Group atoms by CUI into preferred name, synonyms and source codes."""
    records = []

    for cui, grp in tqdm(df_conso.groupby("CUI", sort=False), desc="Concepts"):
        synonyms = grp["STR"].drop_duplicates().tolist()

        # Preferred term: first string flagged ISPREF = Y, else the first synonym
        preferred = grp.loc[grp["ISPREF"] == "Y", "STR"].drop_duplicates()
        preferred_term = preferred.iloc[0] if not preferred.empty else synonyms[0]

        sab_code_pairs = (
            grp[["STR", "SAB", "CODE"]]
            .drop_duplicates()
            .to_dict(orient="records")
        )

        # Each synonym mapped to its sorted (SAB, CODE) pairs
        synonym_sources = {}
        for _, row in grp.iterrows():
            synonym_sources.setdefault(row["STR"], set()).add((row["SAB"], row["CODE"]))
        synonym_sources = {k: sorted(v) for k, v in synonym_sources.items()}

        records.append(
            dict(
                CUI=cui,
                preferred_name=preferred_term,
                synonyms=synonyms,
                sab_code_pairs=sab_code_pairs,
                synonym_sources=synonym_sources,
            )
        )

    return pd.DataFrame(records)


def build_concepts_parquet(meta_dir: Path, parquet_path: Path) -> int:
    """Build the concept table and save it as Parquet. Returns the row count."""
    print(f">>> Reading MRCONSO.RRF from {meta_dir}")
    conso_df = read_mrconso(os.path.join(meta_dir, "MRCONSO.RRF"))
    canonical_df = build_canonical_concepts(conso_df)

    print(">>> Reading MRDEF.RRF and MRSTY.RRF")
    def_df = read_mrdef(os.path.join(meta_dir, "MRDEF.RRF"))
    sty_df = read_mrsty(os.path.join(meta_dir, "MRSTY.RRF"))

    merged_df = (
        canonical_df
        .merge(def_df, on="CUI", how="left")
        .merge(sty_df, on="CUI", how="left")
    )
    for col in ("definitions", "semantic_types"):
        merged_df[col] = merged_df[col].apply(lambda x: x if isinstance(x, list) else [])

    # Nested columns are stored as JSON strings so that Arrow can write them
    for col in ("synonym_sources", "sab_code_pairs", "semantic_types"):
        merged_df[col] = merged_df[col].apply(lambda x: json.dumps(x, ensure_ascii=False))

    merged_df.to_parquet(parquet_path, index=False)
    print(f">>> Saved concepts -> {parquet_path} | rows: {len(merged_df):,d}")
    return len(merged_df)


# ─────────────────────────────────────────────────────────
#  Term-level metadata
# ─────────────────────────────────────────────────────────
def write_terms_jsonl(parquet_path: Path, jsonl_path: Path) -> dict:
    """Flatten the concept table into one JSONL line per synonym and definition."""
    counts = {"string": 0, "definition": 0}
    pq_file = pq.ParquetFile(parquet_path)

    with jsonl_path.open("w", encoding="utf-8") as out:
        for batch in tqdm(pq_file.iter_batches(batch_size=BATCH_ROWS), desc="Terms"):
            df = batch.to_pandas()

            for _, row in df.iterrows():
                cui            = row["CUI"]
                preferred_name = row["preferred_name"]
                synonym_src    = json.loads(row["synonym_sources"])
                sem_types      = json.loads(row["semantic_types"])
                synonyms       = row["synonyms"]
                definitions    = row["definitions"]

                for term in synonyms:
                    out.write(json.dumps({
                        "term": term,
                        "cui": cui,
                        "preferred_name": preferred_name,
                        "sab_codes": synonym_src.get(term, []),
                        "text_type": "string",
                        "semantic_types": sem_types,
                        "definition_text": None,
                    }, ensure_ascii=False) + "\n")
                    counts["string"] += 1

                for def_text in definitions:
                    out.write(json.dumps({
                        "term": def_text,
                        "cui": cui,
                        "preferred_name": preferred_name,
                        "sab_codes": [],
                        "text_type": "definition",
                        "semantic_types": sem_types,
                        "definition_text": def_text,
                    }, ensure_ascii=False) + "\n")
                    counts["definition"] += 1

    total = counts["string"] + counts["definition"]
    print(f">>> Saved terms -> {jsonl_path} | lines: {total:,d} "
          f"(strings: {counts['string']:,d}, definitions: {counts['definition']:,d})")
    return counts


# ─────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the UMLS concept table and term-level metadata."
    )
    parser.add_argument(
        "--meta-dir", type=Path, default=DEFAULT_META_DIR,
        help="Folder containing MRCONSO.RRF, MRDEF.RRF and MRSTY.RRF "
             "(default: data/umls/2025AA/META).",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR,
        help="Output folder (default: data/metadata).",
    )
    args = parser.parse_args()

    for name in ("MRCONSO.RRF", "MRDEF.RRF", "MRSTY.RRF"):
        if not (args.meta_dir / name).is_file():
            parser.error(f"{name} not found in {args.meta_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = args.out_dir / CONCEPTS_FILE
    jsonl_path   = args.out_dir / TERMS_FILE

    build_concepts_parquet(args.meta_dir, parquet_path)
    write_terms_jsonl(parquet_path, jsonl_path)


if __name__ == "__main__":
    main()
