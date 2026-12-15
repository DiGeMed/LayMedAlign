# LayMedAlign

A medical concept-normalization pipeline for mapping informal, noisy, misspelled, or patient-reported text to standardized medical concepts using **SapBERT**, **FAISS**, and optional **Qwen2-7B-Instruct** correction.

![LayMedAlign pipeline](MCN_GA.png)

## Overview

```text
Raw medical text
        ↓
Optional LLM-based correction
        ↓
SapBERT embedding
        ↓
L2 normalization
        ↓
FAISS similarity search
        ↓
Standardized UMLS/SNOMED-CT concept
```

The framework is designed primarily for isolated words, short phrases, and patient-reported medical descriptions.

## Features

- Biomedical semantic search using SapBERT
- Exact nearest-neighbour retrieval using FAISS `IndexFlatIP`
- Cosine similarity over L2-normalized embeddings
- Optional Qwen2-7B-Instruct query correction
- Interactive single-query mode
- Batch CSV processing
- Top-K concept retrieval
- Support for SNOMED CT, UMLS CUI, ICD, HPO, CPT, MedDRA, LOINC, MeSH, OMIM, NCI, Gene Ontology, and other UMLS vocabularies

## Modules

| Module | Description |
| --- | --- |
| [`umls_preprocess`](src/umls_preprocess) | Builds the UMLS concept table and term-level metadata from the UMLS RRF files |
| [`embedding_index`](src/embedding_index) | Embeds all UMLS terms with SapBERT and builds the FAISS index |
| [`normalization`](src/normalization) | Normalizes queries with optional LLM correction and SapBERT/FAISS retrieval |

Each module has its own README and pinned `requirements.txt`, and can be run on its own.

## Getting started

### Prerequisites

- Python 3.10
- A [UMLS licence](https://uts.nlm.nih.gov/uts/) to download the UMLS 2025AA release
- An NVIDIA GPU is recommended for building the embeddings and for Qwen2-7B-Instruct

UMLS, SNOMED CT and MedDRA files are not redistributed through this repository because they are subject to their respective licence conditions. Each user builds the index from their own copy of UMLS.

### Step 1: Preprocess UMLS

Create the English-language UMLS 2025AA subset described in [`src/umls_preprocess`](src/umls_preprocess), copy `MRCONSO.RRF`, `MRDEF.RRF` and `MRSTY.RRF` into `data/umls/2025AA/META/`, then run:

```bash
pip install -r src/umls_preprocess/requirements.txt
python src/umls_preprocess/build_umls_metadata.py
```

Output: `data/metadata/umls_concepts.parquet` and `data/metadata/umls_terms.jsonl`.

### Step 2: Build the SapBERT index

```bash
pip install -r src/embedding_index/requirements.txt
python src/embedding_index/embedder.py
python src/embedding_index/faiss_indexer.py
```

Output: `SapBERT.npy`, `SapBERT.parquet` and `SapBERT.faiss` in `data/indexes/SapBERT/`.

### Step 3: Normalize queries

```bash
pip install -r src/normalization/requirements.txt

python src/normalization/mcn.py --query "headache" --vocab snomed --topk 1
python src/normalization/mcn.py --query "sugar problem since five years" --vocab snomed --topk 5 --qwen
python src/normalization/mcn.py --csv input.csv --header query --output results.csv --vocab snomed --topk 5
```

All scripts use the `data/` paths above by default and accept command-line options for other locations (`--help` lists them).

## Repository structure

```text
.
├── README.md
├── MCN_GA.png
├── .gitignore
├── data/                              # Created locally, not version-controlled
│   ├── umls/2025AA/META/              #   UMLS RRF files (you provide)
│   ├── metadata/                      #   umls_concepts.parquet, umls_terms.jsonl
│   └── indexes/SapBERT/               #   SapBERT.npy, SapBERT.parquet, SapBERT.faiss
└── src/
    ├── umls_preprocess/               # Step 1: UMLS metadata
    │   ├── build_umls_metadata.py
    │   ├── requirements.txt
    │   └── README.md
    ├── embedding_index/               # Step 2: SapBERT embeddings and FAISS index
    │   ├── embedder.py
    │   ├── faiss_indexer.py
    │   ├── jsonl_to_parquet.py
    │   ├── requirements.txt
    │   └── README.md
    └── normalization/                 # Step 3: query normalization
        ├── mcn.py
        ├── requirements.txt
        └── README.md
```

## Benchmark

The embedding models, LLM correctors and evaluation results of the study are reported in the accompanying paper.

## Computational environment

| Module | Python | PyTorch | transformers |
| --- | --- | --- | --- |
| `umls_preprocess` | 3.10.18 | – | – |
| `embedding_index` | 3.10.18 | 1.13.1 | 4.36.2 |
| `normalization` | 3.10.18 | 2.4.0+cu121 | 4.57.6 |

The index was built on an NVIDIA A100 GPU.

## License

The license for this repository will be added before release.
