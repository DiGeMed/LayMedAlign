# Concept normalization

`mcn.py` maps informal or noisy medical text to UMLS concepts or to codes from a chosen vocabulary.

```text
query → optional Qwen2-7B-Instruct correction → rule-based normalization
      → SapBERT embedding → FAISS search → TUI and vocabulary filtering → top-K concepts
```

It needs `SapBERT.faiss` and `SapBERT.parquet` from `src/embedding_index/`. By default they are read from `data/indexes/SapBERT/`; use `--index` and `--meta` to point elsewhere.

## Installation

```bash
conda create -n laymedalign python=3.10.18
conda activate laymedalign
pip install -r src/normalization/requirements.txt
```

`bitsandbytes` is optional. If it is installed, Qwen2-7B-Instruct loads in 8-bit; otherwise it loads in FP16 on a GPU.

## Interactive mode

```bash
python src/normalization/mcn.py --query "headache" --vocab snomed --topk 1

# with Qwen2-7B-Instruct correction
python src/normalization/mcn.py --query "sugar problem since five years" --vocab snomed --topk 5 --qwen
```

## Batch mode

```bash
python src/normalization/mcn.py --csv input.csv --header query --output results.csv --vocab snomed --topk 5

# with Qwen2-7B-Instruct correction
python src/normalization/mcn.py --csv input.csv --header query --output results_qwen.csv --vocab snomed --topk 5 --qwen
```

Files ending in `.csv` are read as CSV; other files are read as Excel workbooks. Quote phrases that contain commas.

## Options

| Option | Meaning |
| --- | --- |
| `--query` / `--csv` | Interactive mode starting with a query, or batch mode over a CSV file |
| `--header` | Column holding the queries (batch mode) |
| `--output` | Output CSV (batch mode) |
| `--vocab` | One or more vocabularies, e.g. `snomed`, `hpo`, `icd10`, `mesh`, `loinc`, or `concept` for CUI-level search (default) |
| `--topk` | Number of results per query (default 5) |
| `--qwen` | Enable Qwen2-7B-Instruct query correction |
| `--index`, `--meta` | FAISS index and aligned metadata (default `data/indexes/SapBERT/`) |
