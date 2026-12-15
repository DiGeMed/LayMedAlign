# SapBERT embeddings and FAISS index

Embeds every UMLS term from `umls_terms.jsonl` with SapBERT and builds the exact FAISS index that the normalization step searches.

| Script | Input | Output |
| --- | --- | --- |
| `embedder.py` | `data/metadata/umls_terms.jsonl` | `SapBERT.npy`, `SapBERT.parquet` |
| `faiss_indexer.py` | `SapBERT.npy` | `SapBERT.faiss` |
| `jsonl_to_parquet.py` | `SapBERT.jsonl` | `SapBERT.parquet` (only needed if `embedder.py` could not write Parquet) |

All outputs are written to `data/indexes/SapBERT/`; each script accepts `--out-dir` (and `embedder.py` also `--jsonl`) to use other locations.

## Installation

```bash
conda create -n laymedalign-index python=3.10.18
conda activate laymedalign-index
pip install -r src/embedding_index/requirements.txt
```

## Usage

```bash
python src/embedding_index/embedder.py
python src/embedding_index/faiss_indexer.py
```

`embedder.py` loads `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` at the pinned revision `090663c3ae57bf35ffe4d0d468a2a88d03051a4d`. Terms are tokenized with a maximum length of 128, mean-pooled over the last hidden state, L2-normalised and stored as `float32`. On a GPU the model runs in FP16 with a default batch size of 512. `SapBERT.parquet` holds the term metadata row-aligned with the vectors.

`faiss_indexer.py` builds an exact `IndexFlatIP` index. Because the vectors are unit length, inner-product search equals cosine similarity. The script checks that the index and the metadata have the same number of rows.

## Resources

LayMedAlign's index was built on an NVIDIA A100 GPU. Peak host memory was about 83 GiB for `embedder.py` and 50 to 62 GiB for `faiss_indexer.py`. The index takes about 27.6 GB on disk.

## Reference values

The output has 8,998,517 vectors of dimension 768 with no NaNs and unit norms, and `SapBERT.parquet` has 8,998,517 rows. The SHA256 of the original `SapBERT.npy`, given for reference, is:

```text
38585c2ee285d7efb3412f5021cc92f317c4e0d60217a55cd33d888192774774
```

Floating-point results can differ in the low-order bits between GPUs and library versions, so a rebuild may produce a different hash while giving the same retrieval results.
