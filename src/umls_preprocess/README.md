# UMLS preprocessing

Builds the concept table and the term-level metadata that the embedding step indexes.

| Script | Input | Output |
| --- | --- | --- |
| `build_umls_metadata.py` | `MRCONSO.RRF`, `MRDEF.RRF`, `MRSTY.RRF` | `umls_concepts.parquet`, `umls_terms.jsonl` |

## UMLS licence and data

UMLS, SNOMED CT and MedDRA content is not redistributed with this repository. Each user needs a UMLS Metathesaurus License from the U.S. National Library of Medicine (https://uts.nlm.nih.gov/uts/) and must comply with the additional terms in the appendix to that licence.

LayMedAlign uses an English-language subset of the UMLS **2025AA** Metathesaurus, produced with MetamorphoSys (MMSYS-2025AA-20250307, bundled with the full release `umls-2025AA-full.zip`) using these settings:

| Setting | Value |
| --- | --- |
| Products installed | Metathesaurus only |
| Default subset | Active Subset |
| Input format | NLM Data File Format |
| Output format | Rich Release Format (RRF) |
| Source abbreviations | Versionless (e.g. `SNOMEDCT_US`) |
| Field truncation, MD5s, Unicode BOM, load scripts | None |
| Concepts containing only MTH atoms | Retained |
| Source selection | All sources with language `ENG` included, all other languages excluded |
| Precedence and suppressibility | NLM defaults |

When excluding non-English sources, check every "Confirm Selection" dialog so that no English parent vocabulary (for example `LNC` or `MDR`) is excluded together with its translations.

The resulting subset has these properties:

| Measure | Value |
| --- | --- |
| Atoms (rows) in `MRCONSO.RRF` | 10,491,848 |
| Distinct CUIs in `MRCONSO.RRF` | 3,453,664 |
| Sources | 105, all English |
| Languages | `ENG` only |

Copy `MRCONSO.RRF`, `MRDEF.RRF` and `MRSTY.RRF` from the subset's `2025AA/META` folder into `data/umls/2025AA/META/`, or pass `--meta-dir`.

## Installation

```bash
conda create -n laymedalign-umls python=3.10.18
conda activate laymedalign-umls
pip install -r src/umls_preprocess/requirements.txt
```

## Usage

```bash
python src/umls_preprocess/build_umls_metadata.py
# or
python src/umls_preprocess/build_umls_metadata.py --meta-dir /path/to/2025AA/META --out-dir /path/to/metadata
```

The script keeps English atoms, groups them by CUI and writes to `data/metadata/`:

- `umls_concepts.parquet`: one row per CUI with the preferred name (the first string flagged `ISPREF = Y`), synonyms, source codes per synonym, definitions and semantic types.
- `umls_terms.jsonl`: one line per synonym (`text_type = "string"`) and one per definition (`text_type = "definition"`), each carrying the CUI, preferred name, source codes and semantic types. Synonyms and definitions are both embedded by the next step.

## Expected output

| Output | Count |
| --- | --- |
| Concepts in `umls_concepts.parquet` | 3,453,664 |
| Lines in `umls_terms.jsonl` | 8,998,517 |
| of which synonyms | 8,664,157 |
| of which definitions | 334,360 |
