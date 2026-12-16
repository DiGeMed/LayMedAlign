#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SapBERT + FAISS biomedical concept search with optional
Qwen2-7B-Instruct query correction.

The FAISS index and metadata are built with the scripts in
src/umls_preprocess/ and src/embedding_index/. By default they are read
from data/indexes/SapBERT/; use --index and --meta to point elsewhere.

Usage:
  # Interactive loop mode
  python src/normalization/mcn.py --query "type 2 diabetes mellitus"

  # CSV batch mode
  python src/normalization/mcn.py --csv path/to/file.csv --header query --output out.csv

  # Enable LLM correction
  python src/normalization/mcn.py --query "headache" --qwen

  # Concepts together with their SNOMED CT codes
  python src/normalization/mcn.py --query "headache" --vocab concept snomed
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import ast
import json
import re
import string
import textwrap
import time
import unicodedata
from typing import List, Optional

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw): return x

# ─────────────────────────── PIPELINE CONFIG ────────────────────────
DEFAULT_TOPK       = 5
BATCH_OVERFETCH    = 1000
SCORE_THRESHOLD    = 0.50
EMBED_BATCH_SIZE   = 128
CHUNK_SIZE         = 512
SEP                = "|"

# ─────────────────────────── LLM CORRECTOR CONFIG ───────────────────
LLM_MODEL_ID          = "Qwen/Qwen2-7B-Instruct"
ENABLE_LLM_CORRECTION = False         # enabled at runtime via --qwen flag
LLM_MAX_NEW_TOKENS    = 40
LLM_DEVICE            = "cuda" if torch.cuda.is_available() else "cpu"

LLM_SYSTEM_MSG = (
    "You normalize patient-reported text into a standard biomedical symptom phrase. "
    "Instructions: "
    "1. Correct spelling and grammar. "
    "2. Rewrite only enough to form a clear symptom or clinical finding. "
    "3. Do NOT diagnose, speculate, or name medications. "
    "4. Do NOT add new symptoms. "
    "5. Prefer terminology suitable for UMLS / SNOMED matching. "
    "6. Output exactly one short phrase and nothing else. "
    "7. If the input contains a recognized medical term, preserve it exactly as is. "
    "Do NOT simplify it."
)

# ─────────────────────────── UMLS VOCAB MAP ─────────────────────────
CONCEPT = "concept"                   # concept-level (CUI) search

# Every source vocabulary (SAB) in the English UMLS 2025AA index.
UMLS_SABS = """
    AIR ALT AOD AOT ATC BI CCC CCPSS CCS CCSR_ICD10CM CCSR_ICD10PCS CDCREC CDT
    CHV COSTAR CPM CPT CSP CST CVX DDB DRUGBANK DSM-5 DXP FMA GO GS HCDT HCPCS
    HCPT HGNC HL7V2.5 HL7V3.0 HPO ICD10 ICD10AE ICD10AM ICD10AMAE ICD10CM
    ICD10PCS ICD9CM ICF ICF-CY ICNP ICPC ICPC2EENG ICPC2ICD10ENG ICPC2P JABL
    LCH LCH_NW LNC MCM MDR MED-RT MEDCIN MEDLINEPLUS MMSL MMX MSH MTH MTHCMSFRF
    MTHICD9 MTHICPC2EAE MTHICPC2ICD10AE MTHMST MTHSPL MVX NANDA-I NCBI NCI NDDF
    NEU NIC NOC NUCCHCPT OMIM OMS ORPHANET PCDS PDQ PNDS PPAC PSY QMR RAM RCD
    RCDAE RCDSA RCDSY RXNORM SNM SNMI SNOMEDCT_US SNOMEDCT_VET SOP SPN SRC ULT
    UMD USP USPMG UWDA VANDF WHO
""".split()

# Everyday names. Capitals, spaces, hyphens and underscores are ignored,
# so "ICD-10-CM", "icd10cm" and "icd_10_cm" are the same.
VOCAB_ALIASES: dict[str, str] = {
    "concept":       CONCEPT,
    "cui":           CONCEPT,
    "snomed":        "SNOMEDCT_US",
    "snomedct":      "SNOMEDCT_US",
    "snomedvet":     "SNOMEDCT_VET",
    "meddra":        "MDR",
    "hp":            "HPO",
    "icd10":         "ICD10CM",
    "icd10who":      "ICD10",
    "icd9":          "ICD9CM",
    "rx":            "RXNORM",
    "loinc":         "LNC",
    "mesh":          "MSH",
    "ncit":          "NCI",
    "geneontology":  "GO",
    "orpha":         "ORPHANET",
    "ncbitaxonomy":  "NCBI",
    "taxonomy":      "NCBI",
    "readcodes":     "RCD",
    "ctv3":          "RCD",
    "whoart":        "WHO",
    "nanda":         "NANDA-I",
    "hl7":           "HL7V3.0",
    "metathesaurus": "MTH",
}


def _vocab_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


_VOCAB_LOOKUP = {_vocab_key(sab): sab for sab in UMLS_SABS}
_VOCAB_LOOKUP.update(VOCAB_ALIASES)


def resolve_vocabs(raw: list[str]) -> list[str]:
    """Turn the names given to --vocab into UMLS names, in the order typed."""
    resolved: list[str] = []
    for v in raw:
        sab = _VOCAB_LOOKUP.get(_vocab_key(v))
        if sab is None:
            raise SystemExit(
                f"[ERROR] Unknown vocabulary: {v!r}\n"
                "        Common names: concept, snomed, meddra, icd10, icd9, hpo, mesh,\n"
                "        loinc, rxnorm, omim, nci, go, cpt. Run with --help for the full list."
            )
        if sab not in resolved:
            resolved.append(sab)
    return resolved


def split_vocabs(vocabs: list[str] | None) -> tuple[bool, list[str]]:
    """(concept-level search?, vocabularies whose codes are wanted)"""
    sabs = [v for v in vocabs or [] if v != CONCEPT]
    return len(sabs) == 0 or CONCEPT in vocabs, sabs


# ─────────────────────────── THREADING ──────────────────────────────
_N_THREADS = min(8, os.cpu_count())
torch.set_num_threads(_N_THREADS)
torch.set_num_interop_threads(2)

# ─────────────────────────── PATHS ──────────────────────────────────
MODEL_NAME     = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
MODEL_REVISION = "090663c3ae57bf35ffe4d0d468a2a88d03051a4d"
_REPO_DIR      = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IDX_PATH       = os.path.join(_REPO_DIR, "data", "indexes", "SapBERT", "SapBERT.faiss")
META_PATH      = os.path.join(_REPO_DIR, "data", "indexes", "SapBERT", "SapBERT.parquet")

# ─────────────────────────── TUI FILTER ─────────────────────────────
ENABLE_TUI_FILTER = False
ALLOWED_TUIS = {
    # Activities
    "T052", "T064", "T057",
    # Anatomy
    "T017", "T029", "T023", "T030", "T031", "T022", "T025", "T026", "T018", "T021", "T024",
    # Chemicals & Drugs
    "T116", "T195", "T123", "T104", "T126", "T131", "T125", "T129", "T130", "T197",
    "T114", "T109", "T121", "T192", "T127",
    # Concepts
    "T082", "T079",
    # Devices
    "T203", "T074", "T075",
    # Disorders & Findings
    "T190", "T049", "T019", "T047", "T050", "T033", "T037", "T048", "T191", "T046", "T184",
    # Sequences & Genetics
    "T087", "T088", "T028", "T085", "T086",
    # Geographic
    "T083",
    # Living Beings & Groups
    "T100", "T007", "T004", "T096", "T016", "T001", "T101", "T098", "T097", "T005", "T168",
    # Organizations
    "T095",
    # Phenomena & Results
    "T038", "T069", "T034", "T070",
    # Functions & Attributes
    "T043", "T201", "T045", "T044", "T032", "T040", "T042", "T039",
    # Procedures
    "T060", "T065", "T058", "T059", "T063", "T062", "T061",
}

# ════════════════════════════════════════════════════════════════════
# LLM CORRECTOR  (lazy-loaded, identical to qwen2_7b_norm_fast.py)
# ════════════════════════════════════════════════════════════════════
_llm_tokenizer = None
_llm_model     = None


def _load_llm() -> None:
    """Load Qwen2-7B tokenizer + model once, in 8-bit if bitsandbytes is available."""
    global _llm_tokenizer, _llm_model

    if _llm_model is not None:
        return  # already loaded

    print(f"[LLM] Loading {LLM_MODEL_ID} ...")
    from transformers import AutoTokenizer as AT, AutoModelForCausalLM

    _llm_tokenizer = AT.from_pretrained(LLM_MODEL_ID, trust_remote_code=True)
    if _llm_tokenizer.pad_token is None:
        _llm_tokenizer.pad_token = _llm_tokenizer.eos_token
    _llm_tokenizer.padding_side = "left"   # decoder-only models need left-padding

    try:
        import bitsandbytes  # noqa: F401
        _llm_model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL_ID,
            load_in_8bit=True,
            device_map="auto",
            trust_remote_code=True,
        )
        print("[LLM] Loaded in 8-bit mode (bitsandbytes).")
    except ImportError:
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        _llm_model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL_ID,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        print(f"[LLM] Loaded in {dtype} mode (no bitsandbytes).")

    _llm_model.eval()
    print("[LLM] Model ready.")


def _clean_llm_output(raw: str, original: str) -> str:
    """Strip residual markers, whitespace, and quotes. Falls back to original."""
    for marker in ("Output:", "output:"):
        if marker in raw:
            raw = raw.split(marker)[-1]
    cleaned = raw.strip().strip('"').strip("'").strip()
    if not cleaned or len(cleaned) > 300:
        return original
    return cleaned


@torch.inference_mode()
def llm_correct_batch(texts: List[str]) -> List[str]:
    """
    Correct a list of raw query strings via Qwen2-7B-Instruct.

    Uses apply_chat_template + per-query inference to avoid:
      1. Trailing quote from raw prompt template bleeding into output.
      2. Padding/device-map corruption causing wrong outputs for some
         batch items (e.g. 'twitch' -> 'Rash on arm').
    """
    if not ENABLE_LLM_CORRECTION:
        return texts

    _load_llm()

    corrected = []
    for original in texts:
        try:
            messages = [
                {"role": "system", "content": LLM_SYSTEM_MSG},
                {"role": "user",   "content": original},
            ]

            prompt_ids = _llm_tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            )

            device     = next(_llm_model.parameters()).device
            prompt_ids = prompt_ids.to(device)

            out_ids = _llm_model.generate(
                prompt_ids,
                max_new_tokens=LLM_MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=_llm_tokenizer.pad_token_id,
                eos_token_id=_llm_tokenizer.eos_token_id,
            )

            new_ids = out_ids[:, prompt_ids.shape[1]:]
            raw     = _llm_tokenizer.decode(new_ids[0], skip_special_tokens=True)
            corrected.append(_clean_llm_output(raw, original))

        except Exception as e:
            print(f"[LLM][WARN] Failed on {original!r}: {e} — using original.")
            corrected.append(original)

    return corrected


# ════════════════════════════════════════════════════════════════════
# SAPBERT MODEL, FAISS INDEX AND METADATA (loaded by load_resources)
# ════════════════════════════════════════════════════════════════════
_tokenizer   = None
_model       = None
_faiss_index = None
_meta_df     = None


def load_resources(idx_path: str = IDX_PATH, meta_path: str = META_PATH) -> None:
    """Load SapBERT, the FAISS index and the aligned metadata."""
    global _tokenizer, _model, _faiss_index, _meta_df

    for path in (idx_path, meta_path):
        if not os.path.exists(path):
            raise SystemExit(
                f"[ERROR] File not found: {path}\n"
                "        Build the index first (see the README), "
                "or pass --index and --meta."
            )

    print("Loading SapBERT …")
    _tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, trust_remote_code=True
    )
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token

    _model = AutoModel.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, use_safetensors=True, trust_remote_code=True
    ).eval()

    print("Loading FAISS index and metadata …")
    _faiss_index = faiss.read_index(idx_path)
    faiss.omp_set_num_threads(_N_THREADS)

    _meta_df = pd.read_parquet(meta_path)
    if "sab_codes" in _meta_df.columns:
        _meta_df["sab_codes"] = _meta_df["sab_codes"].apply(parse_sab_codes)

    if _faiss_index.ntotal != len(_meta_df):
        raise SystemExit(
            f"[ERROR] Index has {_faiss_index.ntotal:,} vectors but metadata has "
            f"{len(_meta_df):,} rows; they must come from the same build."
        )

# ════════════════════════════════════════════════════════════════════
# PARSERS
# ════════════════════════════════════════════════════════════════════
_TUI_RE = re.compile(r"T\d{3}")


def _coerce_list(x) -> list[str]:
    if x is None:
        return []
    if isinstance(x, (list, tuple, np.ndarray, pd.Series)):
        return [str(v) for v in x]
    return [str(x)]


def _try_parse(s: str):
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        return ast.literal_eval(s)
    except Exception:
        return None


def parse_sab_codes(val) -> dict[str, list[str]]:
    if val is None:
        return {}
    if isinstance(val, dict):
        return {k: _coerce_list(v) for k, v in val.items()}
    if isinstance(val, str):
        parsed = _try_parse(val.strip())
        return parse_sab_codes(parsed) if parsed is not None else {}
    if isinstance(val, (list, tuple, np.ndarray)):
        out: dict[str, list[str]] = {}
        for pair in val:
            if isinstance(pair, (list, tuple, np.ndarray)) and len(pair) == 2:
                k, v = str(pair[0]).strip(), str(pair[1]).strip()
                out.setdefault(k, []).append(v)
        return out
    return {}


def parse_semantic_types(val) -> list[dict]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    if isinstance(val, dict):
        return [val]
    if isinstance(val, list):
        return [x for x in val if isinstance(x, dict)]
    if isinstance(val, str):
        parsed = _try_parse(val.strip())
        return parse_semantic_types(parsed) if parsed is not None else []
    return []


def extract_tuis(row: dict) -> set[str]:
    items = parse_semantic_types(row.get("semantic_types"))
    tuis = {
        _TUI_RE.search(d.get("TUI") or d.get("tui") or "").group(0)
        for d in items
        if _TUI_RE.search(d.get("TUI") or d.get("tui") or "")
    }
    if not tuis:
        tuis = set(_TUI_RE.findall(str(row.get("semantic_types", ""))))
    return tuis


# ════════════════════════════════════════════════════════════════════
# FILTERING & VOCAB LOOKUP
# ════════════════════════════════════════════════════════════════════

def passes_tui_filter(row: dict) -> bool:
    if not ENABLE_TUI_FILTER:
        return True
    tuis = extract_tuis(row)
    return bool(tuis and tuis & ALLOWED_TUIS)


def get_codes(sab: dict, vocabs: list[str] | None) -> list[str]:
    if not isinstance(sab, dict):
        return []
    if vocabs:
        out: list[str] = []
        for v in vocabs:
            out.extend(_coerce_list(sab.get(v, [])))
        return out
    out = []
    for v in sab.values():
        out.extend(_coerce_list(v))
    return out


_cui_rows = None


def concept_codes(cui: str, sabs: list[str]) -> dict[str, list[str]]:
    """All codes of a concept in each vocabulary, from every term of that concept."""
    global _cui_rows
    if _cui_rows is None:
        _cui_rows = _meta_df.groupby("cui").indices
    terms = [_meta_df["sab_codes"].iat[i] for i in _cui_rows.get(cui, [])]
    return {
        v: list(dict.fromkeys(c for sab in terms for c in get_codes(sab, [v])))
        for v in sabs
    }


# ════════════════════════════════════════════════════════════════════
# TEXT NORMALISATION
# ════════════════════════════════════════════════════════════════════
_ALLOWED_CHARS = set(string.ascii_lowercase + string.digits + " -_/.,'")

_NEGATION_MAP = {
    k.replace("'", ""): v
    for k, v in {
        "can't": "cannot", "won't": "will not", "shouldn't": "should not",
        "wouldn't": "would not", "don't": "do not", "doesn't": "does not",
        "didn't": "did not", "isn't": "is not", "aren't": "are not",
        "wasn't": "was not", "weren't": "were not", "hasn't": "has not",
        "haven't": "have not", "hadn't": "had not",
    }.items()
}


def normalize_negations(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"[`´‘’ʼ′]", "'", text)
    text = re.sub(r"\bca\s*n't\b", "cannot", text)
    text = re.sub(r"\bwo\s*n't\b", "will not", text)
    text = re.sub(r"\b(\w+)\s*n't\b", r"\1 not", text)
    return " ".join(_NEGATION_MAP.get(t.lower().replace("'", ""), t) for t in text.split())


def basic_normalize(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(ch if ch in _ALLOWED_CHARS else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess(text: str) -> str:
    return basic_normalize(normalize_negations(text))


# ════════════════════════════════════════════════════════════════════
# EMBEDDING
# ════════════════════════════════════════════════════════════════════

@torch.inference_mode()
def embed_batch(texts: list[str]) -> np.ndarray:
    chunks = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        enc = _tokenizer(
            texts[start : start + EMBED_BATCH_SIZE],
            return_tensors="pt", padding=True,
            truncation=True, max_length=128,
        )
        hid = _model(**enc).last_hidden_state
        msk = enc["attention_mask"].unsqueeze(-1).to(hid.dtype)
        pooled = (hid * msk).sum(1) / msk.sum(1).clamp(min=1e-9)
        chunks.append(F.normalize(pooled, p=2, dim=1).cpu().numpy().astype("float32"))
    return np.vstack(chunks)


# ════════════════════════════════════════════════════════════════════
# CORE HIT PROCESSING
# ════════════════════════════════════════════════════════════════════

def _process_raw_hits(
    scores: np.ndarray,
    indices: np.ndarray,
    vocabs: list[str] | None,
) -> list[dict]:
    concept, sabs = split_vocabs(vocabs)
    if not concept:
        code_map: dict[tuple[str, str], dict] = {}
        for score, rid in zip(scores, indices):
            if rid < 0 or rid >= len(_meta_df) or score < SCORE_THRESHOLD:
                continue
            row = _meta_df.iloc[rid].to_dict()
            if not passes_tui_filter(row):
                continue
            sab = row.get("sab_codes", {})
            if not isinstance(sab, dict):
                sab = parse_sab_codes(sab)
            codes = [(v, str(c)) for v in sabs for c in get_codes(sab, [v])]
            if not codes:
                continue
            sc    = float(score)
            pname = str(row.get("term", "") or "").strip() or None
            cui   = str(row.get("cui", "") or "").strip() or None
            for key in codes:
                if key not in code_map or sc > code_map[key]["best_score"]:
                    code_map[key] = {"vocab": key[0], "code": key[1], "best_score": sc,
                                     "best_term": pname, "cui": cui}
        return sorted(code_map.values(), key=lambda h: -h["best_score"])

    else:
        cui_map: dict[str, dict] = {}
        for score, rid in zip(scores, indices):
            if rid < 0 or rid >= len(_meta_df) or score < SCORE_THRESHOLD:
                continue
            row = _meta_df.iloc[rid].to_dict()
            if not passes_tui_filter(row):
                continue
            sab = row.get("sab_codes", {})
            if not isinstance(sab, dict):
                sab = parse_sab_codes(sab)
            cui = str(row.get("cui", "") or "").strip() or None
            if not cui:
                continue
            sc    = float(score)
            pname = str(row.get("preferred_name", "") or "").strip() or None
            if cui not in cui_map or sc > cui_map[cui]["best_score"]:
                cui_map[cui] = {"code": None, "best_score": sc, "best_term": pname, "cui": cui}
        return sorted(cui_map.values(), key=lambda h: -h["best_score"])


# ════════════════════════════════════════════════════════════════════
# BUILD OUTPUT ROWS
# ════════════════════════════════════════════════════════════════════

def _build_output_rows(
    df_idx: int,
    query_original: str,
    query_llm: str,
    query_fixed: str,
    hits: list[dict],
    vocabs: list[str] | None,
    topk: int = DEFAULT_TOPK,
) -> list[dict]:
    """
    Long-format output — one row per hit.
    The vocab column names the vocabulary of each code. With "concept" plus
    other vocabularies, each concept gets one extra column of codes per vocabulary.
    Now carries query_llm (post-LLM, pre-normalisation text) alongside
    query_original and query_normalized, matching qwen2_7b_norm_fast.py output.
    """
    concept, sabs = split_vocabs(vocabs)
    id_key        = "cui" if concept else "code"
    rows          = []

    for rank, h in enumerate(hits[:topk], 1):
        row = {
            "input_row_index":  df_idx         if rank == 1 else "",
            "query_original":   query_original  if rank == 1 else "",
            "query_llm":        query_llm       if rank == 1 else "",
            "query_normalized": query_fixed     if rank == 1 else "",
            "vocab":            h["vocab"] if not concept else CONCEPT if rank == 1 else "",
            "rank":             rank,
            id_key:             h.get(id_key) or None,
            "term":             h.get("best_term") or None,
            "score":            round(h["best_score"], 4),
        }
        if concept and sabs:
            codes = concept_codes(h["cui"], sabs)
            row.update({v: SEP.join(codes[v]) for v in sabs})
        rows.append(row)

    return rows


# ════════════════════════════════════════════════════════════════════
# MAIN PROCESSING FUNCTION
# ════════════════════════════════════════════════════════════════════

def read_input(input_file: str, colname: str) -> pd.DataFrame:
    """Read the CSV or Excel file and check that it has queries to search."""
    if not os.path.isfile(input_file):
        raise SystemExit(f"[ERROR] File not found: {input_file}")

    is_csv = input_file.lower().endswith(".csv")
    try:
        df = (pd.read_csv if is_csv else pd.read_excel)(input_file, dtype=object)
    except UnicodeDecodeError:
        raise SystemExit(
            f"[ERROR] {input_file} is not saved as UTF-8.\n"
            "        In Excel, save it as \"CSV UTF-8 (Comma delimited)\" or as .xlsx."
        )
    except Exception as exc:
        reason = f" ({str(exc).strip().splitlines()[0]})" if is_csv and str(exc).strip() else ""
        raise SystemExit(
            f"[ERROR] Could not read {input_file}{reason}.\n"
            "        Use a comma-separated .csv file or an Excel .xlsx file."
        )

    df.columns = df.columns.astype(str)
    if colname not in df.columns:
        raise SystemExit(
            f"[ERROR] Column {colname!r} is not in {input_file}.\n"
            f"        Available columns: {', '.join(df.columns)}\n"
            "        Pass one of these with --header."
        )
    if empty_rows(df[colname]).all():
        raise SystemExit(f"[ERROR] Column {colname!r} in {input_file} has no text to search.")
    return df


def empty_rows(col: pd.Series) -> pd.Series:
    return col.isna() | (col.astype(str).str.strip() == "")


def process_file(
    df: pd.DataFrame,
    colname: str,
    output_file: str,
    overfetch: int = BATCH_OVERFETCH,
    vocabs: list[str] | None = None,
    topk: int = DEFAULT_TOPK,
) -> pd.DataFrame:

    empty = empty_rows(df[colname])
    output_rows: list[dict] = []
    total_chunks = (len(df) + CHUNK_SIZE - 1) // CHUNK_SIZE

    for chunk_start in tqdm(range(0, len(df), CHUNK_SIZE), desc="Chunks"):
        chunk_idx = chunk_start // CHUNK_SIZE
        chunk = df.iloc[chunk_start : chunk_start + CHUNK_SIZE]

        items = [
            (idx, str(raw).strip())
            for idx, raw in chunk[colname].items()
            if not empty[idx]
        ]
        if not items:
            continue

        raw_queries = [raw for _, raw in items]

        # ── STEP 1: LLM correction (per-query via chat template) ────
        if ENABLE_LLM_CORRECTION:
            print(f"[LLM] Correcting {len(raw_queries)} queries "
                  f"(chunk {chunk_idx+1}/{total_chunks}, row {chunk_start}) ...")
            t0 = time.perf_counter()
            llm_queries = llm_correct_batch(raw_queries)
            print(f"[TIME] LLM correction: {time.perf_counter()-t0:.1f}s "
                  f"({(time.perf_counter()-t0)/len(raw_queries):.2f}s/query)")
        else:
            llm_queries = raw_queries

        # ── STEP 2: Rule-based normalisation ────────────────────────
        norms = [preprocess(q) for q in llm_queries]

        # ── STEP 3: Embed ────────────────────────────────────────────
        query_matrix = embed_batch(norms)

        # ── STEP 4: FAISS search ─────────────────────────────────────
        D_mat, I_mat = _faiss_index.search(query_matrix, overfetch)

        # ── STEP 5: Post-process each query ──────────────────────────
        for i, (df_idx, query_original) in enumerate(items):
            try:
                hits = _process_raw_hits(D_mat[i], I_mat[i], vocabs)

                if not hits:
                    print(f"[INFO] No hits for row {df_idx}: {query_original!r}")

                output_rows.extend(
                    _build_output_rows(
                        df_idx,
                        query_original,
                        llm_queries[i],
                        norms[i],
                        hits,
                        vocabs,
                        topk,
                    )
                )
            except Exception as exc:
                print(f"[WARN] Failed on {query_original!r}: {exc}")

    concept, sabs = split_vocabs(vocabs)
    out_df = pd.DataFrame(output_rows, columns=[
        "input_row_index", "query_original", "query_llm", "query_normalized", "vocab",
        "rank", "cui" if concept else "code", "term", "score", *(sabs if concept else []),
    ])
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    out_df.to_csv(output_file, index=False)
    if empty.any():
        skipped = [str(i) for i in df.index[empty]]
        shown   = ", ".join(skipped[:20]) + (", ..." if len(skipped) > 20 else "")
        print(f"[INFO] {len(skipped)} of {len(df)} rows were empty and were skipped "
              f"(input_row_index: {shown})")
    print(f"[INFO] Exported {len(out_df)} rows → {output_file}")
    return out_df


# ════════════════════════════════════════════════════════════════════
# INTERACTIVE QUERY MODE
# ════════════════════════════════════════════════════════════════════

_SAB_LABELS: dict[str, str] = {
    "SNOMEDCT_US": "SNOMED Code",
    "MDR":         "MedDRA Code",
    "HPO":         "HPO Code",
    "ICD10CM":     "ICD-10 Code",
    "ICD10PCS":    "ICD-10 PCS Code",
    "ICD9CM":      "ICD-9 Code",
    "RXNORM":      "RxNorm Code",
    "LNC":         "LOINC Code",
    "OMIM":        "OMIM Code",
    "MSH":         "MeSH Code",
    "NCI":         "NCI Code",
    "GO":          "GO Code",
}


def _id_column_header(vocabs: list[str] | None) -> str:
    concept, sabs = split_vocabs(vocabs)
    if concept:
        return "CUI" if not sabs else "CUI / Codes"
    return _SAB_LABELS.get(sabs[0], f"{sabs[0]} Code") if len(sabs) == 1 else "Code"


def _print_hits(hits: list[dict], vocabs: list[str] | None, topk: int,
                query_original: str = "", query_llm: str = "",
                query_norm: str = "") -> None:
    if not hits:
        print("\n  [no results]\n")
        return

    sliced        = hits[:topk]
    concept, sabs = split_vocabs(vocabs)
    vocab_label   = ", ".join(vocabs) if vocabs else CONCEPT

    w_rank  = 4
    w_vocab = 15 if sabs else 0       # Vocabulary column, not needed for CUIs alone
    w_score = 8
    w_id    = 20
    w_term  = 39
    W       = w_rank + w_score + w_id + w_term + 13 + (w_vocab + 3 if sabs else 0)

    id_header = _id_column_header(vocabs)

    def divider(left="├", mid="┼", right="┤", fill="─"):
        return (
            left + fill * (w_rank  + 2) + mid
                 + (fill * (w_vocab + 2) + mid if sabs else "")
                 + fill * (w_id    + 2) + mid
                 + fill * (w_term  + 2) + mid
                 + fill * (w_score + 2) + right
        )

    def row_line(rank, vocab, score, id_val, term):
        return (
            f"│ {rank:<{w_rank}} │"
            + (f" {vocab:<{w_vocab}} │" if sabs else "") +
            f" {id_val:<{w_id}} │"
            f" {term:<{w_term}} │"
            f" {score:<{w_score}} │"
        )

    print()
    print("┌" + "─" * (W - 2) + "┐")
    title = f"  Vocab: {vocab_label}   │   Top-{topk} results"
    print(f"│{title:<{W-2}}│")
    if query_original:
        print(f"│{'  Original:   ' + query_original:<{W-2}}│")
    if query_llm and query_llm != query_original:
        print(f"│{'  LLM output: ' + query_llm:<{W-2}}│")
    if query_norm:
        print(f"│{'  Normalized: ' + query_norm:<{W-2}}│")
    print(divider("├", "┬", "┤"))
    print(row_line("#", "Vocabulary", "Score", id_header, "Best Matching Term"))
    print(divider())

    for i, h in enumerate(sliced):
        rank   = str(i + 1)
        score  = f"{h['best_score']:.2f}"
        id_val = h.get("cui") if concept else h.get("code")
        term   = (h.get("best_term") or "—")[:w_term]
        print(row_line(rank, CONCEPT if concept else h["vocab"], score, id_val or "—", term))
        if concept and sabs:
            w_codes = w_id + w_term + w_score + 6
            for v, codes in concept_codes(h["cui"], sabs).items():
                for n, line in enumerate(textwrap.wrap(", ".join(codes), w_codes) or ["—"]):
                    print(f"│ {'':<{w_rank}} │ {v if n == 0 else '':<{w_vocab}} │ {line:<{w_codes}} │")

    print(divider("└", "┴", "┘"))
    print()


def _save_prompt(hits: list[dict], query_original: str, query_llm: str,
                 query_fixed: str, vocabs: list[str] | None, topk: int) -> None:
    ans = input("  Save results to a file? [y/n]: ").strip().lower()
    if ans != "y":
        return
    path = input("  Output file path: ").strip()
    if not path:
        print("  [WARN] Empty path — skipping save.")
        return
    rows = _build_output_rows(0, query_original, query_llm, query_fixed, hits, vocabs, topk)
    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    out_df.to_csv(path, index=False)
    print(f"  [INFO] Saved → {path}")


def run_interactive(first_query: str, vocabs: list[str] | None, topk: int) -> None:
    """Interactive search loop with LLM correction applied to every query."""
    query = first_query
    while True:
        query = query.strip()
        if not query:
            print("\n  [WARN] Empty query — skipping.")
        else:
            # LLM correction
            if ENABLE_LLM_CORRECTION:
                print(f"\n  [LLM] Correcting query ...")
                query_llm = llm_correct_batch([query])[0]
                print(f"  [LLM] {query!r} → {query_llm!r}")
            else:
                query_llm = query

            query_norm = preprocess(query_llm)
            print(f"\n  Searching: \"{query}\" ...")
            qv   = embed_batch([query_norm])
            D, I = _faiss_index.search(qv, BATCH_OVERFETCH)
            hits = _process_raw_hits(D[0], I[0], vocabs)
            _print_hits(hits, vocabs, topk,
                        query_original=query,
                        query_llm=query_llm,
                        query_norm=query_norm)
            _save_prompt(hits, query, query_llm, query_norm, vocabs, topk)

        ans = input("  Search another query? [y/n]: ").strip().lower()
        if ans != "y":
            print("\n  Bye.\n")
            break
        query = input("  Query: ").strip()


# ════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════════════

def _topk(value: str) -> int:
    if not value.strip().isdecimal() or int(value) < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number, 1 or more (got {value!r})")
    return int(value)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SapBERT biomedical concept search with Qwen2-7B LLM query correction",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--query", metavar="QUERY",
        help="Run in interactive loop mode, starting with this query.",
    )
    mode.add_argument(
        "--csv", metavar="FILE",
        help="Run in batch mode over a CSV or Excel (.xlsx) file.",
    )
    p.add_argument(
        "--header", metavar="COL",
        help="Column name in the file that contains the queries (required with --csv).",
    )
    p.add_argument(
        "--output", metavar="FILE",
        help="Output CSV path (required with --csv).",
    )
    p.add_argument(
        "--vocab", metavar="VOCAB", nargs="+", default=["concept"],
        help=(
            "One or more UMLS vocabularies, in capitals or not, e.g.:\n"
            "  --vocab snomed\n"
            "  --vocab snomed meddra icd10\n"
            "  --vocab concept snomed    (concepts with their SNOMED CT codes)\n"
            "Default: concept (CUI-level search, no vocab filter).\n"
            "Short names:\n"
            + textwrap.fill(", ".join(f"{k}={v}" for k, v in VOCAB_ALIASES.items()), 54, initial_indent="  ",
                            subsequent_indent="  ") + "\n"
            "UMLS names (icd10 means ICD10CM; use icd10who for ICD10):\n"
            + textwrap.fill(", ".join(UMLS_SABS), 54, initial_indent="  ",
                            subsequent_indent="  ", break_on_hyphens=False)
        ),
    )
    p.add_argument(
        "--topk", metavar="N", type=_topk, default=DEFAULT_TOPK,
        help=f"Number of top hits to return, ranked by score (default: {DEFAULT_TOPK}).",
    )
    p.add_argument(
        "--qwen", action="store_true",
        help="Enable Qwen2-7B-Instruct LLM query correction before embedding.",
    )
    p.add_argument(
        "--index", metavar="FILE", default=IDX_PATH,
        help="FAISS index built by src/embedding_index/faiss_indexer.py\n"
             "(default: data/indexes/SapBERT/SapBERT.faiss).",
    )
    p.add_argument(
        "--meta", metavar="FILE", default=META_PATH,
        help="Metadata parquet aligned with the index\n"
             "(default: data/indexes/SapBERT/SapBERT.parquet).",
    )
    return p


if __name__ == "__main__":
    parser = _build_parser()
    args = parser.parse_args()

    if args.qwen:
        ENABLE_LLM_CORRECTION = True

    vocabs = resolve_vocabs(args.vocab)
    print(f"[CFG] vocab       = {', '.join(vocabs)}")
    print(f"[CFG] topk        = {args.topk}")
    print(f"[CFG] llm_correct = {'ON' if ENABLE_LLM_CORRECTION else 'OFF'} ({LLM_MODEL_ID})")
    print(f"[CFG] index       = {args.index}")
    print(f"[CFG] meta        = {args.meta}")

    if args.csv is not None:
        if not args.header:
            parser.error("--header is required when using --csv")
        if not args.output:
            parser.error("--output is required when using --csv")
        queries = read_input(args.csv, args.header)   # checked before the slow loading

    load_resources(args.index, args.meta)

    if args.query is not None:
        try:
            run_interactive(args.query, vocabs=vocabs, topk=args.topk)
        except (EOFError, KeyboardInterrupt):         # Ctrl-D or Ctrl-C
            print("\n\n  Bye.\n")

    else:  # --csv mode
        print(f"[CFG] csv    = {args.csv}")
        print(f"[CFG] header = {args.header}")
        print(f"[CFG] output = {args.output}")
        process_file(queries, args.header, args.output, vocabs=vocabs, topk=args.topk)
