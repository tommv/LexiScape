"""Step 1 Engine: Corpus ingestion and normalization."""

import csv
import os
import sys

import pandas as pd


def _raise_csv_field_size_limit():
    """Raises Python's csv field size limit safely across all OS architectures (handles >128KB text cells)."""
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10


def _sniff_csv_sep_and_encoding(file_path):
    """Detects delimiter and encoding from the first 8KB so Pandas can use the fast C engine."""
    sample = ""
    detected_enc = "utf-8-sig"
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with open(file_path, "r", encoding=enc, errors="strict") as f:
                sample = f.read(8192)
            detected_enc = enc
            break
        except UnicodeDecodeError:
            continue

    if not sample:
        return ",", detected_enc

    first_line = sample.splitlines()[0] if sample.splitlines() else sample
    counts = {sep: first_line.count(sep) for sep in (";", ",", "\t")}
    best_sep = max(counts, key=counts.get)
    if counts[best_sep] > 0:
        return best_sep, detected_enc

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=";,\t")
        return dialect.delimiter, detected_enc
    except Exception:
        return ",", detected_enc


def parse_corpus_file(file_path):
    """
    Ingests and normalizes a raw corpus file (.csv, .tsv, .xlsx, .json, .txt)
    or a directory of .txt files into a standardized Pandas DataFrame with a unique `lexiscape_id`.
      - Directory of .txt files: 1 file = 1 document (with doc_code & source_file).
      - Single .txt file: split into paragraph documents on blank lines.
      - Tabular/JSON files (.csv, .tsv, .xlsx, .xls, .json): auto-detected by extension.
    """
    file_path = str(file_path)
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Corpus file '{file_path}' not found. Please check the file path or upload it to your environment."
        )

    ext = os.path.splitext(file_path)[1].lower()

    # Support a directory of .txt files (1 file = 1 document)
    if os.path.isdir(file_path):
        txt_files = sorted(
            f for f in os.listdir(file_path)
            if f.lower().endswith(".txt") and not f.startswith(".")
        )
        if not txt_files:
            raise ValueError(f"No .txt files found in directory '{file_path}'.")

        records = []
        for fname in txt_files:
            fpath = os.path.join(file_path, fname)
            doc_code = os.path.splitext(fname)[0]
            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                cleaned = f.read().strip()
            if cleaned:
                records.append({
                    "doc_code": doc_code,
                    "source_file": fname,
                    "text": cleaned,
                })
        df = pd.DataFrame(records)
        detected_fmt = "Plain Text Directory"
    # Auto-detect single file format by extension
    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            raw_content = f.read()
        units = [p.strip() for p in raw_content.split("\n\n") if p.strip()]
        if len(units) <= 1:
            units = [line.strip() for line in raw_content.splitlines() if line.strip()]
        df = pd.DataFrame({"text": units})
        detected_fmt = "Plain Text"
    elif ext == ".json":
        df = pd.read_json(file_path)
        detected_fmt = "JSON"
    elif ext in (".xls", ".xlsx"):
        df = pd.read_excel(file_path)
        detected_fmt = "Excel"
    else:
        # Sniff delimiter/encoding and prefer Pandas' compiled C engine (5-15x faster on large CSVs),
        # falling back gracefully to Python engine with raised field size limit if needed.
        sep, enc = _sniff_csv_sep_and_encoding(file_path)
        try:
            df = pd.read_csv(file_path, sep=sep, engine="c", encoding=enc, low_memory=False)
        except Exception:
            _raise_csv_field_size_limit()
            df = pd.read_csv(file_path, sep=None, engine="python", encoding=enc)
        detected_fmt = "CSV / Tabular"

    if df.empty:
        raise ValueError(f"Corpus file '{file_path}' is empty after parsing.")

    # Standardize column names (strip BOM, lowercase, and strip whitespace)
    df.columns = [str(c).lstrip("\ufeff").strip().lower() for c in df.columns]

    df = df.reset_index(drop=True)
    df["lexiscape_id"] = range(1, len(df) + 1)

    print(f"✅ Successfully parsed {len(df)} documents from '{file_path}' ({detected_fmt}).")
    return df
