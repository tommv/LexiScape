"""Step 2 Engine: External metadata table loading and corpus enrichment."""

import csv
import os

import pandas as pd


def _read_metadata_table(file_path):
    """Reads an external metadata CSV/TSV/Excel table with delimiter and encoding auto-detection."""
    file_path = str(file_path)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Metadata file '{file_path}' not found.")

    ext = os.path.splitext(file_path)[1].lower()
    if ext in (".xlsx", ".xls"):
        df_meta = pd.read_excel(file_path)
    else:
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

        first_line = sample.splitlines()[0] if sample.splitlines() else sample
        counts = {sep: first_line.count(sep) for sep in (";", ",", "\t")}
        best_sep = max(counts, key=counts.get)
        if counts[best_sep] > 0:
            sep = best_sep
        else:
            try:
                sep = csv.Sniffer().sniff(sample, delimiters=";,\t").delimiter
            except Exception:
                sep = ","

        df_meta = pd.read_csv(file_path, sep=sep, encoding=detected_enc)

    df_meta.columns = [str(c).lstrip("\ufeff").strip().lower() for c in df_meta.columns]
    return df_meta


def _normalize_join_series(series):
    """Normalizes join values (trim, lowercase, strip trailing '.0' from numeric IDs)."""
    def _norm(val):
        if pd.isna(val):
            return ""
        s = str(val).strip()
        if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
            s = s[:-2]
        return s.lower()

    return series.apply(_norm)


def merge_corpus_metadata(
    corpus_df,
    metadata_file,
    corpus_join_col,
    metadata_join_col,
    overwrite_existing=True,
):
    """
    Left-joins an external metadata CSV/TSV/Excel table onto `corpus_df` using
    `corpus_join_col` (in corpus_df) and `metadata_join_col` (in metadata_file).

    - Preserves all corpus rows (never drops or duplicates documents).
    - Protects core corpus columns (`lexiscape_id`, `text`) from accidental overwrite.
    - Reports exact match coverage and newly added columns.
    """
    if corpus_df is None or corpus_df.empty:
        raise ValueError("Parsed corpus DataFrame is empty; run Step 1 (Load Corpus) first.")

    df_corpus = corpus_df.copy()
    df_corpus.columns = [str(c).lstrip("\ufeff").strip().lower() for c in df_corpus.columns]
    df_meta = _read_metadata_table(metadata_file)

    c_col = str(corpus_join_col or "").strip().lower()
    m_col = str(metadata_join_col or "").strip().lower()

    if c_col not in df_corpus.columns:
        raise ValueError(
            f"Corpus join column '{corpus_join_col}' not found in parsed corpus. "
            f"Available columns: {list(df_corpus.columns)}"
        )
    if m_col not in df_meta.columns:
        raise ValueError(
            f"Metadata join column '{metadata_join_col}' not found in '{metadata_file}'. "
            f"Available columns: {list(df_meta.columns)}"
        )

    df_corpus["__meta_join_key__"] = _normalize_join_series(df_corpus[c_col])
    df_meta["__meta_join_key__"] = _normalize_join_series(df_meta[m_col])

    # Guard against duplicate keys in metadata file so corpus rows are never multiplied
    non_empty_meta = df_meta[df_meta["__meta_join_key__"] != ""].copy()
    dup_count = int(non_empty_meta.duplicated(subset=["__meta_join_key__"]).sum())
    if dup_count > 0:
        print(
            f"⚠️ Metadata file contains {dup_count} duplicate key(s) in '{m_col}'; "
            "keeping first occurrence per key to preserve document counts."
        )
        non_empty_meta = non_empty_meta.drop_duplicates(subset=["__meta_join_key__"], keep="first")

    protected_cols = {"lexiscape_id", "text", "__meta_join_key__", c_col}
    meta_value_cols = [c for c in non_empty_meta.columns if c not in protected_cols and c != m_col]

    if not meta_value_cols:
        print("ℹ️ No additional metadata columns to append beyond the join key.")
        return df_corpus.drop(columns=["__meta_join_key__"]), []

    # Handle existing columns cleanly (idempotent re-merge)
    cols_to_drop_before = [c for c in meta_value_cols if c in df_corpus.columns and overwrite_existing]
    if cols_to_drop_before:
        df_corpus = df_corpus.drop(columns=cols_to_drop_before)
    cols_to_attach = [c for c in meta_value_cols if c not in df_corpus.columns]

    meta_subset = non_empty_meta[["__meta_join_key__"] + cols_to_attach].copy()
    matched_keys = set(meta_subset["__meta_join_key__"])
    matched_mask = df_corpus["__meta_join_key__"].isin(matched_keys)
    matched_count = int(matched_mask.sum())
    total_count = len(df_corpus)

    enriched = pd.merge(df_corpus, meta_subset, on="__meta_join_key__", how="left")
    enriched = enriched.drop(columns=["__meta_join_key__"])

    print(
        f"✅ Metadata merged from '{metadata_file}' ({c_col} ↔ {m_col}): "
        f"{matched_count}/{total_count} documents matched | Added/updated columns: {cols_to_attach}"
    )
    if matched_count < total_count:
        unmatched_examples = df_corpus.loc[~matched_mask, c_col].astype(str).head(5).tolist()
        print(
            f"⚠️ {total_count - matched_count} corpus document(s) had no metadata match "
            f"(examples: {unmatched_examples})."
        )

    return enriched, cols_to_attach
