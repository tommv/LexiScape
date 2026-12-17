"""Shared pure-Python curation, merging, and table-formatting logic.

Used identically by both LocalCsvExcelBackend (local CLI / JupyterLab)
and ColabSheetsBackend (Google Colab) to guarantee reproducible results.
"""

import re
import pandas as pd


def col_to_letter(col_idx):
    """Converts a 1-based column index to an Excel/Sheets column letter."""
    letters = ""
    while col_idx > 0:
        col_idx, remainder = divmod(col_idx - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def _merge_forms_strings(forms_a, forms_b):
    """Combines two '|&|'-delimited form strings without empty or duplicate entries."""
    combined = f"{forms_a or ''}|&|{forms_b or ''}"
    items = []
    seen = set()
    for part in combined.split("|&|"):
        clean = part.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            items.append(clean)
    return "|&|".join(items)


def _extract_surface_variants(forms_str, fallback_term):
    """
    Extracts clean surface variants from a '|&|'-separated string such as
    'política pública (12)|&|políticas públicas (4)' -> ['política pública', 'políticas públicas'].
    """
    variants = []
    seen = set()
    if fallback_term:
        clean_fb = str(fallback_term).strip()
        if clean_fb:
            variants.append(clean_fb)
            seen.add(clean_fb.lower())

    if forms_str and str(forms_str).strip() and str(forms_str).lower() != "nan":
        for raw_item in str(forms_str).split("|&|"):
            item = re.sub(r"\s*\(\d+\)\s*$", "", raw_item.strip()).strip()
            if item and item.lower() not in seen:
                seen.add(item.lower())
                variants.append(item)
    return variants


def prepare_lexical_curation_df(df_terms):
    """Prepares extracted terms with curation columns ordered for human review."""
    export_df = df_terms.copy()
    if "Keep? (y)" not in export_df.columns:
        export_df["Keep? (y)"] = ""
    if "Merge Into (Target)" not in export_df.columns:
        export_df["Merge Into (Target)"] = ""

    priority_cols = [
        c
        for c in ["Rank", "Main form", "Frequency", "Keep? (y)", "Merge Into (Target)", "Forms"]
        if c in export_df.columns
    ]
    other_cols = [c for c in export_df.columns if c not in priority_cols]
    return export_df[priority_cols + other_cols]


def preserve_lexical_curation_edits(export_df, existing_df):
    """Carries over prior manual 'Keep? (y)' and 'Merge Into (Target)' entries by Main form."""
    if existing_df is None or existing_df.empty:
        return export_df, 0
    if "Main form" not in existing_df.columns or "Main form" not in export_df.columns:
        return export_df, 0

    saved_keep = {}
    saved_merge = {}
    has_keep = "Keep? (y)" in existing_df.columns
    has_merge = "Merge Into (Target)" in existing_df.columns

    for _, row in existing_df.iterrows():
        key = str(row["Main form"]).strip().lower()
        if not key or key == "nan":
            continue
        if has_keep:
            val = str(row["Keep? (y)"]).strip()
            if val and val.lower() != "nan":
                saved_keep[key] = val
        if has_merge:
            val = str(row["Merge Into (Target)"]).strip()
            if val and val.lower() != "nan":
                saved_merge[key] = val

    restored = 0
    result_df = export_df.copy()
    for idx_row, row in result_df.iterrows():
        key = str(row["Main form"]).strip().lower()
        changed = False
        if "Keep? (y)" in result_df.columns and key in saved_keep:
            curr = str(row["Keep? (y)"]).strip()
            if not curr or curr.lower() == "nan":
                result_df.at[idx_row, "Keep? (y)"] = saved_keep[key]
                changed = True
        if "Merge Into (Target)" in result_df.columns and key in saved_merge:
            curr = str(row["Merge Into (Target)"]).strip()
            if not curr or curr.lower() == "nan":
                result_df.at[idx_row, "Merge Into (Target)"] = saved_merge[key]
                changed = True
        if changed:
            restored += 1

    return result_df, restored


def preserve_semantic_cluster_edits(export_df, existing_df):
    """Carries over prior manual 'Target Canonical Form (Final Merge)' entries by Main form."""
    if existing_df is None or existing_df.empty:
        return export_df, 0
    if (
        "Main form" not in existing_df.columns
        or "Target Canonical Form (Final Merge)" not in existing_df.columns
        or "Target Canonical Form (Final Merge)" not in export_df.columns
    ):
        return export_df, 0

    saved_merges = {}
    for _, r in existing_df.iterrows():
        k = str(r["Main form"]).strip().lower()
        v = str(r["Target Canonical Form (Final Merge)"]).strip()
        if k and v and v.lower() != "nan":
            saved_merges[k] = v

    if not saved_merges:
        return export_df, 0

    result_df = export_df.copy()
    restored_count = 0
    for idx_row, r in result_df.iterrows():
        k = str(r["Main form"]).strip().lower()
        current_val = str(r["Target Canonical Form (Final Merge)"]).strip()
        if (not current_val or current_val.lower() == "nan") and k in saved_merges:
            result_df.at[idx_row, "Target Canonical Form (Final Merge)"] = saved_merges[k]
            restored_count += 1

    return result_df, restored_count


def is_cluster_column(col_name):
    """Returns True for both 3-tier Cluster_L* columns and legacy Modularity_L* columns."""
    name = str(col_name)
    return "Cluster_L" in name or "Modularity" in name


def _cluster_label_sort_key(val):
    """Natural ascending sort key for labeled clusters: numbered IDs (0, 1, ..., 99, 100), then Singleton, then Outlier."""
    s = str(val or "").strip()
    low = s.lower()
    if low == "singleton":
        return (1, 10**9, low)
    if s.startswith("-1:"):
        return (2, 10**9, low)
    m = re.match(r"^(\d+)\s*:", s)
    if m:
        return (0, int(m.group(1)), low)
    return (0, 10**8, low)


def _order_cluster_columns(df):
    """Places 'Target Canonical Form (Final Merge)' directly after 'Main form' when both exist."""
    cols = list(df.columns)
    target_col = "Target Canonical Form (Final Merge)"
    if "Main form" in cols and target_col in cols:
        cols.remove(target_col)
        main_pos = cols.index("Main form")
        cols.insert(main_pos + 1, target_col)
        return df[cols]
    return df


def sort_clusters_for_curation(df_clusters):
    """
    Sorts semantic clusters for clean spreadsheet review:
    - Places 'Target Canonical Form (Final Merge)' directly after 'Main form'.
    - For 3-tier clusters: Cluster_L3_BERTopic (asc) -> Cluster_L2_Louvain (asc) ->
      Cluster_L1_Agglom (asc) -> Frequency (desc), keeping 'Singleton' / '-1: Outlier' last.
    - For legacy Modularity_L* tables: L1 -> L2 -> ... -> Frequency desc.
    """
    if df_clusters is None or df_clusters.empty:
        return df_clusters

    work = _order_cluster_columns(df_clusters.copy())
    if "Frequency" in work.columns:
        work["Frequency"] = pd.to_numeric(work["Frequency"], errors="coerce").fillna(0)

    tier_cols = [
        c
        for c in ("Cluster_L3_BERTopic", "Cluster_L2_Louvain", "Cluster_L1_Agglom")
        if c in work.columns
    ]
    if tier_cols:
        helper_cols = []
        for idx, col in enumerate(tier_cols):
            hcol = f"__sort_tier_{idx}"
            work[hcol] = work[col].fillna("").apply(_cluster_label_sort_key)
            helper_cols.append(hcol)
        sort_cols = helper_cols + (["Frequency"] if "Frequency" in work.columns else [])
        ascending = [True] * len(helper_cols) + ([False] if "Frequency" in work.columns else [])
        work = work.sort_values(by=sort_cols, ascending=ascending).drop(columns=helper_cols).reset_index(drop=True)
        return work

    mod_cols = [c for c in work.columns if is_cluster_column(c)]
    sort_cols = list(mod_cols)
    ascending = [True] * len(mod_cols)
    if "Frequency" in work.columns:
        sort_cols.append("Frequency")
        ascending.append(False)

    if not sort_cols:
        return work

    for mcol in mod_cols:
        num = pd.to_numeric(work[mcol], errors="coerce")
        if num.notna().all():
            work[mcol] = num.astype(int)

    return work.sort_values(by=sort_cols, ascending=ascending).reset_index(drop=True)


def apply_lexical_curation_rules(df_lexical):
    """
    Applies 'Keep? (y)' filtering and 'Merge Into (Target)' consolidation
    from 01_Lexical_Curation (whether loaded from Google Sheets or local CSV/Excel).
    """
    if df_lexical is None or df_lexical.empty:
        return pd.DataFrame() if df_lexical is None else df_lexical.copy()

    df = df_lexical.copy()
    if "Frequency" in df.columns:
        df["Frequency"] = pd.to_numeric(df["Frequency"], errors="coerce").fillna(0)
    main_col = "Main form" if "Main form" in df.columns else df.columns[0]
    f_col = "Forms" if "Forms" in df.columns else ("forms" if "forms" in df.columns else None)

    if "Keep? (y)" not in df.columns:
        return df

    has_merge_col = "Merge Into (Target)" in df.columns
    keep_series = df["Keep? (y)"].fillna("").astype(str).str.strip().str.lower()
    mask_keep = keep_series == "y"
    if has_merge_col:
        merge_series = df["Merge Into (Target)"].fillna("").astype(str).str.strip()
        mask_merge = (merge_series != "") & (merge_series.str.lower() != "nan")
    else:
        mask_merge = pd.Series(False, index=df.index)

    # Filter retained/merged rows BEFORE iterating over merges to prevent IndexError
    df = df[mask_keep | mask_merge].reset_index(drop=True)

    if "Frequency" in df.columns:
        df["Frequency"] = pd.to_numeric(df["Frequency"], errors="coerce").fillna(0)

    if has_merge_col and not df.empty:
        # O(N + M) dictionary-indexed merge pass (avoids O(M * N) repeated DataFrame copies)
        records = df.to_dict(orient="records")
        key_to_pos = {}
        for pos, rec in enumerate(records):
            k = str(rec.get(main_col, "") or "").strip().lower()
            if k and k not in key_to_pos:
                key_to_pos[k] = pos

        dropped = set()
        merge_pairs = []
        for rec in records:
            src_k = str(rec.get(main_col, "") or "").strip().lower()
            tgt_raw = str(rec.get("Merge Into (Target)", "") or "").strip()
            tgt_k = tgt_raw.lower()
            if src_k and tgt_k and src_k != tgt_k and tgt_k != "nan":
                merge_pairs.append((src_k, tgt_raw, tgt_k))

        for src_k, tgt_raw, tgt_k in merge_pairs:
            src_pos = key_to_pos.get(src_k)
            if src_pos is None or src_pos in dropped:
                continue
            tgt_pos = key_to_pos.get(tgt_k)
            if tgt_pos is not None and tgt_pos not in dropped:
                if src_pos == tgt_pos:
                    continue
                if "Frequency" in df.columns:
                    sf = pd.to_numeric(records[src_pos].get("Frequency"), errors="coerce")
                    tf = pd.to_numeric(records[tgt_pos].get("Frequency"), errors="coerce")
                    records[tgt_pos]["Frequency"] = (0 if pd.isna(tf) else tf) + (0 if pd.isna(sf) else sf)
                if f_col:
                    records[tgt_pos][f_col] = _merge_forms_strings(
                        records[tgt_pos].get(f_col, ""),
                        records[src_pos].get(f_col, ""),
                    )
                dropped.add(src_pos)
                key_to_pos.pop(src_k, None)
            else:
                # Target does not exist yet: promote the first matching row to the new canonical term
                records[src_pos][main_col] = tgt_raw
                records[src_pos]["Merge Into (Target)"] = ""
                if f_col:
                    records[src_pos][f_col] = _merge_forms_strings(tgt_raw, records[src_pos].get(f_col, ""))
                key_to_pos.pop(src_k, None)
                key_to_pos[tgt_k] = src_pos

        kept_records = [rec for pos, rec in enumerate(records) if pos not in dropped]
        df = pd.DataFrame(kept_records, columns=df.columns).reset_index(drop=True)

    return df


def apply_semantic_cluster_merges(df_lexical, df_clusters):
    """
    Applies 'Target Canonical Form (Final Merge)' entries from 02_Semantic_Clusters
    onto a curated lexical terms DataFrame.
    """
    if df_lexical is None or df_lexical.empty:
        return df_lexical
    if df_clusters is None or df_clusters.empty:
        return df_lexical.copy()
    if "Target Canonical Form (Final Merge)" not in df_clusters.columns:
        return df_lexical.copy()

    df = df_lexical.copy()
    if "Frequency" in df.columns:
        df["Frequency"] = pd.to_numeric(df["Frequency"], errors="coerce").fillna(0)
    main_col = "Main form" if "Main form" in df.columns else df.columns[0]
    cluster_main_col = "Main form" if "Main form" in df_clusters.columns else df_clusters.columns[0]
    f_col = "Forms" if "Forms" in df.columns else ("forms" if "forms" in df.columns else None)

    target_col = df_clusters["Target Canonical Form (Final Merge)"].fillna("").astype(str).str.strip()
    cluster_merges = df_clusters[(target_col != "") & (target_col.str.lower() != "nan")]
    if cluster_merges.empty:
        return df

    records = df.to_dict(orient="records")
    key_to_pos = {}
    for pos, rec in enumerate(records):
        k = str(rec.get(main_col, "") or "").strip().lower()
        if k and k not in key_to_pos:
            key_to_pos[k] = pos

    dropped = set()
    for src_val, tgt_val in zip(
        cluster_merges[cluster_main_col], cluster_merges["Target Canonical Form (Final Merge)"]
    ):
        src_k = str(src_val or "").strip().lower()
        tgt_raw = str(tgt_val or "").strip()
        tgt_k = tgt_raw.lower()
        if not src_k or not tgt_k or src_k == tgt_k or tgt_k == "nan":
            continue

        src_pos = key_to_pos.get(src_k)
        if src_pos is None or src_pos in dropped:
            continue
        tgt_pos = key_to_pos.get(tgt_k)
        if tgt_pos is not None and tgt_pos not in dropped:
            if src_pos == tgt_pos:
                continue
            if "Frequency" in df.columns:
                sf = pd.to_numeric(records[src_pos].get("Frequency"), errors="coerce")
                tf = pd.to_numeric(records[tgt_pos].get("Frequency"), errors="coerce")
                records[tgt_pos]["Frequency"] = (0 if pd.isna(tf) else tf) + (0 if pd.isna(sf) else sf)
            if f_col:
                records[tgt_pos][f_col] = _merge_forms_strings(
                    records[tgt_pos].get(f_col, ""),
                    records[src_pos].get(f_col, ""),
                )
            dropped.add(src_pos)
            key_to_pos.pop(src_k, None)
        else:
            records[src_pos][main_col] = tgt_raw
            if f_col:
                records[src_pos][f_col] = _merge_forms_strings(tgt_raw, records[src_pos].get(f_col, ""))
            key_to_pos.pop(src_k, None)
            key_to_pos[tgt_k] = src_pos

    kept_records = [rec for pos, rec in enumerate(records) if pos not in dropped]
    return pd.DataFrame(kept_records, columns=df.columns).reset_index(drop=True)


def extract_cluster_modularity_table(df_clusters):
    """
    Applies final merges to a semantic clusters DataFrame and returns a clean
    [join_key, Cluster_L...] table ready to join onto network Term nodes.
    """
    if df_clusters is None or df_clusters.empty:
        return None

    df = df_clusters.copy()
    main_col = "Main form" if "Main form" in df.columns else df.columns[0]

    if "Target Canonical Form (Final Merge)" in df.columns:
        records = df.to_dict(orient="records")
        key_to_pos = {}
        for pos, rec in enumerate(records):
            k = str(rec.get(main_col, "") or "").strip().lower()
            if k and k not in key_to_pos:
                key_to_pos[k] = pos

        dropped = set()
        merge_pairs = []
        for rec in records:
            src_k = str(rec.get(main_col, "") or "").strip().lower()
            tgt_raw = str(rec.get("Target Canonical Form (Final Merge)", "") or "").strip()
            tgt_k = tgt_raw.lower()
            if src_k and tgt_k and src_k != tgt_k and tgt_k != "nan":
                merge_pairs.append((src_k, tgt_raw, tgt_k))

        for src_k, tgt_raw, tgt_k in merge_pairs:
            src_pos = key_to_pos.get(src_k)
            if src_pos is None or src_pos in dropped:
                continue
            tgt_pos = key_to_pos.get(tgt_k)
            if tgt_pos is not None and tgt_pos not in dropped:
                if src_pos != tgt_pos:
                    dropped.add(src_pos)
                    key_to_pos.pop(src_k, None)
            else:
                records[src_pos][main_col] = tgt_raw
                key_to_pos.pop(src_k, None)
                key_to_pos[tgt_k] = src_pos

        kept_records = [rec for pos, rec in enumerate(records) if pos not in dropped]
        df = pd.DataFrame(kept_records, columns=df.columns).reset_index(drop=True)

    df["join_key"] = df[main_col].fillna("").astype(str).str.strip().str.lower()
    cluster_cols = [c for c in df.columns if is_cluster_column(c)]
    if not cluster_cols:
        return None
    keep_cols = ["join_key"] + cluster_cols
    return df[keep_cols].drop_duplicates(subset=["join_key"])
