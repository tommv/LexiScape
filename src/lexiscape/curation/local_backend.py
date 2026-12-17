"""Local curation backend using Excel-ready ';'-delimited CSVs and optional formatted .xlsx.

Designed as the drop-in local replacement for Google Sheets:
- Primary format: UTF-8-BOM CSV with ';' delimiter (opens cleanly in Excel across locales).
- Optional companion workbook: LexiScape_<project>.xlsx with multi-tab formatting,
  frozen headers, auto-filters, pastel modularity color-coding, and shaded merge columns.
- Smart read: auto-detects delimiter/encoding and picks whichever of .csv or .xlsx was
  modified most recently (when source_preference='auto').
- Safe re-export: preserves prior manual curations and saves timestamped .bak backups.
"""

import csv
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from lexiscape.curation.logic import (
    apply_lexical_curation_rules,
    apply_semantic_cluster_merges,
    col_to_letter,
    extract_cluster_modularity_table,
    is_cluster_column,
    prepare_lexical_curation_df,
    preserve_lexical_curation_edits,
    preserve_semantic_cluster_edits,
    sort_clusters_for_curation,
)

# Exact hex equivalents of Google Sheets header & pastel modularity palette
_HEADER_BG_HEX = "1C5491"
_HEADER_FG_HEX = "FFFFFF"
_TARGET_MERGE_BG_HEX = "F2F2F2"
_MODULARITY_PALETTE_HEX = [
    "EDF5FF",  # Soft Blue
    "EBFAEB",  # Soft Green
    "FFF2E6",  # Soft Peach
    "F5EBFA",  # Soft Lavender
    "FFFAE0",  # Soft Yellow
    "E6FAFA",  # Soft Cyan
    "FAE6F2",  # Soft Rose
]


def _sanitize_name(project_name):
    cleaned = re.sub(r"\W+", "_", (project_name or "My_LexiScape_Project").strip()).strip("_")
    return cleaned or "My_LexiScape_Project"


def _resolve_project_dir(project_name, project_dir=None, projects_root="projects"):
    if project_dir is not None:
        p = Path(project_dir)
    else:
        p = Path(projects_root) / _sanitize_name(project_name)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _backup_if_exists(file_path, backups_dir):
    path = Path(file_path)
    if not path.exists():
        return None
    backups_dir = Path(backups_dir)
    backups_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backups_dir / f"{path.stem}_{stamp}{path.suffix}.bak"
    shutil.copy2(path, backup_path)
    return backup_path


def _sniff_csv_delimiter(file_path, default_sep=";"):
    """Sniffs whether a CSV uses ';', ',', or '\\t' (handles Excel locale re-saves)."""
    sample = ""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with open(file_path, "r", encoding=enc, errors="strict") as f:
                sample = f.read(8192)
            break
        except UnicodeDecodeError:
            continue
    if not sample:
        return default_sep

    first_line = sample.splitlines()[0] if sample.splitlines() else sample
    counts = {sep: first_line.count(sep) for sep in (";", ",", "\t")}
    best_sep = max(counts, key=counts.get)
    if counts[best_sep] > 0:
        return best_sep

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=";,\t")
        return dialect.delimiter
    except Exception:
        return default_sep


def read_csv_smart(file_path, default_sep=";"):
    """Reads an Excel-edited CSV safely across encodings and delimiters."""
    path = Path(file_path)
    sep = _sniff_csv_delimiter(path, default_sep=default_sep)
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, sep=sep, encoding=enc, dtype=str, keep_default_na=False)
        except UnicodeDecodeError as err:
            last_err = err
    raise last_err or ValueError(f"Could not decode CSV file: {path}")


def write_csv_excel(df, file_path, sep=";"):
    """Writes a UTF-8-BOM CSV with ';' delimiter for clean Excel opening."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.fillna("").to_csv(path, sep=sep, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    return path


def _read_xlsx_sheet(xlsx_path, sheet_name):
    path = Path(xlsx_path)
    if not path.exists():
        return None
    try:
        xl = pd.ExcelFile(path, engine="openpyxl")
        if sheet_name not in xl.sheet_names:
            return None
        return pd.read_excel(xl, sheet_name=sheet_name, dtype=str, keep_default_na=False)
    except Exception as exc:
        print(f"⚠️ Could not read sheet '{sheet_name}' from '{path}': {exc}")
        return None


def _write_formatted_xlsx_sheet(xlsx_path, sheet_name, df, color_modularity=False):
    """
    Writes a styled Excel worksheet mirroring Google Sheets formatting:
    dark-blue bold white header, frozen row 1, auto-filter, column sizing,
    optional pastel Modularity_L* color-coding, and shaded Target Merge column.
    """
    try:
        import openpyxl
        from openpyxl.styles import Alignment, Font, PatternFill
    except ImportError:
        print("⚠️ 'openpyxl' is not installed; skipping optional .xlsx export (CSV was saved). Install with: pip install openpyxl")
        return None

    path = Path(xlsx_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        wb = openpyxl.load_workbook(path)
        if sheet_name in wb.sheetnames:
            del wb[sheet_name]
        ws = wb.create_sheet(title=sheet_name)
        # Remove default empty Sheet if other LexiScape tabs exist
        for ghost in ("Sheet", "Sheet1", "Página1"):
            if ghost in wb.sheetnames and len(wb.sheetnames) > 1:
                ghost_ws = wb[ghost]
                if ghost_ws.max_row <= 1 and ghost_ws.max_column <= 1 and ghost_ws["A1"].value is None:
                    del wb[ghost]
    else:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = sheet_name

    # Write headers & values
    export_df = df.fillna("")
    headers = list(export_df.columns)
    ws.append(headers)
    for row in export_df.itertuples(index=False, name=None):
        cleaned_row = []
        for val in row:
            if isinstance(val, (int, float)) and not pd.isna(val):
                cleaned_row.append(val)
            else:
                # Preserve numeric values where sensible for Excel sorting/filtering
                s = str(val)
                cleaned_row.append(s)
        ws.append(cleaned_row)

    # Header styling & frozen top row
    header_fill = PatternFill(start_color=_HEADER_BG_HEX, end_color=_HEADER_BG_HEX, fill_type="solid")
    header_font = Font(bold=True, color=_HEADER_FG_HEX)
    header_align = Alignment(horizontal="center", vertical="center")

    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = header_align

    ws.freeze_panes = "A2"
    last_col_letter = col_to_letter(len(headers))
    ws.auto_filter.ref = f"A1:{last_col_letter}{max(1, len(export_df) + 1)}"

    # Optional Cluster/Modularity color-coding + shaded Final Merge column
    if color_modularity:
        neutral_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
        for col_idx, col_name in enumerate(headers, start=1):
            if is_cluster_column(col_name):
                values = export_df[col_name].tolist()
                colorable_groups = sorted(
                    {
                        v
                        for v in values
                        if str(v).strip().lower() not in ("", "singleton", "-1: outlier")
                    },
                    key=lambda x: str(x),
                )
                group_fills = {
                    grp: PatternFill(
                        start_color=_MODULARITY_PALETTE_HEX[i % len(_MODULARITY_PALETTE_HEX)],
                        end_color=_MODULARITY_PALETTE_HEX[i % len(_MODULARITY_PALETTE_HEX)],
                        fill_type="solid",
                    )
                    for i, grp in enumerate(colorable_groups)
                }
                for row_idx, val in enumerate(values, start=2):
                    ws.cell(row=row_idx, column=col_idx).fill = group_fills.get(val, neutral_fill)

        if "Target Canonical Form (Final Merge)" in headers:
            tgt_col_idx = headers.index("Target Canonical Form (Final Merge)") + 1
            tgt_fill = PatternFill(
                start_color=_TARGET_MERGE_BG_HEX,
                end_color=_TARGET_MERGE_BG_HEX,
                fill_type="solid",
            )
            for row_idx in range(2, len(export_df) + 2):
                ws.cell(row=row_idx, column=tgt_col_idx).fill = tgt_fill

    # Auto-fit column widths (capped for readability)
    for col_idx, col_name in enumerate(headers, start=1):
        col_letter = col_to_letter(col_idx)
        max_len = len(str(col_name))
        for val in export_df[col_name].head(200):
            max_len = max(max_len, len(str(val)))
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 48)

    wb.save(path)
    return path


def _count_curation_edits(df, sheet_name):
    """
    Counts how many rows contain actual user curation entries in a table so auto-selection
    always prefers an edited CSV or XLSX over an untouched companion file (even if timestamps
    drift during export, copying, Drive sync, or opening/closing without editing).
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return 0

    col_lookup = {str(c).strip().lower(): c for c in df.columns}
    target_keys = (
        ("keep? (y)", "keep?", "keep", "merge into (target)", "merge into")
        if "lexical" in str(sheet_name).lower()
        else ("target canonical form (final merge)", "target canonical form")
    )
    cols_to_check = []
    for k in target_keys:
        if k in col_lookup and col_lookup[k] not in cols_to_check:
            cols_to_check.append(col_lookup[k])
    if not cols_to_check:
        return 0

    edited_mask = pd.Series(False, index=df.index)
    for col in cols_to_check:
        vals = df[col].fillna("").astype(str).str.strip()
        edited_mask = edited_mask | ((vals != "") & (~vals.str.lower().isin(["nan", "none"])))
    return int(edited_mask.sum())


def _select_existing_table(csv_path, xlsx_path, sheet_name, source_preference="auto", default_sep=";"):
    """
    Loads an existing curation table from .csv or .xlsx according to source_preference:
    - 'csv': prefer CSV, fallback to XLSX
    - 'xlsx': prefer XLSX, fallback to CSV
    - 'auto':
        1. If only one file contains user curation edits, ALWAYS prefer that edited file
           (prevents an untouched file with a slightly newer export/sync timestamp from masking edits).
        2. If both contain edits (or neither does), pick whichever file was modified most recently.
    """
    csv_exists = Path(csv_path).exists()
    xlsx_df = _read_xlsx_sheet(xlsx_path, sheet_name) if Path(xlsx_path).exists() else None
    xlsx_exists = xlsx_df is not None

    if not csv_exists and not xlsx_exists:
        return None, None

    pref = (source_preference or "auto").strip().lower()
    if pref == "csv" and csv_exists:
        return read_csv_smart(csv_path, default_sep=default_sep), str(csv_path)
    if pref == "xlsx" and xlsx_exists:
        return xlsx_df, f"{xlsx_path} [{sheet_name}]"

    if csv_exists and xlsx_exists:
        try:
            csv_df = read_csv_smart(csv_path, default_sep=default_sep)
        except Exception:
            return xlsx_df, f"{xlsx_path} [{sheet_name}]"

        csv_edits = _count_curation_edits(csv_df, sheet_name)
        xlsx_edits = _count_curation_edits(xlsx_df, sheet_name)

        if csv_edits > 0 and xlsx_edits == 0:
            return csv_df, str(csv_path)
        if xlsx_edits > 0 and csv_edits == 0:
            return xlsx_df, f"{xlsx_path} [{sheet_name}]"

        csv_mtime = os.path.getmtime(csv_path)
        xlsx_mtime = os.path.getmtime(xlsx_path)
        if xlsx_mtime > csv_mtime:
            return xlsx_df, f"{xlsx_path} [{sheet_name}]"
        return csv_df, str(csv_path)

    if csv_exists:
        return read_csv_smart(csv_path, default_sep=default_sep), str(csv_path)
    return xlsx_df, f"{xlsx_path} [{sheet_name}]"


class LocalCsvExcelBackend:
    """Local curation backend using ';'-delimited CSVs and optional styled .xlsx."""

    def __init__(
        self,
        projects_root="projects",
        csv_delimiter=";",
        export_xlsx=True,
        source_preference="auto",
        create_backups=True,
    ):
        self.projects_root = projects_root
        self.csv_delimiter = csv_delimiter
        self.export_xlsx = export_xlsx
        self.source_preference = source_preference
        self.create_backups = create_backups

    def _files(self, project_name, project_dir=None):
        pdir = _resolve_project_dir(project_name, project_dir=project_dir, projects_root=self.projects_root)
        safe = _sanitize_name(project_name)
        return {
            "project_dir": pdir,
            "backups_dir": pdir / "backups",
            "lexical_csv": pdir / "01_Lexical_Curation.csv",
            "clusters_csv": pdir / "02_Semantic_Clusters.csv",
            "xlsx": pdir / f"LexiScape_{safe}.xlsx",
        }

    def export_lexical_curation(self, df_terms, project_name, project_dir=None, export_xlsx=None, **_):
        files = self._files(project_name, project_dir=project_dir)
        use_xlsx = self.export_xlsx if export_xlsx is None else export_xlsx

        export_df = prepare_lexical_curation_df(df_terms)

        # Preserve prior manual edits if an earlier curation file exists
        existing_df, existing_src = _select_existing_table(
            files["lexical_csv"],
            files["xlsx"],
            "01_Lexical_Curation",
            source_preference=self.source_preference,
            default_sep=self.csv_delimiter,
        )
        if existing_df is not None:
            export_df, restored = preserve_lexical_curation_edits(export_df, existing_df)
            if restored > 0:
                print(f"♻️ Preserved {restored} prior lexical curation entries from '{existing_src}'.")

        if self.create_backups:
            _backup_if_exists(files["lexical_csv"], files["backups_dir"])
            if use_xlsx:
                _backup_if_exists(files["xlsx"], files["backups_dir"])

        write_csv_excel(export_df, files["lexical_csv"], sep=self.csv_delimiter)
        print(f"✅ Exported lexical curation CSV (sep='{self.csv_delimiter}', UTF-8 BOM): {files['lexical_csv']}")

        if use_xlsx:
            xlsx_out = _write_formatted_xlsx_sheet(
                files["xlsx"], "01_Lexical_Curation", export_df, color_modularity=False
            )
            if xlsx_out:
                print(f"📊 Exported formatted Excel sheet '01_Lexical_Curation': {xlsx_out}")

        return str(files["lexical_csv"])

    def load_lexical_curation(self, project_name, project_dir=None, **_):
        files = self._files(project_name, project_dir=project_dir)
        df_raw, src = _select_existing_table(
            files["lexical_csv"],
            files["xlsx"],
            "01_Lexical_Curation",
            source_preference=self.source_preference,
            default_sep=self.csv_delimiter,
        )
        if df_raw is None or df_raw.empty:
            return None

        df_curated = apply_lexical_curation_rules(df_raw)
        if not df_curated.empty:
            print(f"✅ Loaded {len(df_curated)} curated terms from local file: {src}")
        return df_curated

    def export_semantic_clusters(self, df_clusters, project_name, project_dir=None, export_xlsx=None, **_):
        files = self._files(project_name, project_dir=project_dir)
        use_xlsx = self.export_xlsx if export_xlsx is None else export_xlsx

        export_df = sort_clusters_for_curation(df_clusters)

        existing_df, existing_src = _select_existing_table(
            files["clusters_csv"],
            files["xlsx"],
            "02_Semantic_Clusters",
            source_preference=self.source_preference,
            default_sep=self.csv_delimiter,
        )
        if existing_df is not None:
            export_df, restored = preserve_semantic_cluster_edits(export_df, existing_df)
            if restored > 0:
                print(f"♻️ Preserved {restored} prior semantic merge entries from '{existing_src}'.")

        if self.create_backups:
            _backup_if_exists(files["clusters_csv"], files["backups_dir"])
            if use_xlsx:
                _backup_if_exists(files["xlsx"], files["backups_dir"])

        write_csv_excel(export_df, files["clusters_csv"], sep=self.csv_delimiter)
        print(f"✅ Exported semantic clusters CSV (sorted by cluster, sep='{self.csv_delimiter}'): {files['clusters_csv']}")

        if use_xlsx:
            # Keep 01_Lexical_Curation tab in sync whenever 01_Lexical_Curation.csv is the active edited source
            try:
                active_lex_df, active_lex_src = _select_existing_table(
                    files["lexical_csv"],
                    files["xlsx"],
                    "01_Lexical_Curation",
                    source_preference=self.source_preference,
                    default_sep=self.csv_delimiter,
                )
                if active_lex_df is not None and not active_lex_df.empty and active_lex_src == str(files["lexical_csv"]):
                    _write_formatted_xlsx_sheet(
                        files["xlsx"], "01_Lexical_Curation", active_lex_df, color_modularity=False
                    )
            except Exception:
                pass
            xlsx_out = _write_formatted_xlsx_sheet(
                files["xlsx"], "02_Semantic_Clusters", export_df, color_modularity=True
            )
            if xlsx_out:
                print(f"🎨 Exported color-coded Excel sheet '02_Semantic_Clusters': {xlsx_out}")

        return str(files["clusters_csv"])

    def load_consolidated_terms(self, project_name, project_dir=None, **_):
        files = self._files(project_name, project_dir=project_dir)
        df_lex_raw, lex_src = _select_existing_table(
            files["lexical_csv"],
            files["xlsx"],
            "01_Lexical_Curation",
            source_preference=self.source_preference,
            default_sep=self.csv_delimiter,
        )
        if df_lex_raw is None or df_lex_raw.empty:
            return None

        print(f"📋 Loaded {len(df_lex_raw)} terms from local curation source: {lex_src}")
        df_lexical = apply_lexical_curation_rules(df_lex_raw)
        print(f"✅ Applied lexical curation: {len(df_lexical)} active terms retained.")

        df_clusters, cl_src = _select_existing_table(
            files["clusters_csv"],
            files["xlsx"],
            "02_Semantic_Clusters",
            source_preference=self.source_preference,
            default_sep=self.csv_delimiter,
        )
        if df_clusters is not None and not df_clusters.empty:
            print(f"🧩 Loaded {len(df_clusters)} semantic clusters from: {cl_src}")
            df_lexical = apply_semantic_cluster_merges(df_lexical, df_clusters)
            print("✅ Processed curated semantic merges from Step 4 ('02_Semantic_Clusters').")
        else:
            print("ℹ️ No local '02_Semantic_Clusters' file found. Proceeding with base lexical curation only.")

        return df_lexical

    def load_semantic_clusters_for_network(self, project_name, project_dir=None, fallback_tsv=None, **_):
        files = self._files(project_name, project_dir=project_dir)
        df_clusters, src = _select_existing_table(
            files["clusters_csv"],
            files["xlsx"],
            "02_Semantic_Clusters",
            source_preference=self.source_preference,
            default_sep=self.csv_delimiter,
        )
        if df_clusters is not None and not df_clusters.empty:
            print(f"🧩 Loaded semantic clusters from local file: {src}")
            return extract_cluster_modularity_table(df_clusters)

        candidates = []
        if fallback_tsv:
            candidates.append(Path(fallback_tsv))
        safe = _sanitize_name(project_name)
        candidates.extend([
            files["project_dir"] / "checkpoints" / f"{safe}_semantic_clusters_checkpoint.tsv",
            Path(f"{safe}_semantic_clusters_checkpoint.tsv"),
            Path("semantic_clusters_checkpoint.tsv"),
        ])
        for cand in candidates:
            if cand.exists():
                try:
                    df_fb = pd.read_csv(cand, sep="\t")
                    print(f"📂 Loaded semantic clusters from local checkpoint: {cand}")
                    return extract_cluster_modularity_table(df_fb)
                except Exception:
                    pass
        return None


# ==============================================================================
# UNIFIED MODULE-LEVEL ADAPTERS (used directly in compiled JupyterLab notebooks)
# ==============================================================================
_DEFAULT_LOCAL_BACKEND = LocalCsvExcelBackend()


def _resolve_active_project_dir(project_dir=None):
    """Uses explicit project_dir, or active notebook LS_exports/ folder if configured."""
    if project_dir is not None:
        return project_dir
    active_dir = globals().get("lexiscape_exports_dir")
    if active_dir and str(active_dir).strip():
        return str(active_dir).strip()
    return None


def export_lexical_curation(df_terms, project_name, project_dir=None, export_xlsx=True, **kwargs):
    return _DEFAULT_LOCAL_BACKEND.export_lexical_curation(
        df_terms,
        project_name=project_name,
        project_dir=_resolve_active_project_dir(project_dir),
        export_xlsx=export_xlsx,
        **kwargs,
    )


def load_lexical_curation(project_name, project_dir=None, **kwargs):
    return _DEFAULT_LOCAL_BACKEND.load_lexical_curation(
        project_name=project_name,
        project_dir=_resolve_active_project_dir(project_dir),
        **kwargs,
    )


def export_semantic_clusters(df_clusters, project_name, project_dir=None, export_xlsx=True, **kwargs):
    return _DEFAULT_LOCAL_BACKEND.export_semantic_clusters(
        df_clusters,
        project_name=project_name,
        project_dir=_resolve_active_project_dir(project_dir),
        export_xlsx=export_xlsx,
        **kwargs,
    )


def load_consolidated_terms(project_name, project_dir=None, **kwargs):
    return _DEFAULT_LOCAL_BACKEND.load_consolidated_terms(
        project_name=project_name,
        project_dir=_resolve_active_project_dir(project_dir),
        **kwargs,
    )


def load_semantic_clusters_for_network(project_name, project_dir=None, fallback_tsv=None, **kwargs):
    return _DEFAULT_LOCAL_BACKEND.load_semantic_clusters_for_network(
        project_name=project_name,
        project_dir=_resolve_active_project_dir(project_dir),
        fallback_tsv=fallback_tsv,
        **kwargs,
    )
