"""Google Colab + Google Sheets curation backend.

Bundled into self-contained Google Colab notebooks by scripts/build_notebook.py.
Uses the exact same shared consolidation logic as the local CSV/Excel backend.
When a Google Drive folder is connected (either via Step 0 or by loading data from
`/content/drive/MyDrive/...` in Step 1), spreadsheets are created and opened directly
inside `<DriveFolder>/LS_exports/` rather than the root of My Drive.
"""

import logging
import os
import traceback

import pandas as pd

logging.getLogger("google_auth_httplib2").setLevel(logging.ERROR)

from lexiscape.curation.logic import (
    apply_lexical_curation_rules,
    apply_semantic_cluster_merges,
    col_to_letter,
    extract_cluster_modularity_table,
    is_cluster_column,
    prepare_lexical_curation_df,
    preserve_semantic_cluster_edits,
    sort_clusters_for_curation,
)

_COLAB_SHEETS_SCOPES_RESTRICTED = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.file",
]
_COLAB_SHEETS_SCOPES_DRIVE = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]
_CACHED_GSPREAD_CLIENT = None
_CACHED_GSPREAD_CREDS = None
_CACHED_GSPREAD_SCOPE_MODE = None
_CACHED_LS_EXPORTS_FOLDER_IDS = {}


def _get_drive_ls_exports_rel_segments():
    """
    Extracts the Drive folder path segments (relative to My Drive root) for LS_exports/
    whenever the active Colab workspace resides inside Google Drive.
    Returns e.g. ['LexiScape', 'MyProject', 'LS_exports'] or None if not using Drive.
    """
    candidates = [
        globals().get("lexiscape_exports_dir") or "",
        globals().get("lexiscape_drive_rel_path") or "",
        globals().get("lexiscape_drive_dir") or "",
    ]
    raw_rel = ""
    for cand in candidates:
        s = str(cand).strip().replace("\\", "/")
        if not s:
            continue
        for prefix in ("/content/drive/MyDrive/", "/content/drive/My Drive/", "MyDrive/", "My Drive/"):
            if s.startswith(prefix):
                raw_rel = s[len(prefix) :].strip("/")
                break
        if raw_rel:
            break
        if s in ("/content/drive/MyDrive", "/content/drive/My Drive", "MyDrive", "My Drive"):
            raw_rel = "LS_exports"
            break

    if not raw_rel:
        return None

    parts = [p for p in raw_rel.split("/") if p]
    if not parts or parts[-1] != "LS_exports":
        parts.append("LS_exports")
    return parts


def _get_colab_gspread_client(force_reauth=False):
    """Authenticates Google Colab user and returns (gspread_client, creds)."""
    global _CACHED_GSPREAD_CLIENT, _CACHED_GSPREAD_CREDS, _CACHED_GSPREAD_SCOPE_MODE

    needs_drive_folder = _get_drive_ls_exports_rel_segments() is not None
    desired_mode = "drive" if needs_drive_folder else "restricted"
    scopes = _COLAB_SHEETS_SCOPES_DRIVE if needs_drive_folder else _COLAB_SHEETS_SCOPES_RESTRICTED

    if (
        _CACHED_GSPREAD_CLIENT is not None
        and _CACHED_GSPREAD_CREDS is not None
        and _CACHED_GSPREAD_SCOPE_MODE == desired_mode
        and not force_reauth
    ):
        return _CACHED_GSPREAD_CLIENT, _CACHED_GSPREAD_CREDS

    from google.auth import default
    from google.colab import auth
    import gspread

    scope_desc = "Google Drive folder access" if needs_drive_folder else "Restricted scope: drive.file"
    print(f"🔐 Authenticating Google Colab account ({scope_desc})...", flush=True)
    try:
        creds, _ = default(scopes=scopes)
        if creds is None or not getattr(creds, "valid", False):
            auth.authenticate_user()
            creds, _ = default(scopes=scopes)
    except Exception:
        auth.authenticate_user()
        creds, _ = default(scopes=scopes)

    _CACHED_GSPREAD_CLIENT = gspread.authorize(creds)
    _CACHED_GSPREAD_CREDS = creds
    _CACHED_GSPREAD_SCOPE_MODE = desired_mode
    return _CACHED_GSPREAD_CLIENT, _CACHED_GSPREAD_CREDS


def _escape_drive_q(value):
    return str(value).replace("\\", "\\\\").replace("'", "\\'")


def _resolve_colab_ls_exports_folder_id(creds):
    """
    Resolves (creating missing subfolders like LS_exports if needed) the Google Drive
    folder ID for `<DriveFolder>/LS_exports/` using Drive API v3.
    Returns folder_id (str) or None if not using a Drive folder.
    """
    segments = _get_drive_ls_exports_rel_segments()
    if not segments:
        return None

    cache_key = "/".join(segments)
    if cache_key in _CACHED_LS_EXPORTS_FOLDER_IDS:
        return _CACHED_LS_EXPORTS_FOLDER_IDS[cache_key]

    try:
        from googleapiclient.discovery import build

        drive_service = build("drive", "v3", credentials=creds, cache_discovery=False)
        parent_id = "root"
        for seg in segments:
            q = (
                f"name = '{_escape_drive_q(seg)}' "
                f"and '{parent_id}' in parents "
                f"and mimeType = 'application/vnd.google-apps.folder' "
                f"and trashed = false"
            )
            resp = drive_service.files().list(q=q, spaces="drive", fields="files(id, name)", pageSize=5).execute()
            files = resp.get("files", [])
            if files:
                parent_id = files[0]["id"]
            else:
                meta = {
                    "name": seg,
                    "mimeType": "application/vnd.google-apps.folder",
                    "parents": [parent_id],
                }
                created = drive_service.files().create(body=meta, fields="id").execute()
                parent_id = created["id"]

        _CACHED_LS_EXPORTS_FOLDER_IDS[cache_key] = parent_id
        return parent_id
    except Exception as folder_err:
        print(f"⚠️ Could not resolve Drive folder '{cache_key}' ({folder_err}); falling back to Drive root.", flush=True)
        return None


def _open_or_create_spreadsheet(gc, creds, spreadsheet_title, create_if_missing=True):
    """
    Opens (or creates) `spreadsheet_title` directly inside `<DriveFolder>/LS_exports/`
    when Drive is active, avoiding clutter in My Drive root.
    Returns (spreadsheet, created_new_bool, folder_desc).
    """
    import gspread

    segments = _get_drive_ls_exports_rel_segments()
    folder_desc = f"MyDrive/{'/'.join(segments)}" if segments else "My Drive"
    folder_id = _resolve_colab_ls_exports_folder_id(creds)

    if folder_id:
        from googleapiclient.discovery import build

        drive_service = build("drive", "v3", credentials=creds, cache_discovery=False)
        q = (
            f"name = '{_escape_drive_q(spreadsheet_title)}' "
            f"and '{folder_id}' in parents "
            f"and mimeType = 'application/vnd.google-apps.spreadsheet' "
            f"and trashed = false"
        )
        resp = drive_service.files().list(q=q, spaces="drive", fields="files(id, name)", pageSize=5).execute()
        files = resp.get("files", [])
        if files:
            return gc.open_by_key(files[0]["id"]), False, folder_desc

        if not create_if_missing:
            # Fallback to global lookup in case user already has an older sheet in root
            return gc.open(spreadsheet_title), False, "My Drive"

        meta = {
            "name": spreadsheet_title,
            "mimeType": "application/vnd.google-apps.spreadsheet",
            "parents": [folder_id],
        }
        created = drive_service.files().create(body=meta, fields="id").execute()
        return gc.open_by_key(created["id"]), True, folder_desc

    try:
        return gc.open(spreadsheet_title), False, folder_desc
    except gspread.exceptions.SpreadsheetNotFound:
        if not create_if_missing:
            raise
        return gc.create(spreadsheet_title), True, folder_desc


def _cleanup_ghost_sheets(spreadsheet):
    for ghost_name in ("Página1", "Sheet1", "Página 1", "Sheet 1"):
        try:
            ghost_sheet = spreadsheet.worksheet(ghost_name)
            if len(spreadsheet.worksheets()) > 1:
                spreadsheet.del_worksheet(ghost_sheet)
        except Exception:
            pass


def export_terms_to_google_sheets(
    df_terms,
    spreadsheet_title="LexiScape_Lexical_Curation",
    sheet_name="01_Lexical_Curation",
):
    """
    Authenticates with Google Colab and exports the extracted terms dataframe to a
    Google Spreadsheet inside `<DriveFolder>/LS_exports/` (when Drive is connected).
    """
    try:
        import gspread
        from gspread_formatting import (
            CellFormat,
            Color,
            TextFormat,
            format_cell_range,
            set_frozen,
        )

        gc, creds = _get_colab_gspread_client()
        export_df = prepare_lexical_curation_df(df_terms)

        target_rows = len(export_df) + 50
        target_cols = len(export_df.columns) + 5

        sh, created_new, folder_desc = _open_or_create_spreadsheet(
            gc, creds, spreadsheet_title, create_if_missing=True
        )
        if created_new:
            print(f"✨ Created new Google Spreadsheet '{spreadsheet_title}' inside {folder_desc}", flush=True)
            worksheet = sh.get_worksheet(0)
            worksheet.update_title(sheet_name)
            worksheet.resize(rows=target_rows, cols=target_cols)
        else:
            print(f"📂 Found existing Google Spreadsheet '{spreadsheet_title}' in {folder_desc}", flush=True)
            try:
                worksheet = sh.worksheet(sheet_name)
                worksheet.clear()
                worksheet.resize(rows=target_rows, cols=target_cols)
                print(f"🧹 Existing worksheet '{sheet_name}' cleared and resized.", flush=True)
            except gspread.exceptions.WorksheetNotFound:
                worksheet = sh.add_worksheet(title=sheet_name, rows=target_rows, cols=target_cols)
                print(f"✨ Created new worksheet: '{sheet_name}'", flush=True)
            _cleanup_ghost_sheets(sh)

        data_to_send = [export_df.columns.values.tolist()] + export_df.fillna("").astype(str).values.tolist()
        worksheet.update(range_name="A1", values=data_to_send)

        try:
            set_frozen(worksheet, rows=1)
            last_col_letter = col_to_letter(len(export_df.columns))
            header_format = CellFormat(
                backgroundColor=Color(0.11, 0.33, 0.57),
                textFormat=TextFormat(bold=True, foregroundColor=Color(1, 1, 1)),
                horizontalAlignment="CENTER",
            )
            format_cell_range(worksheet, f"A1:{last_col_letter}1", header_format)
        except Exception as fmt_err:
            print(f"⚠️ Data uploaded, but header formatting could not be applied: {fmt_err}", flush=True)

        spreadsheet_url = f"https://docs.google.com/spreadsheets/d/{sh.id}"
        print(f"✅ Terms exported to Google Sheets ({folder_desc}): {spreadsheet_url}", flush=True)
        return spreadsheet_url

    except Exception as e:
        print(f"❌ Could not export to Google Sheets: {e}", flush=True)
        return None


def fetch_lexical_curation_from_sheets(spreadsheet_title, sheet_name="01_Lexical_Curation"):
    """Loads and applies lexical curation rules from Google Sheets tab 01_Lexical_Curation."""
    try:
        gc, creds = _get_colab_gspread_client()
        sh, _, folder_desc = _open_or_create_spreadsheet(
            gc, creds, spreadsheet_title, create_if_missing=False
        )
        ws1 = sh.worksheet(sheet_name)
        df_lexical = pd.DataFrame(ws1.get_all_records())
        if df_lexical.empty:
            return None
        df_curated = apply_lexical_curation_rules(df_lexical)
        if not df_curated.empty:
            print(f"✅ Successfully loaded {len(df_curated)} curated terms from Google Sheets ({folder_desc}).")
            return df_curated
        return None
    except Exception as sheet_err:
        print(f"ℹ️ Google Sheets data not found or not used ({sheet_err}). Checking local Colab checkpoints...")
        return None


def export_clusters_to_google_sheets(
    df_clusters,
    spreadsheet_title="LexiScape_Lexical_Curation",
    sheet_name="02_Semantic_Clusters",
):
    """
    Exports semantic clusters to Google Sheets inside `<DriveFolder>/LS_exports/`, preserves
    any prior manual entries in 'Target Canonical Form (Final Merge)', formats headers,
    and auto-colors cluster groups using a single compact batched API request.
    """
    try:
        import gspread
        from gspread_formatting import (
            CellFormat,
            Color,
            TextFormat,
            format_cell_range,
            format_cell_ranges,
            set_frozen,
        )

        gc, creds = _get_colab_gspread_client()

        export_df = sort_clusters_for_curation(df_clusters)
        target_rows = len(export_df) + 50
        target_cols = len(export_df.columns) + 5

        sh, created_new, folder_desc = _open_or_create_spreadsheet(
            gc, creds, spreadsheet_title, create_if_missing=True
        )
        if created_new:
            print(f"✨ Created new Google Spreadsheet '{spreadsheet_title}' inside {folder_desc}", flush=True)
            worksheet = sh.get_worksheet(0)
            worksheet.update_title(sheet_name)
            worksheet.resize(rows=target_rows, cols=target_cols)
        else:
            print(f"📂 Found existing Google Spreadsheet '{spreadsheet_title}' in {folder_desc}", flush=True)
            try:
                worksheet = sh.worksheet(sheet_name)
                existing_records = worksheet.get_all_records()
                if existing_records:
                    existing_df = pd.DataFrame(existing_records)
                    export_df, restored_count = preserve_semantic_cluster_edits(export_df, existing_df)
                    if restored_count > 0:
                        print(f"♻️ Preserved {restored_count} prior manual merge entries in '{sheet_name}'.", flush=True)

                worksheet.clear()
                worksheet.resize(rows=target_rows, cols=target_cols)
                print(f"🧹 Existing worksheet '{sheet_name}' cleared and resized safely.", flush=True)
            except gspread.exceptions.WorksheetNotFound:
                worksheet = sh.add_worksheet(title=sheet_name, rows=target_rows, cols=target_cols)
                print(f"✨ Created new worksheet: '{sheet_name}'", flush=True)
            _cleanup_ghost_sheets(sh)

        data_to_send = [export_df.columns.values.tolist()] + export_df.fillna("").astype(str).values.tolist()
        worksheet.update(range_name="A1", values=data_to_send)
        print(f"📤 Uploaded {len(export_df)} rows to '{sheet_name}'. Applying color formatting...", flush=True)

        spreadsheet_url = f"https://docs.google.com/spreadsheets/d/{sh.id}"

        try:
            set_frozen(worksheet, rows=1)
            last_col_letter = col_to_letter(len(export_df.columns))
            header_format = CellFormat(
                backgroundColor=Color(0.11, 0.33, 0.57),
                textFormat=TextFormat(bold=True, foregroundColor=Color(1, 1, 1)),
                horizontalAlignment="CENTER",
            )
            format_cell_range(worksheet, f"A1:{last_col_letter}1", header_format)

            palette = [
                Color(0.93, 0.96, 1.0),
                Color(0.92, 0.98, 0.92),
                Color(1.0, 0.95, 0.9),
                Color(0.96, 0.92, 0.98),
                Color(1.0, 0.98, 0.88),
                Color(0.9, 0.98, 0.98),
                Color(0.98, 0.9, 0.95),
            ]
            white_color = Color(1, 1, 1)

            formats_to_apply = []
            for col_idx, col_name in enumerate(export_df.columns, start=1):
                if is_cluster_column(col_name):
                    col_letter = col_to_letter(col_idx)
                    values = export_df[col_name].fillna("").astype(str).tolist()
                    colorable_groups = sorted(
                        {
                            v
                            for v in values
                            if v.strip().lower() not in ("", "singleton", "-1: outlier")
                        }
                    )
                    group_color_map = {group: palette[i % len(palette)] for i, group in enumerate(colorable_groups)}

                    if values:
                        run_start = 2
                        run_color = group_color_map.get(values[0], white_color)
                        for offset, val in enumerate(values[1:], start=3):
                            cur_color = group_color_map.get(val, white_color)
                            if cur_color != run_color:
                                rng = (
                                    f"{col_letter}{run_start}:{col_letter}{offset - 1}"
                                    if (offset - 1) > run_start
                                    else f"{col_letter}{run_start}"
                                )
                                formats_to_apply.append((rng, CellFormat(backgroundColor=run_color)))
                                run_start = offset
                                run_color = cur_color
                        end_row = len(values) + 1
                        rng = (
                            f"{col_letter}{run_start}:{col_letter}{end_row}"
                            if end_row > run_start
                            else f"{col_letter}{run_start}"
                        )
                        formats_to_apply.append((rng, CellFormat(backgroundColor=run_color)))

            if "Target Canonical Form (Final Merge)" in export_df.columns:
                target_col_idx = export_df.columns.get_loc("Target Canonical Form (Final Merge)") + 1
                target_col_letter = col_to_letter(target_col_idx)
                target_format = CellFormat(backgroundColor=Color(0.95, 0.95, 0.95))
                formats_to_apply.append((f"{target_col_letter}2:{target_col_letter}{target_rows}", target_format))

            if formats_to_apply:
                format_cell_ranges(worksheet, formats_to_apply)
        except Exception as fmt_err:
            print(f"⚠️ Data was uploaded successfully, but color formatting could not be fully applied: {fmt_err}", flush=True)

        print(f"✅ Formatted semantic clusters exported to Google Sheets ({folder_desc}): {spreadsheet_url}", flush=True)
        return spreadsheet_url

    except Exception as e:
        print(f"❌ Could not format/export clusters to Google Sheets: {e}", flush=True)
        traceback.print_exc()
        return None


def fetch_final_curated_terms_from_sheets(spreadsheet_title):
    """
    Connects to Google Sheets (inside `<DriveFolder>/LS_exports/` when Drive is connected)
    and reads both lexical curation (Sheet 01) and semantic clusters (Sheet 02),
    returning a clean consolidated terms dataframe.
    """
    try:
        import gspread

        gc, creds = _get_colab_gspread_client()
        sh, _, folder_desc = _open_or_create_spreadsheet(
            gc, creds, spreadsheet_title, create_if_missing=False
        )
        print(f"📂 Opened Google Spreadsheet '{spreadsheet_title}' from {folder_desc}.")

        try:
            ws1 = sh.worksheet("01_Lexical_Curation")
        except Exception:
            ws1 = sh.get_worksheet(0)

        df_lexical = pd.DataFrame(ws1.get_all_records())
        print(f"📋 Loaded {len(df_lexical)} terms from '{ws1.title}'.")
        if df_lexical.empty:
            return df_lexical

        df_lexical = apply_lexical_curation_rules(df_lexical)
        print(f"✅ Applied lexical curation: {len(df_lexical)} active terms retained.")

        try:
            ws2 = sh.worksheet("02_Semantic_Clusters")
            df_clusters = pd.DataFrame(ws2.get_all_records())
            print(f"🧩 Loaded {len(df_clusters)} semantic clusters from '{ws2.title}'.")
            if not df_clusters.empty:
                df_lexical = apply_semantic_cluster_merges(df_lexical, df_clusters)
                print("✅ Processed curated semantic merges from Step 4 ('02_Semantic_Clusters').")
        except gspread.exceptions.WorksheetNotFound:
            print("ℹ️ No '02_Semantic_Clusters' worksheet found. Proceeding with base lexical curation only.")

        return df_lexical

    except Exception as e:
        print(f"❌ Could not fetch terms from Google Sheets: {e}")
        return None


def fetch_semantic_clusters_for_network(spreadsheet_title):
    """
    Attempts to load 3-tier semantic cluster columns from Step 4 (first via Google Sheets
    with curation/merges applied, or via local checkpoint as fallback).
    Returns a clean DataFrame with [join_key, Cluster_L1_Agglom, ...] or None if not found.
    """
    df_clusters = None

    try:
        gc, creds = _get_colab_gspread_client()
        sh, _, folder_desc = _open_or_create_spreadsheet(
            gc, creds, spreadsheet_title, create_if_missing=False
        )
        ws2 = sh.worksheet("02_Semantic_Clusters")
        raw_data = ws2.get_all_records()
        if raw_data:
            df_clusters = pd.DataFrame(raw_data)
            print(f"🧩 Loaded semantic clusters from Google Sheets ({folder_desc} → '02_Semantic_Clusters').")
    except Exception:
        ckpt_dir = globals().get("lexiscape_checkpoints_dir") or ""
        proj = globals().get("lexiscape_project_name") or ""
        candidates = []
        if ckpt_dir and proj:
            candidates.append(os.path.join(ckpt_dir, f"{proj}_semantic_clusters_checkpoint.tsv"))
        if ckpt_dir:
            candidates.append(os.path.join(ckpt_dir, "semantic_clusters_checkpoint.tsv"))
        candidates.append("semantic_clusters_checkpoint.tsv")
        for cand in candidates:
            if os.path.exists(cand):
                try:
                    df_clusters = pd.read_csv(cand, sep="\t")
                    print(f"📂 Loaded semantic clusters from checkpoint ('{cand}').")
                    break
                except Exception:
                    pass

    return extract_cluster_modularity_table(df_clusters)


# ==============================================================================
# UNIFIED MODULE-LEVEL ADAPTERS (shared signature with local_backend.py)
# ==============================================================================
def _sheet_title(project_name):
    return f"LexiScape_{project_name}"


def export_lexical_curation(df_terms, project_name, **_):
    return export_terms_to_google_sheets(df_terms, spreadsheet_title=_sheet_title(project_name))


def load_lexical_curation(project_name, **_):
    return fetch_lexical_curation_from_sheets(spreadsheet_title=_sheet_title(project_name))


def export_semantic_clusters(df_clusters, project_name, **_):
    return export_clusters_to_google_sheets(df_clusters, spreadsheet_title=_sheet_title(project_name))


def load_consolidated_terms(project_name, **_):
    return fetch_final_curated_terms_from_sheets(spreadsheet_title=_sheet_title(project_name))


def load_semantic_clusters_for_network(project_name, **_):
    return fetch_semantic_clusters_for_network(spreadsheet_title=_sheet_title(project_name))
