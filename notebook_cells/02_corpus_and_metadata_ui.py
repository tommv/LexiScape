# @title 📂 Step 2 — Load Corpus & Attach Metadata (Optional)
# @markdown Select your corpus file (`.csv`, `.tsv`, `.xlsx`, `.json`, `.txt`) or a folder of `.txt` files inside your project folder (use `.` if the `.txt` files are directly inside the project folder). Optionally attach an external metadata table right below before moving to Step 3.

import os
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, clear_output

try:
    project_dir = globals().get("lexiscape_data_dir") or os.getcwd()
    current_project_name = globals().get("lexiscape_project_name", "LexiScape_Session")

    # Inspect project folder to offer a helpful hint of available files/subfolders
    _entries = []
    _txt_here = 0
    if os.path.isdir(project_dir):
        for fname in sorted(os.listdir(project_dir)):
            if fname.startswith(".") or fname == "LS_exports":
                continue
            fpath = os.path.join(project_dir, fname)
            if fname.lower().endswith(".txt") and os.path.isfile(fpath):
                _txt_here += 1
            elif os.path.isdir(fpath):
                _entries.append(f"<code>{fname}/</code>")
            elif os.path.splitext(fname)[1].lower() in (".csv", ".tsv", ".xlsx", ".xls", ".json"):
                _entries.append(f"<code>{fname}</code>")

    _found_bits = []
    if _txt_here > 0:
        _found_bits.append(f"<b>{_txt_here} `.txt` files</b> directly in this folder (use <code>.</code>)")
    if _entries:
        _found_bits.append("Files/subfolders: " + ", ".join(_entries[:8]) + (" …" if len(_entries) > 8 else ""))
    _folder_hint = (
        f"<div style='font-size:12.5px;color:#374151;margin:4px 0 8px;'>"
        f"<b>Project folder:</b> <code>{project_dir}</code>"
        + (f"<br>Detected: {' · '.join(_found_bits)}" if _found_bits else "")
        + "</div>"
    )

    # Smart default corpus path: '.' if .txt files live directly in project_dir, else first tabular file if unambiguous
    default_corpus_val = "."
    if _txt_here == 0 and os.path.isdir(project_dir):
        data_files = [
            f
            for f in sorted(os.listdir(project_dir))
            if not f.startswith(".")
            and os.path.isfile(os.path.join(project_dir, f))
            and os.path.splitext(f)[1].lower() in (".csv", ".tsv", ".xlsx", ".xls", ".json", ".txt")
            and "metadata" not in f.lower()
        ]
        if data_files:
            default_corpus_val = data_files[0]

    # --- Part A: Load Corpus ---
    corpus_path_box = widgets.Text(
        value=default_corpus_val,
        placeholder="e.g. . (folder of .txt files), corpus.csv, or texts/",
        description="Corpus File / Folder:",
        style={"description_width": "175px"},
        layout=widgets.Layout(width="520px"),
    )
    load_corpus_btn = widgets.Button(
        description="▶ Load Corpus",
        button_style="success",
        layout=widgets.Layout(width="220px", height="36px", margin="6px 0 4px 0"),
    )
    corpus_out = widgets.Output()

    # --- Part B: Attach External Metadata (Optional) ---
    existing_corpus = globals().get("parsed_corpus_df")
    init_cols = (
        list(existing_corpus.columns)
        if isinstance(existing_corpus, pd.DataFrame) and not existing_corpus.empty
        else ["Load corpus above first"]
    )
    init_c_col = (
        "doc_code"
        if "doc_code" in init_cols
        else ("lexiscape_id" if "lexiscape_id" in init_cols else init_cols[0])
    )

    # Pre-fill metadata box if a file named metadata.* exists in project_dir
    default_meta_val = ""
    if os.path.isdir(project_dir):
        for f in sorted(os.listdir(project_dir)):
            if "metadata" in f.lower() and os.path.splitext(f)[1].lower() in (".csv", ".tsv", ".xlsx", ".xls"):
                default_meta_val = f
                break

    meta_file_box = widgets.Text(
        value=default_meta_val,
        placeholder="e.g. metadata.csv (inside project folder or full path)",
        description="Metadata File:",
        style={"description_width": "175px"},
        layout=widgets.Layout(width="440px"),
    )
    inspect_btn = widgets.Button(description="🔍 Inspect Columns", button_style="info")

    _META_COL_PLACEHOLDER = "Click 'Inspect Columns' first"
    _init_meta_cols = [_META_COL_PLACEHOLDER]
    _init_meta_val = _META_COL_PLACEHOLDER
    if default_meta_val:
        try:
            _auto_meta_path = lexiscape_resolve_input_path(default_meta_val)
            _auto_meta_df = _read_metadata_table(_auto_meta_path)
            _detected_meta_cols = list(_auto_meta_df.columns)
            if _detected_meta_cols:
                _init_meta_cols = _detected_meta_cols
                _init_meta_val = init_c_col if init_c_col in _detected_meta_cols else _detected_meta_cols[0]
        except Exception:
            pass

    corpus_col_dd = widgets.Dropdown(
        options=init_cols,
        value=init_c_col,
        description="Corpus Key Column:",
        style={"description_width": "175px"},
        layout=widgets.Layout(width="350px"),
    )
    meta_col_dd = widgets.Dropdown(
        options=_init_meta_cols,
        value=_init_meta_val,
        description="Metadata Key Column:",
        style={"description_width": "160px"},
        layout=widgets.Layout(width="360px"),
    )
    meta_col_cb = meta_col_dd
    merge_btn = widgets.Button(
        description="🔗 Merge Metadata into Corpus",
        button_style="primary",
        layout=widgets.Layout(width="260px", height="36px", margin="6px 0 4px 0"),
    )
    meta_out = widgets.Output()
    preview_meta_out = widgets.Output()

    def _sync_corpus_columns(df_c):
        cols = list(df_c.columns)
        corpus_col_dd.options = cols
        if "doc_code" in cols:
            corpus_col_dd.value = "doc_code"
        elif "lexiscape_id" in cols:
            corpus_col_dd.value = "lexiscape_id"
        elif cols:
            corpus_col_dd.value = cols[0]

    def _persist_corpus(df_c):
        global parsed_corpus_df
        parsed_corpus_df = df_c.copy()
        proj = globals().get("lexiscape_project_name", current_project_name)
        out_p = lexiscape_ckpt_path(f"{proj}_parsed_corpus_output.csv")
        df_c.to_csv(out_p, index=False)
        lexiscape_mark_step_done(2)
        return out_p

    def on_load_corpus_clicked(_btn):
        load_corpus_btn.disabled = True
        load_corpus_btn.description = "Loading corpus..."
        try:
            with corpus_out:
                clear_output()
                raw_input = str(corpus_path_box.value or "").strip()
                if not raw_input:
                    print("⚠️ Please enter a corpus filename, subfolder, or '.' for .txt files in your project folder.")
                    return
                resolved_path = project_dir if raw_input in (".", "./") else lexiscape_resolve_input_path(raw_input)
                df_parsed = parse_corpus_file(file_path=resolved_path)
                saved_p = _persist_corpus(df_parsed)
                _sync_corpus_columns(df_parsed)

                non_text_cols = [c for c in df_parsed.columns if c != "text"]
                cols_summary = ", ".join(f"<code>{c}</code>" for c in non_text_cols) if non_text_cols else "<code>text</code>"
                lexiscape_status_box(
                    f"✅ Corpus Loaded — {len(df_parsed):,} document(s)",
                    f"<b>Source:</b> <code>{resolved_path}</code><br>"
                    f"<b>Detected columns:</b> {cols_summary}<br>"
                    f"<b>Saved checkpoint:</b> <code>{saved_p}</code>",
                    next_step="If you have an external metadata file, attach it in <b>Part B</b> below. Otherwise, move straight to <b>Step 3 — Extract &amp; Curate Terms</b>.",
                )

                prev_out = widgets.Output()
                with prev_out:
                    display(df_parsed.head(15))
                prev_acc = widgets.Accordion(children=[prev_out])
                prev_acc.set_title(0, "🔍 Preview loaded corpus (first 15 rows)")
                prev_acc.selected_index = None
                display(prev_acc)
        except Exception as err:
            with corpus_out:
                print(f"❌ Error loading corpus: {err}")
        finally:
            load_corpus_btn.disabled = False
            load_corpus_btn.description = "▶ Load Corpus"

    def on_inspect_clicked(_btn):
        with meta_out:
            clear_output()
            raw_path = meta_file_box.value.strip()
            if not raw_path:
                print("⚠️ Please enter the path to your metadata CSV/TSV/Excel file.")
                return
            path = lexiscape_resolve_input_path(raw_path)
            try:
                meta_df = _read_metadata_table(path)
                cols = list(meta_df.columns)
                if cols:
                    prev_val = meta_col_dd.value
                    meta_col_dd.options = cols
                    if prev_val in cols:
                        meta_col_dd.value = prev_val
                    else:
                        meta_col_dd.value = corpus_col_dd.value if corpus_col_dd.value in cols else cols[0]
                print(f"📋 Found {len(meta_df)} rows in '{path}'. Available columns: {cols}")
            except Exception as exc:
                print(f"❌ Could not read metadata file: {exc}")

    def on_merge_clicked(_btn):
        with meta_out:
            clear_output()
            try:
                df_c = lexiscape_load_parsed_corpus()
            except Exception:
                print("⚠️ Please load your corpus in Part A first before merging metadata.")
                return
            raw_path = meta_file_box.value.strip()
            c_col = corpus_col_dd.value
            if not raw_path:
                print("⚠️ Please specify a metadata file path first.")
                return
            path = lexiscape_resolve_input_path(raw_path)
            m_col = "" if meta_col_dd.value == _META_COL_PLACEHOLDER else str(meta_col_dd.value or "").strip()
            if not m_col:
                try:
                    _tmp_cols = list(_read_metadata_table(path).columns)
                    if _tmp_cols:
                        meta_col_dd.options = _tmp_cols
                        m_col = c_col if c_col in _tmp_cols else _tmp_cols[0]
                        meta_col_dd.value = m_col
                except Exception:
                    m_col = c_col
            if not m_col:
                m_col = c_col
            try:
                df_enriched, added = merge_corpus_metadata(
                    corpus_df=df_c,
                    metadata_file=path,
                    corpus_join_col=c_col,
                    metadata_join_col=m_col,
                )
                saved_p = _persist_corpus(df_enriched)
                _sync_corpus_columns(df_enriched)
                added_str = ", ".join(f"<code>{c}</code>" for c in added) if added else "<i>none (existing columns updated)</i>"
                lexiscape_status_box(
                    f"✅ Step 2 Complete — Attached {len(added)} Metadata Column(s)",
                    f"<b>Matched:</b> <code>{c_col}</code> ↔ <code>{m_col}</code> from <code>{path}</code><br>"
                    f"<b>Newly added columns:</b> {added_str}<br>"
                    f"<b>Updated corpus checkpoint:</b> <code>{saved_p}</code>",
                    next_step="Move to <b>Step 3 — Extract &amp; Curate Terms</b>.",
                )
                with preview_meta_out:
                    clear_output(wait=True)
                    preview_cols = [c_col] + [c for c in added if c in df_enriched.columns]
                    if len(preview_cols) <= 1:
                        preview_cols = [c for c in df_enriched.columns if c != "text"]
                    display(widgets.HTML("<b>📋 Preview of Newly Appended Columns (first 5 rows):</b>"))
                    display(df_enriched[preview_cols].head(5))
            except Exception as exc:
                print(f"❌ Metadata merge failed: {exc}")

    load_corpus_btn.on_click(on_load_corpus_clicked)
    inspect_btn.on_click(on_inspect_clicked)
    merge_btn.on_click(on_merge_clicked)

    _intro_html = globals().get("LEXISCAPE_PANEL_INTRO_HTML", "")
    _items = ([widgets.HTML(_intro_html)] if _intro_html else []) + [
        widgets.HTML(_folder_hint),
        widgets.HTML("<b>📄 Part A — Select &amp; Load Corpus</b>"),
        corpus_path_box,
        load_corpus_btn,
        corpus_out,
        widgets.HTML("<hr style='margin: 12px 0; border:none; border-top:1px solid #d0d7de;'>"),
        widgets.HTML("<b>📎 Part B — Attach External Metadata (Optional)</b><br><span style='font-size:12px;color:#4b5563;'>Join a `.csv`, `.tsv`, or `.xlsx` metadata table onto your loaded corpus. Skip if your corpus already includes all metadata.</span>"),
        widgets.HBox([meta_file_box, inspect_btn]),
        widgets.HBox([corpus_col_dd, meta_col_dd]),
        merge_btn,
        meta_out,
        preview_meta_out,
    ]
    ui_step2 = widgets.VBox(
        _items,
        layout=widgets.Layout(
            border="1px solid #d0d7de",
            border_radius="8px",
            padding="12px 16px",
            background="#f8fafc",
            max_width="760px",
        ),
    )
    display(ui_step2)

except Exception as err:
    print(f"❌ Error setting up Step 2 panel: {err}")
    import traceback
    traceback.print_exc()
