# @title 📎 Step 2 — Attach External Metadata (Optional)
# @markdown **▶ RUN THIS CELL TO LOAD THE USER PANEL** — Load an external `.csv`, `.tsv`, or `.xlsx` metadata file and match it onto your parsed corpus so all metadata columns become available throughout the pipeline and in Step 6 network views. Skip this step if your corpus already includes all metadata columns.

# =========================================================
# INTERACTIVE METADATA ENRICHMENT LAYER
# =========================================================
import os
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, clear_output

try:
    df_corpus_meta = lexiscape_load_parsed_corpus()
    current_project_name = globals().get("lexiscape_project_name", "LexiScape_Session")

    def _persist_enriched_corpus(updated_df):
        global parsed_corpus_df
        parsed_corpus_df = updated_df.copy()
        out_p = lexiscape_ckpt_path(f"{current_project_name}_parsed_corpus_output.csv")
        updated_df.to_csv(out_p, index=False)
        return out_p

    corpus_cols = list(df_corpus_meta.columns)
    default_c_col = (
        "doc_code"
        if "doc_code" in corpus_cols
        else ("lexiscape_id" if "lexiscape_id" in corpus_cols else corpus_cols[0])
    )

    meta_file_box = widgets.Text(
        value="",
        placeholder="e.g. metadata.csv or data/metadata.csv",
        description="Metadata File:",
        style={"description_width": "150px"},
        layout=widgets.Layout(width="440px"),
    )
    inspect_btn = widgets.Button(description="🔍 Inspect Columns", button_style="info")

    corpus_col_dd = widgets.Dropdown(
        options=corpus_cols,
        value=default_c_col,
        description="Corpus Key Column:",
        style={"description_width": "150px"},
        layout=widgets.Layout(width="320px"),
    )
    meta_col_cb = widgets.Combobox(
        value="",
        options=[],
        placeholder="Click 'Inspect Columns' or type column name...",
        description="Metadata Key Column:",
        style={"description_width": "155px"},
        layout=widgets.Layout(width="360px"),
    )
    merge_btn = widgets.Button(
        description="🔗 Attach Metadata to Corpus",
        button_style="success",
        layout=widgets.Layout(width="260px", margin="6px 0 4px 0"),
    )
    meta_out = widgets.Output()
    preview_meta_out = widgets.Output()

    def on_inspect_clicked(b):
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
                meta_col_cb.options = cols
                if not meta_col_cb.value.strip() and cols:
                    meta_col_cb.value = corpus_col_dd.value if corpus_col_dd.value in cols else cols[0]
                print(f"📋 Found {len(meta_df)} rows in '{path}'. Available columns: {cols}")
            except Exception as exc:
                print(f"❌ Could not read metadata file: {exc}")

    def on_merge_clicked(b):
        global df_corpus_meta
        with meta_out:
            clear_output()
            raw_path = meta_file_box.value.strip()
            c_col = corpus_col_dd.value
            m_col = meta_col_cb.value.strip() or c_col
            if not raw_path:
                print("⚠️ Please specify a metadata file path first.")
                return
            path = lexiscape_resolve_input_path(raw_path)
            try:
                df_corpus_meta, added = merge_corpus_metadata(
                    corpus_df=df_corpus_meta,
                    metadata_file=path,
                    corpus_join_col=c_col,
                    metadata_join_col=m_col,
                )
                saved_path = _persist_enriched_corpus(df_corpus_meta)
                lexiscape_mark_step_done(2)
                corpus_col_dd.options = list(df_corpus_meta.columns)
                added_str = ", ".join(f"<code>{c}</code>" for c in added) if added else "<i>none (existing columns updated)</i>"
                lexiscape_status_box(
                    f"✅ Step 2 Complete — Attached {len(added)} Metadata Column(s)",
                    f"<b>Matched:</b> <code>{c_col}</code> ↔ <code>{m_col}</code> from <code>{path}</code><br>"
                    f"<b>Newly added columns:</b> {added_str}<br>"
                    f"<b>Updated corpus checkpoint:</b> <code>{saved_path}</code>",
                    next_step="Move to <b>Step 3 — Extract & Curate Terms</b>.",
                )
                with preview_meta_out:
                    clear_output(wait=True)
                    preview_cols = [c_col] + [c for c in added if c in df_corpus_meta.columns]
                    if len(preview_cols) <= 1:
                        preview_cols = [c for c in df_corpus_meta.columns if c != "text"]
                    display(widgets.HTML("<b>📋 Preview of Newly Appended Columns (first 5 rows):</b>"))
                    display(df_corpus_meta[preview_cols].head(5))
            except Exception as exc:
                print(f"❌ Metadata merge failed: {exc}")

    inspect_btn.on_click(on_inspect_clicked)
    merge_btn.on_click(on_merge_clicked)

    _intro_html = globals().get("LEXISCAPE_PANEL_INTRO_HTML", "")
    _meta_items = ([widgets.HTML(_intro_html)] if _intro_html else []) + [
        widgets.HTML(
            f"<div style='font-size:13px; color:#374151; margin-bottom:6px;'>"
            f"<b>Loaded corpus:</b> {len(df_corpus_meta):,} documents · "
            f"Current columns: {', '.join(c for c in corpus_cols if c != 'text')}"
            f"</div>"
        ),
        widgets.HBox([meta_file_box, inspect_btn]),
        widgets.HBox([corpus_col_dd, meta_col_cb]),
        merge_btn,
        meta_out,
        preview_meta_out,
    ]
    ui_meta = widgets.VBox(
        _meta_items,
        layout=widgets.Layout(
            border="1px solid #d0d7de",
            border_radius="8px",
            padding="12px 16px",
            background="#f8fafc",
            max_width="760px",
        ),
    )
    display(ui_meta)

except Exception as err:
    print(f"❌ Error in Step 2 (Attach External Metadata): {err}")
    import traceback
    traceback.print_exc()
