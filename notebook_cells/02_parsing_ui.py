# @title 📂 Step 1 — Load Corpus
# @markdown Enter the path to your corpus file (`.csv`, `.tsv`, `.xlsx`, `.json`, `.txt`) or a folder of `.txt` files. File format is auto-detected.

file_path = "data" # @param {type:"string"}

# =========================================================
# EXECUTION LAYER (LOAD CORPUS + LS_exports WORKSPACE)
# =========================================================
import os
import ipywidgets as widgets
from IPython.display import display

print("🚀 Running Step 1 — Load Corpus...")

try:
    raw_input = str(file_path or "").strip()
    if not raw_input:
        raise ValueError("Please enter a path to your corpus file or folder of .txt files.")

    resolved_corpus_path = lexiscape_resolve_input_path(raw_input)
    ws = lexiscape_configure_workspace(corpus_input_path=resolved_corpus_path)

    global parsed_corpus_df
    parsed_corpus_df = parse_corpus_file(file_path=resolved_corpus_path)

    # Save parsed corpus checkpoint inside LS_exports/checkpoints/
    proj_name = ws["project_name"]
    project_checkpoint = lexiscape_ckpt_path(f"{proj_name}_parsed_corpus_output.csv")
    parsed_corpus_df.to_csv(project_checkpoint, index=False)
    lexiscape_mark_step_done(1)

    non_text_cols = [c for c in parsed_corpus_df.columns if c != "text"]
    cols_summary = ", ".join(f"<code>{c}</code>" for c in non_text_cols) if non_text_cols else "<code>text</code>"

    lexiscape_status_box(
        f"✅ Step 1 Complete — Loaded {len(parsed_corpus_df):,} document(s)",
        f"<b>Corpus source:</b> <code>{resolved_corpus_path}</code><br>"
        f"<b>Detected columns:</b> {cols_summary}<br>"
        f"<b>📁 All curation files, checkpoints, and network exports will be saved to:</b> <code>{ws['exports_dir']}</code>",
        next_step="If you have an external metadata CSV/Excel table to attach, move to <b>Step 2 — Attach External Metadata</b>. Otherwise, skip straight to <b>Step 3 — Extract & Curate Terms</b>.",
    )

    output = widgets.Output()
    with output:
        display(parsed_corpus_df.head(15))

    accordion = widgets.Accordion(children=[output])
    accordion.set_title(0, "🔍 Preview parsed corpus (first 15 rows)")
    accordion.selected_index = None
    display(accordion)

except Exception as error:
    print(f"❌ Error during Step 1 (Load Corpus): {error}")
