# @title 📁 Step 1 — Select Project Folder & Resume Session
# @markdown Point to the local folder containing your corpus (or where your project lives). LexiScape saves all curation spreadsheets, checkpoints, and exports inside `<project_folder>/LS_exports/` and automatically detects any previous work so you can resume from any completed stage.

project_folder = "data" # @param {type:"string"}

# =========================================================
# EXECUTION LAYER (CONNECT PROJECT FOLDER + RESUME SCAN)
# =========================================================
import os

try:
    raw_folder = str(project_folder or "").strip()
    if not raw_folder:
        raise ValueError("Please enter the path to your project folder.")

    ws = lexiscape_select_project_folder(raw_folder)
    lexiscape_mark_step_done(1)
    lexiscape_scan_workspace(display_report=True)

except Exception as error:
    print(f"❌ Error connecting project folder: {error}")
