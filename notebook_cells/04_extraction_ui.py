# @title 🔍 Step 3 — Extract & Curate Terms
# @markdown Extract candidate multi-word phrases from your corpus and automatically export a structured curation spreadsheet (`01_Lexical_Curation`) to `LS_exports/`.

textual_fields = "text" # @param {type:"string"}
language = "english" # @param ["english", "portuguese", "spanish", "french"]
list_length = 1000 # @param {type:"slider", min:100, max:2000, step:100}
min_freq = 2 # @param {type:"slider", min:1, max:20, step:1}
min_doc_count = 1 # @param {type:"slider", min:1, max:20, step:1}
monograms_forbidden = True # @param {type:"boolean"}
detect_named_entities = True # @param {type:"boolean"}
# @markdown *Detect Named Entities merges lexical variants of the same entity (e.g. `U.S.` ↔ `United States`, `E.U.` ↔ `European Union`). Auto-checked for small corpora (≤500 docs & ≤10M chars) and auto-unchecked for large corpora.*

# @markdown ---
# @markdown **⚙️ Advanced Settings**
# [LS_ADVANCED_START] ⚙️ Advanced Settings (Length, Thresholds, Phrase Type, Ranking & Stoplist)
max_length = 10 # @param {type:"slider", min:1, max:15, step:1}
min_c_value = 3.0 # @param {type:"slider", min:0.0, max:20.0, step:0.5}
min_topG2 = 6.63 # @param {type:"slider", min:0.0, max:30.0, step:0.01}
# @markdown *Keyness (`min_topG2`) benchmarks: `0.0` (off), `3.84` (p<0.05), `6.63` (p<0.01), `10.83` (p<0.001). Automatically bypassed for single-document corpora.*
grammatical_criterion = "extended_noun_phrases" # @param ["extended_noun_phrases", "noun_phrases", "adjectives", "verbs", "nouns"]
ranking_principle = "C-value" # @param ["C-value", "Max_G2", "Document_Count", "Frequency", "Gfidf"]
linguistic_preprocessing = True # @param {type:"boolean"}
use_default_stoplist = False # @param {type:"boolean"}
custom_stoplist_file = "" # @param {type:"string"}
# @markdown *Optional path to a `.txt` or `.csv` file of custom stopwords (one per line). Leave blank if not using.*
# [LS_ADVANCED_END]

# =========================================================
# EXECUTION LAYER (AUTO-EXPORT CURATION SPREADSHEET)
# =========================================================
import os
import re
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output

print("🚀 Running Step 3 — Terms Extraction...")

try:
    current_project_name = globals().get("lexiscape_project_name", "LexiScape_Session")
    df_input = lexiscape_load_parsed_corpus()

    resolved_custom_stop = lexiscape_resolve_input_path(custom_stoplist_file) if str(custom_stoplist_file).strip() else ""
    stoplist_out = lexiscape_ckpt_path(f"{current_project_name}_applied_stoplist.csv")

    extracted_terms_df = run_terms_extraction(
        df=df_input,
        textual_fields=textual_fields,
        min_c_value=min_c_value,
        min_freq=min_freq,
        min_doc_count=min_doc_count,
        min_topG2=min_topG2,
        list_length=list_length,
        language=language,
        monograms_forbidden=monograms_forbidden,
        max_length=max_length,
        linguistic_preprocessing=linguistic_preprocessing,
        grammatical_criterion=grammatical_criterion,
        ranking_principle=ranking_principle,
        use_default_stoplist=use_default_stoplist,
        custom_stoplist_file=resolved_custom_stop,
        stoplist_output_path=stoplist_out,
        detect_named_entities=detect_named_entities,
    )

    global active_df, hidden_bin_df, bin_visible
    active_df = extracted_terms_df.copy()
    hidden_bin_df = pd.DataFrame(columns=active_df.columns.tolist() + ["Action Reason", "Merged Into"])
    bin_visible = False

    # 1. Automatically save TSV checkpoint inside LS_exports/checkpoints/
    auto_tsv_ckpt = lexiscape_ckpt_path(f"{current_project_name}_extracted_terms_output.tsv")
    active_df.to_csv(auto_tsv_ckpt, sep="\t", index=False)

    # 2. Automatically export lexical curation spreadsheet (.xlsx + ;-CSV inside LS_exports/)
    curation_target_name = "LS_exports/ (Excel .xlsx & CSV)"
    print(f"📤 Automatically exporting lexical curation spreadsheet ({curation_target_name})...", flush=True)
    export_dest = export_lexical_curation(
        active_df,
        project_name=current_project_name,
        export_xlsx=True,
    )
    lexiscape_mark_step_done(3)

    if export_dest:
        dest_dir = os.path.dirname(str(export_dest))
        xlsx_name = f"LexiScape_{current_project_name}.xlsx"
        dest_html = (
            f"<code>{os.path.join(dest_dir, xlsx_name)}</code> or <code>{export_dest}</code> "
            "(edit either file — LexiScape automatically detects and loads whichever one you edited)"
        )
    else:
        dest_html = f"<i>Automatic spreadsheet export encountered an issue (TSV checkpoint saved at <code>{auto_tsv_ckpt}</code>).</i>"

    colab_edit_tip = (
        "<br><i>💡 Tip (Google Drive): Double-click <code>LexiScape_"
        + current_project_name
        + ".xlsx</code> inside <code>LS_exports/</code> in Google Drive to open &amp; edit it natively in Google Sheets (no need to click 'Save as Google Sheets').</i>"
        if LEXISCAPE_RUNTIME == "colab"
        else ""
    )

    lexiscape_status_box(
        f"✅ Step 3 Complete — Extracted {len(active_df):,} Terms & Exported Curation Table",
        f"<b>Curation Spreadsheet:</b> {dest_html}<br>"
        "Open <b>01_Lexical_Curation</b>, mark terms to keep with <code>y</code> in <b>Keep? (y)</b> "
        f"(≤ 1,000 terms recommended for easy review &amp; readable networks), optionally enter synonym targets in <b>Merge Into (Target)</b>, and save.{colab_edit_tip}",
        next_step="Once your curation is saved, move to <b>Step 4 — Cluster Terms Semantically</b>.",
    )

    # Optional compact inline curation tools for small vocabularies (<= 300 terms)
    if len(active_df) <= 300:
        page_size = 20
        current_page = [0]
        term_options = list(active_df["Main form"].values)

        term_to_merge_box = widgets.Combobox(options=term_options, description="Term to Merge:", placeholder="Search term...", style={"description_width": "initial"})
        canonical_term_box = widgets.Combobox(options=term_options, description="Main Form (Target):", placeholder="Search target...", style={"description_width": "initial"})
        merge_btn = widgets.Button(description="🔗 Merge Synonyms", button_style="success")

        split_main_box = widgets.Combobox(options=term_options, description="Split Main:", placeholder="Main form...", style={"description_width": "initial"})
        split_variant_box = widgets.Text(description="Expel Form:", placeholder="Exact variant name...", style={"description_width": "initial"})
        split_btn = widgets.Button(description="✂️ Expel Form", button_style="warning")

        noise_term_box = widgets.Combobox(options=term_options, description="Drop Noise:", placeholder="Search noise...", style={"description_width": "initial"})
        drop_btn = widgets.Button(description="🗑️ Delete Term", button_style="danger")

        restore_term_box = widgets.Combobox(options=[], description="Restore Term:", placeholder="Search hidden term...", style={"description_width": "initial"})
        restore_btn = widgets.Button(description="♻️ Restore Term", button_style="warning")
        toggle_bin_btn = widgets.Button(description="📂 Toggle Hidden Bin", button_style="info")

        prev_btn = widgets.Button(description="⬅️ Previous")
        next_btn = widgets.Button(description="Next ➡️")
        page_label = widgets.Label(value="Page 1")

        output_msg = widgets.Output()
        table_output = widgets.HTML()
        bin_output = widgets.HTML()
        bin_container = widgets.VBox([])

        def _autosave_inline_edits():
            active_df.to_csv(auto_tsv_ckpt, sep="\t", index=False)
            export_lexical_curation(active_df, project_name=current_project_name, export_xlsx=True)

        def update_widgets_state():
            global active_df, hidden_bin_df
            active_opts = list(active_df["Main form"].values)
            hidden_opts = list(hidden_bin_df["Main form"].values) if not hidden_bin_df.empty else []

            term_to_merge_box.value = ""
            canonical_term_box.value = ""
            split_main_box.value = ""
            split_variant_box.value = ""
            noise_term_box.value = ""
            restore_term_box.value = ""

            term_to_merge_box.options = active_opts
            canonical_term_box.options = active_opts
            split_main_box.options = active_opts
            noise_term_box.options = active_opts
            restore_term_box.options = hidden_opts

        def update_bin_content():
            if not hidden_bin_df.empty:
                cols = ["Main form", "Forms", "Frequency", "Action Reason", "Merged Into"]
                bin_output.value = hidden_bin_df[cols].head(20).to_html(classes="dataframe", border=0, index=False)
            else:
                bin_output.value = "ℹ️ Hidden bin is currently empty."

        def display_current_tables():
            global active_df
            total_rows = len(active_df)
            max_pages = max(1, (total_rows + page_size - 1) // page_size)
            if current_page[0] >= max_pages:
                current_page[0] = max_pages - 1
            if current_page[0] < 0:
                current_page[0] = 0
            start_idx = current_page[0] * page_size
            end_idx = start_idx + page_size
            display_cols = [c for c in ["Rank", "Main form", "Forms", "Frequency", "Score"] if c in active_df.columns]
            page_df = active_df[display_cols].iloc[start_idx:end_idx]
            table_output.value = page_df.to_html(classes="dataframe", border=0, index=False)
            page_label.value = f"Page {current_page[0] + 1} of {max_pages} (Total: {total_rows} terms)"
            if bin_visible:
                update_bin_content()

        def on_prev_clicked(b):
            if current_page[0] > 0:
                current_page[0] -= 1
                display_current_tables()

        def on_next_clicked(b):
            total_rows = len(active_df)
            max_pages = (total_rows + page_size - 1) // page_size
            if current_page[0] < max_pages - 1:
                current_page[0] += 1
                display_current_tables()

        prev_btn.on_click(on_prev_clicked)
        next_btn.on_click(on_next_clicked)
        pagination_controls = widgets.HBox([prev_btn, page_label, next_btn])

        def on_merge_clicked(b):
            global active_df, hidden_bin_df
            with output_msg:
                output_msg.clear_output()
                try:
                    source = term_to_merge_box.value.strip().lower()
                    target = canonical_term_box.value.strip().lower()
                    if not source or not target or source == target:
                        print("⚠️ Please select distinct valid terms.")
                        return
                    source_match = active_df[active_df["Main form"].str.lower() == source]
                    target_match = active_df[active_df["Main form"].str.lower() == target]
                    if source_match.empty or target_match.empty:
                        print("⚠️ Terms not found in active list.")
                        return
                    source_row = source_match.iloc[0].copy()
                    target_idx = target_match.index[0]
                    current_forms = active_df.loc[target_idx, "Forms"]
                    new_forms_set = set(str(current_forms).split("|&|")).union(set(str(source_row["Forms"]).split("|&|")))
                    active_df.loc[target_idx, "Forms"] = "|&|".join(new_forms_set)
                    active_df.loc[target_idx, "Frequency"] += source_row["Frequency"]
                    source_row["Action Reason"] = "Merged"
                    source_row["Merged Into"] = target_match.iloc[0]["Main form"]
                    hidden_bin_df = pd.concat([hidden_bin_df, pd.DataFrame([source_row])], ignore_index=True)
                    active_df = active_df[active_df["Main form"].str.lower() != source].reset_index(drop=True)
                    _autosave_inline_edits()
                    update_widgets_state()
                    display_current_tables()
                    print(f"✅ Merged '{source}' into '{target}' and saved.")
                except Exception as e:
                    print(f"❌ Error during merge: {e}")

        def on_split_clicked(b):
            global active_df
            with output_msg:
                output_msg.clear_output()
                try:
                    target_main = split_main_box.value.strip().lower()
                    variant = split_variant_box.value.strip().lower()
                    if not target_main or not variant:
                        print("⚠️ Please select a main form and type the variant to expel.")
                        return
                    match = active_df[active_df["Main form"].str.lower() == target_main]
                    if match.empty:
                        print("⚠️ Main term not found.")
                        return
                    target_idx = match.index[0]
                    current_forms = str(active_df.loc[target_idx, "Forms"]).split("|&|")
                    forms_dict = {}
                    for item in current_forms:
                        m = re.match(r"^(.*?)\s*\((\d+)\)$", item.strip())
                        if m:
                            forms_dict[m.group(1).strip().lower()] = (item.strip(), int(m.group(2)))
                        else:
                            forms_dict[item.strip().lower()] = (item.strip(), 1)
                    if variant not in forms_dict:
                        print(f"⚠️ Variant '{variant}' not found inside '{target_main}'. Available forms: {list(forms_dict.keys())}")
                        return
                    if len(forms_dict) <= 1:
                        print("⚠️ Cannot expel the only form in the term. Use 'Delete Term' instead.")
                        return
                    _, expelled_freq = forms_dict.pop(variant)
                    active_df.loc[target_idx, "Forms"] = "|&|".join([v[0] for v in forms_dict.values()])
                    active_df.loc[target_idx, "Frequency"] = max(1, active_df.loc[target_idx, "Frequency"] - expelled_freq)
                    new_row = active_df.loc[target_idx].copy()
                    new_row["Main form"] = variant
                    new_row["Forms"] = f"{variant} ({expelled_freq})"
                    new_row["Frequency"] = expelled_freq
                    active_df = pd.concat([active_df, pd.DataFrame([new_row])], ignore_index=True)
                    active_df = active_df.sort_values(by="Frequency", ascending=False).reset_index(drop=True)
                    _autosave_inline_edits()
                    update_widgets_state()
                    display_current_tables()
                    print(f"✂️ Form '{variant}' ({expelled_freq}) expelled from '{target_main}' and saved.")
                except Exception as e:
                    print(f"❌ Error during split: {e}")

        def on_drop_clicked(b):
            global active_df, hidden_bin_df
            with output_msg:
                output_msg.clear_output()
                try:
                    term_to_drop = noise_term_box.value.strip().lower()
                    if not term_to_drop:
                        print("⚠️ Invalid term to drop.")
                        return
                    match = active_df[active_df["Main form"].str.lower() == term_to_drop]
                    if match.empty:
                        print("⚠️ Term not found in active list.")
                        return
                    row_to_drop = match.iloc[0].copy()
                    row_to_drop["Action Reason"] = "Deleted (Noise)"
                    row_to_drop["Merged Into"] = "N/A"
                    hidden_bin_df = pd.concat([hidden_bin_df, pd.DataFrame([row_to_drop])], ignore_index=True)
                    active_df = active_df[active_df["Main form"].str.lower() != term_to_drop].reset_index(drop=True)
                    _autosave_inline_edits()
                    update_widgets_state()
                    display_current_tables()
                    print(f"🗑️ Term '{term_to_drop}' moved to hidden bin and saved.")
                except Exception as e:
                    print(f"❌ Error during drop: {e}")

        def on_restore_clicked(b):
            global active_df, hidden_bin_df
            with output_msg:
                output_msg.clear_output()
                try:
                    term_to_restore = restore_term_box.value.strip().lower()
                    if not term_to_restore:
                        print("⚠️ Select a valid hidden term to restore.")
                        return
                    match = hidden_bin_df[hidden_bin_df["Main form"].str.lower() == term_to_restore]
                    if match.empty:
                        print("⚠️ Hidden term not found.")
                        return
                    restored_row = match.iloc[0].copy().drop(["Action Reason", "Merged Into"])
                    active_df = pd.concat([active_df, pd.DataFrame([restored_row])], ignore_index=True)
                    active_df = active_df.sort_values(by="Frequency", ascending=False).reset_index(drop=True)
                    hidden_bin_df = hidden_bin_df[hidden_bin_df["Main form"].str.lower() != term_to_restore].reset_index(drop=True)
                    _autosave_inline_edits()
                    update_widgets_state()
                    display_current_tables()
                    print(f"♻️ Term '{term_to_restore}' restored and saved.")
                except Exception as e:
                    print(f"❌ Error during restore: {e}")

        def on_toggle_bin_clicked(b):
            global bin_visible
            bin_visible = not bin_visible
            if bin_visible:
                update_bin_content()
                bin_container.children = [
                    widgets.HTML("<hr><b>🗑️ Hidden Terms Bin:</b>"),
                    widgets.HBox([restore_term_box, restore_btn]),
                    bin_output,
                ]
            else:
                bin_container.children = []

        merge_btn.on_click(on_merge_clicked)
        split_btn.on_click(on_split_clicked)
        drop_btn.on_click(on_drop_clicked)
        restore_btn.on_click(on_restore_clicked)
        toggle_bin_btn.on_click(on_toggle_bin_clicked)

        inline_panel = widgets.VBox([
            widgets.HTML("<b>🔗 Synonym Merging:</b>"),
            widgets.HBox([term_to_merge_box, canonical_term_box, merge_btn]),
            widgets.HTML("<hr><b>✂️ Split / Expel Variant Form:</b>"),
            widgets.HBox([split_main_box, split_variant_box, split_btn]),
            widgets.HTML("<hr><b>🗑️ Noise Removal:</b>"),
            widgets.HBox([noise_term_box, drop_btn, toggle_bin_btn]),
            bin_container,
            output_msg,
            widgets.HTML("<hr><b>📋 Active Extracted Terms Preview:</b>"),
            pagination_controls,
            table_output,
        ])
        inline_acc = widgets.Accordion(children=[inline_panel])
        inline_acc.set_title(0, "🔧 Optional: Quick Inline Term Cleanup & Preview")
        inline_acc.selected_index = None
        display(inline_acc)
        display_current_tables()
    else:
        preview_out = widgets.Output()
        with preview_out:
            display(active_df.head(20))
        prev_acc = widgets.Accordion(children=[preview_out])
        prev_acc.set_title(0, f"🔍 Preview extracted terms (first 20 of {len(active_df):,})")
        prev_acc.selected_index = None
        display(prev_acc)

except Exception as error:
    print(f"❌ Error during Step 3 (Terms Extraction): {error}")
    import traceback
    traceback.print_exc()
