# @title 📊 Step 5 — Index Curated Terms
# @markdown Reconcile all lexical and semantic merges from your curation spreadsheet and index every curated term across the full corpus.

textual_fields = "text" # @param {type:"string"}
load_from_curation = True # @param {type:"boolean"}

# @markdown ---
# @markdown **⚙️ Advanced Matching Rules**
# [LS_ADVANCED_START] ⚙️ Advanced Matching Rules
word_boundaries = True # @param {type:"boolean"}
case_sensitive = False # @param {type:"boolean"}
one_occurrence_per_sentence = True # @param {type:"boolean"}
non_overlapping_longest_match = True # @param {type:"boolean"}
# [LS_ADVANCED_END]

# =========================================================
# EXECUTION LAYER
# =========================================================
import os
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, clear_output

print("🚀 Running Step 5 — Index Curated Terms...")

try:
    current_project_name = globals().get("lexiscape_project_name", "LexiScape_Session")
    curation_target_name = "LS_exports/ (Excel .xlsx & CSV)"

    # 1. Load Corpus Data
    df_corpus = lexiscape_load_parsed_corpus()

    # 2. Determine Terms Dataframe Source
    df_terms = None
    use_curation_source = load_from_curation

    if use_curation_source:
        print(f"🌐 Loading consolidated curated terms from {curation_target_name} ('{current_project_name}')...")
        df_terms = load_consolidated_terms(project_name=current_project_name)
        if df_terms is None or df_terms.empty:
            print(f"⚠️ No curated table found in {curation_target_name}. Falling back to extracted terms checkpoint...")
            use_curation_source = False

    if not use_curation_source or df_terms is None:
        ckpt_tsv = lexiscape_ckpt_path(f"{current_project_name}_extracted_terms_output.tsv")
        legacy_tsv = os.path.join("projects", current_project_name, "checkpoints", f"{current_project_name}_extracted_terms_output.tsv")
        if "active_df" in globals() and isinstance(active_df, pd.DataFrame):
            df_terms = active_df.copy()
            print("📥 Loaded active terms from session memory.")
        else:
            for cand in (ckpt_tsv, legacy_tsv, f"{current_project_name}_extracted_terms_output.tsv", "extracted_terms_output.tsv"):
                if os.path.exists(cand):
                    df_terms = pd.read_csv(cand, sep="\t")
                    print(f"📂 Loaded terms from checkpoint '{cand}'.")
                    break
        if df_terms is None or df_terms.empty:
            raise FileNotFoundError("Term list not found. Please run Step 3 (and optionally Step 4) first.")

    # 3. Build Document-Term Matrix
    occ_df, summary_df = build_advanced_document_term_matrix(
        corpus_df=df_corpus,
        terms_df=df_terms,
        textual_fields=textual_fields,
        word_boundaries=word_boundaries,
        case_sensitive=case_sensitive,
        one_occurrence_per_sentence=one_occurrence_per_sentence,
        tag_null_documents=False,
        non_overlapping_longest_match=non_overlapping_longest_match,
    )

    global current_terms_df, current_occ_df, local_hidden_bin, bin_vis, needs_reindex
    current_terms_df = summary_df.copy()
    current_occ_df = occ_df.copy()
    local_hidden_bin = pd.DataFrame(columns=current_terms_df.columns.tolist() + ["Action Reason", "Merged Into"])
    bin_vis = False
    needs_reindex = False

    page_size = 20
    current_page = [0]

    def _save_indexed_checkpoints():
        occ_path = lexiscape_ckpt_path(f"{current_project_name}_indexed_corpus_output.csv")
        terms_path = lexiscape_ckpt_path(f"{current_project_name}_curated_terms_final.tsv")
        current_occ_df.to_csv(occ_path, index=False)
        current_terms_df.to_csv(terms_path, sep="\t", index=False)
        return occ_path, terms_path

    saved_occ_path, saved_terms_path = _save_indexed_checkpoints()
    lexiscape_mark_step_done(5)
    matched_docs = int(current_occ_df["lexiscape_id"].nunique()) if not current_occ_df.empty else 0

    lexiscape_status_box(
        f"✅ Step 5 Complete — Indexed {len(current_terms_df):,} Curated Terms Across {matched_docs:,}/{len(df_corpus):,} Documents",
        f"<b>Document–Term Matrix:</b> <code>{saved_occ_path}</code> ({len(current_occ_df):,} document-term links)<br>"
        f"<b>Final Vocabulary:</b> <code>{saved_terms_path}</code>",
        next_step="Move to <b>Step 6 — Build, Visualize & Export Network</b>.",
    )

    if len(current_terms_df) <= 300:
        term_opts = list(current_terms_df["main form"].values)

        t_merge_box = widgets.Combobox(options=term_opts, description="Term to Merge:", placeholder="Search term...", style={"description_width": "initial"})
        t_target_box = widgets.Combobox(options=term_opts, description="Main Form (Target):", placeholder="Search target...", style={"description_width": "initial"})
        t_merge_btn = widgets.Button(description="🔗 Merge Synonyms", button_style="success")

        t_noise_box = widgets.Combobox(options=term_opts, description="Drop Noise:", placeholder="Search noise...", style={"description_width": "initial"})
        t_drop_btn = widgets.Button(description="🗑️ Delete Term", button_style="danger")

        t_restore_box = widgets.Combobox(options=[], description="Restore Term:", placeholder="Search hidden term...", style={"description_width": "initial"})
        t_restore_btn = widgets.Button(description="♻️ Restore Term", button_style="warning")

        t_reindex_btn = widgets.Button(description="🔄 Re-index Corpus & Save", button_style="info")
        t_toggle_bin = widgets.Button(description="📂 Toggle Hidden Bin", button_style="warning")

        prev_btn = widgets.Button(description="⬅️ Previous")
        next_btn = widgets.Button(description="Next ➡️")
        page_label = widgets.Label(value="Page 1")

        msg_out = widgets.Output()
        table_out = widgets.Output()
        bin_out = widgets.Output()
        bin_box = widgets.VBox([])

        def refresh_widgets():
            global current_terms_df, local_hidden_bin
            opts = list(current_terms_df["main form"].values)
            hidden_opts = list(local_hidden_bin["main form"].values) if not local_hidden_bin.empty else []
            t_merge_box.options = opts
            t_target_box.options = opts
            t_noise_box.options = opts
            t_restore_box.options = hidden_opts

        def update_local_bin_content():
            with bin_out:
                clear_output(wait=True)
                if not local_hidden_bin.empty:
                    display(local_hidden_bin[["main form", "frequency", "distinct number of documents", "Action Reason"]].head(20))
                else:
                    print("ℹ️ Local hidden bin is currently empty.")

        def display_tables():
            global current_terms_df, needs_reindex
            total_rows = len(current_terms_df)
            max_pages = max(1, (total_rows + page_size - 1) // page_size)
            if current_page[0] >= max_pages:
                current_page[0] = max_pages - 1
            if current_page[0] < 0:
                current_page[0] = 0

            start_idx = current_page[0] * page_size
            end_idx = start_idx + page_size

            display_cols = [c for c in ["main form", "forms", "frequency", "distinct number of documents"] if c in current_terms_df.columns]
            page_df = current_terms_df[display_cols].iloc[start_idx:end_idx]

            with table_out:
                clear_output(wait=True)
                if needs_reindex:
                    print("⚠️ Pending edits: click '🔄 Re-index Corpus Now' then '💾 Save Updated Checkpoints'.")
                display(page_df)

            page_label.value = f"Page {current_page[0] + 1} of {max_pages} (Total: {total_rows} terms)"

            if bin_vis:
                update_local_bin_content()

        def on_prev_clicked(b):
            if current_page[0] > 0:
                current_page[0] -= 1
                display_tables()

        def on_next_clicked(b):
            total_rows = len(current_terms_df)
            max_pages = (total_rows + page_size - 1) // page_size
            if current_page[0] < max_pages - 1:
                current_page[0] += 1
                display_tables()

        prev_btn.on_click(on_prev_clicked)
        next_btn.on_click(on_next_clicked)
        pagination_controls = widgets.HBox([prev_btn, page_label, next_btn])

        def on_merge(b):
            global current_terms_df, local_hidden_bin, needs_reindex
            with msg_out:
                clear_output()
                src = t_merge_box.value.strip().lower()
                tgt = t_target_box.value.strip().lower()
                if not src or not tgt or src == tgt:
                    print("⚠️ Select distinct valid terms.")
                    return

                main_lower = current_terms_df["main form"].astype(str).str.strip().str.lower()
                src_matches = current_terms_df[main_lower == src]
                tgt_matches = current_terms_df[main_lower == tgt]
                if src_matches.empty or tgt_matches.empty:
                    print("⚠️ Terms not found.")
                    return

                src_row = src_matches.iloc[0].copy()
                src_actual = src_row["main form"]
                tgt_idx = tgt_matches.index[0]
                tgt_actual = current_terms_df.loc[tgt_idx, "main form"]

                current_terms_df.loc[tgt_idx, "frequency"] += src_row["frequency"]
                current_terms_df.loc[tgt_idx, "forms"] = _merge_forms_strings(
                    current_terms_df.loc[tgt_idx, "forms"], src_row["forms"]
                )

                src_row["Action Reason"] = "Merged (Post-Index)"
                src_row["Merged Into"] = tgt_actual
                local_hidden_bin = pd.concat([local_hidden_bin, pd.DataFrame([src_row])], ignore_index=True)
                current_terms_df = current_terms_df[main_lower != src].reset_index(drop=True)
                needs_reindex = True
                refresh_widgets()
                display_tables()
                print(f"✅ Merged '{src_actual}' into '{tgt_actual}' (pending re-index).")
                t_merge_box.value = ""
                t_target_box.value = ""

        def on_drop(b):
            global current_terms_df, local_hidden_bin, needs_reindex
            with msg_out:
                clear_output()
                term_drop = t_noise_box.value.strip().lower()
                if not term_drop:
                    print("⚠️ Invalid term to drop.")
                    return

                main_lower = current_terms_df["main form"].astype(str).str.strip().str.lower()
                matches = current_terms_df[main_lower == term_drop]
                if matches.empty:
                    print("⚠️ Invalid term to drop.")
                    return

                row_drop = matches.iloc[0].copy()
                actual_drop = row_drop["main form"]
                row_drop["Action Reason"] = "Deleted (Post-Index)"
                row_drop["Merged Into"] = "N/A"
                local_hidden_bin = pd.concat([local_hidden_bin, pd.DataFrame([row_drop])], ignore_index=True)
                current_terms_df = current_terms_df[main_lower != term_drop].reset_index(drop=True)
                needs_reindex = True
                refresh_widgets()
                display_tables()
                print(f"🗑️ Moved '{actual_drop}' to hidden bin (pending re-index).")
                t_noise_box.value = ""

        def on_restore(b):
            global current_terms_df, local_hidden_bin, needs_reindex
            with msg_out:
                clear_output()
                term_res = t_restore_box.value.strip().lower()
                if not term_res or local_hidden_bin.empty:
                    print("⚠️ Select valid hidden term.")
                    return

                bin_lower = local_hidden_bin["main form"].astype(str).str.strip().str.lower()
                matches = local_hidden_bin[bin_lower == term_res]
                if matches.empty:
                    print("⚠️ Select valid hidden term.")
                    return

                res_row = matches.iloc[0].copy()
                actual_res = res_row["main form"]
                res_row = res_row.drop(["Action Reason", "Merged Into"], errors="ignore")
                current_terms_df = pd.concat([current_terms_df, pd.DataFrame([res_row])], ignore_index=True)
                current_terms_df = current_terms_df.sort_values(by="frequency", ascending=False).drop_duplicates(subset=["main form"]).reset_index(drop=True)
                local_hidden_bin = local_hidden_bin[bin_lower != term_res].reset_index(drop=True)
                needs_reindex = True
                refresh_widgets()
                display_tables()
                print(f"♻️ Restored '{actual_res}' (pending re-index).")
                t_restore_box.value = ""

        def on_reindex_clicked(b):
            global current_terms_df, current_occ_df, df_corpus, needs_reindex
            with msg_out:
                clear_output()
                print("🔄 Re-indexing corpus with updated terms...")
                current_occ_df, summary_df = build_advanced_document_term_matrix(
                    corpus_df=df_corpus,
                    terms_df=current_terms_df,
                    textual_fields=textual_fields,
                    word_boundaries=word_boundaries,
                    case_sensitive=case_sensitive,
                    one_occurrence_per_sentence=one_occurrence_per_sentence,
                    tag_null_documents=False,
                    non_overlapping_longest_match=non_overlapping_longest_match,
                )
                current_terms_df = summary_df.copy()
                needs_reindex = False
                occ_p, terms_p = _save_indexed_checkpoints()
                refresh_widgets()
                display_tables()
                print(f"✅ Corpus re-indexed and automatically saved: '{occ_p}' & '{terms_p}'.")

        def on_toggle_bin(b):
            global bin_vis
            bin_vis = not bin_vis
            if bin_vis:
                update_local_bin_content()
                bin_box.children = [
                    widgets.HTML("<hr><b>🗑️ Local Hidden Bin:</b>"),
                    widgets.HBox([t_restore_box, t_restore_btn]),
                    bin_out,
                ]
            else:
                bin_box.children = []

        t_merge_btn.on_click(on_merge)
        t_drop_btn.on_click(on_drop)
        t_restore_btn.on_click(on_restore)
        t_reindex_btn.on_click(on_reindex_clicked)
        t_toggle_bin.on_click(on_toggle_bin)

        post_edit_panel = widgets.VBox([
            widgets.HTML("<b>🔗 Post-Indexing Synonym Merge:</b>"),
            widgets.HBox([t_merge_box, t_target_box, t_merge_btn]),
            widgets.HTML("<hr><b>🗑️ Post-Indexing Noise Removal:</b>"),
            widgets.HBox([t_noise_box, t_drop_btn]),
            widgets.HTML("<hr>"),
            widgets.HBox([t_reindex_btn, t_toggle_bin]),
            bin_box,
            msg_out,
            widgets.HTML("<hr><b>📋 Indexed Terms Preview:</b>"),
            pagination_controls,
            table_out,
        ])
        post_accordion = widgets.Accordion(children=[post_edit_panel])
        post_accordion.set_title(0, "🔧 Optional: Fine-Tune Indexed Terms & Re-index")
        post_accordion.selected_index = None
        display(post_accordion)
        display_tables()
    else:
        preview_out = widgets.Output()
        with preview_out:
            display(current_terms_df.head(20))
        prev_acc = widgets.Accordion(children=[preview_out])
        prev_acc.set_title(0, f"🔍 Preview indexed vocabulary (first 20 of {len(current_terms_df)} terms)")
        prev_acc.selected_index = None
        display(prev_acc)

except Exception as error:
    print(f"❌ Error during Step 5 (Index Curated Terms): {error}")
    import traceback
    traceback.print_exc()
