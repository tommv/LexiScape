# @title 🧩 Step 4 — Cluster Terms Semantically
# @markdown **▶ RUN THIS CELL TO LOAD THE USER PANEL** — Group your curated vocabulary into 3 complementary tiers (Synonyms → Conceptual Neighborhoods → Macro-Topics) and automatically export the color-coded curation spreadsheet (`02_Semantic_Clusters`) to `LS_exports/`.

import os
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output

try:
    df_input = None
    current_project_name = globals().get("lexiscape_project_name", "LexiScape_Session")
    curation_target_name = "LS_exports/ (Excel .xlsx & CSV)"

    # 1. Reuse curated terms already verified by lexiscape_require_step_ready(4) (or load fresh)
    df_input = globals().get("_lexiscape_step4_curated_df")
    if df_input is None or df_input.empty:
        print(f"📂 Checking {curation_target_name} for curated terms ('{current_project_name}' → '01_Lexical_Curation')...")
        df_input = load_lexical_curation(project_name=current_project_name)

    if df_input is None or df_input.empty:
        raise FileNotFoundError(
            f"No saved lexical curation choices found in {curation_target_name} ('01_Lexical_Curation')."
        )

    # =========================================================
    # SOFT ADVISORY FOR LARGE VOCABULARIES (> 1,000 TERMS)
    # =========================================================
    large_vocab_banner = []
    if len(df_input) > 1000:
        gpu_hint = (
            " On Google Colab, a <b>T4 GPU</b> runtime is strongly recommended for encoding >1,000 terms."
            if globals().get("LEXISCAPE_RUNTIME") == "colab"
            else ""
        )
        large_vocab_banner = [
            widgets.HTML(
                f"<div style='background:#fffbeb;border-left:4px solid #d97706;padding:10px 14px;"
                f"border-radius:6px;font-family:sans-serif;margin-bottom:10px;'>"
                f"<div style='font-weight:700;font-size:13.5px;color:#92400e;'>"
                f"⚠️ Large Vocabulary Advisory ({len(df_input):,} curated terms)</div>"
                f"<div style='font-size:12.5px;color:#374151;margin-top:3px;line-height:1.45;'>"
                f"You can proceed freely—there is no hard cap—but note that reviewing more than <b>1,000 terms</b> "
                f"in <code>02_Semantic_Clusters</code> takes more curation effort and can make the Step 6 network "
                f"visually dense.{gpu_hint}</div></div>"
            )
        ]

    # --- Primary Controls (all oriented: ← looser | stricter →) ---
    def _with_dir_hint(slider_widget, left_lbl="looser", right_lbl="stricter"):
        return widgets.HBox(
            [
                slider_widget,
                widgets.HTML(
                    f"<span style='font-size:11.5px;color:#64748b;white-space:nowrap;margin-left:8px;'>"
                    f"← {left_lbl} &nbsp;|&nbsp; {right_lbl} →</span>"
                ),
            ],
            layout=widgets.Layout(align_items="center"),
        )

    agglom_sim_slider = widgets.FloatSlider(
        value=0.95, min=0.70, max=0.98, step=0.01, readout_format=".2f",
        description="L1 Min Cosine Sim:",
        style={"description_width": "175px"},
        layout=widgets.Layout(width="460px"),
    )
    cosine_sim_slider = widgets.FloatSlider(
        value=0.93, min=0.70, max=0.98, step=0.01, readout_format=".2f",
        description="L2 Min Cosine Sim:",
        style={"description_width": "175px"},
        layout=widgets.Layout(width="460px"),
    )
    louvain_res_slider = widgets.FloatSlider(
        value=3.5, min=0.2, max=6.0, step=0.1, readout_format=".1f",
        description="L2 Louvain Resolution:",
        style={"description_width": "175px"},
        layout=widgets.Layout(width="460px"),
    )
    bt_min_cluster_slider = widgets.SelectionSlider(
        options=list(range(25, 1, -1)),
        value=5,
        description="L3 Min Topic Size:",
        style={"description_width": "175px"},
        layout=widgets.Layout(width="460px"),
    )
    bt_reduce_outliers_cb = widgets.Checkbox(
        value=True,
        description="Reassign BERTopic outliers (-1) to nearest macro-topic",
        indent=False,
        style={"description_width": "initial"},
    )

    # --- Secondary Controls inside collapsed Advanced Tuning accordion ---
    agglom_linkage_dropdown = widgets.Dropdown(
        options=["complete", "average"],
        value="complete",
        description="L1 Linkage Method:",
        style={"description_width": "210px"},
        layout=widgets.Layout(width="420px"),
    )
    umap_neighbors_slider = widgets.IntSlider(
        value=4, min=2, max=15, step=1,
        description="L2 Semantic Neighbors (KNN):",
        style={"description_width": "210px"},
        layout=widgets.Layout(width="480px"),
    )
    bt_neighbors_slider = widgets.IntSlider(
        value=12, min=3, max=30, step=1,
        description="L3 UMAP Neighbors:",
        style={"description_width": "210px"},
        layout=widgets.Layout(width="480px"),
    )

    adv_accordion = widgets.Accordion(
        children=[
            widgets.VBox([
                agglom_linkage_dropdown,
                _with_dir_hint(umap_neighbors_slider, left_lbl="local / stricter", right_lbl="broader"),
                _with_dir_hint(bt_neighbors_slider, left_lbl="local / stricter", right_lbl="broader"),
            ])
        ],
        layout=widgets.Layout(margin="8px 0 6px 0"),
    )
    adv_accordion.set_title(0, "⚙️ Advanced Tuning (Linkage, L2 Semantic Neighbors & UMAP)")
    adv_accordion.selected_index = None

    # --- Single Action Button (Runs clustering AND auto-exports curation spreadsheet) ---
    run_btn = widgets.Button(
        description="▶ Run 3-Tier Clustering & Export",
        button_style="success",
        layout=widgets.Layout(width="280px", height="38px"),
    )

    output_area = widgets.Output()
    preview_table = widgets.HTML()
    global clusters_df
    clusters_df = None

    def update_preview():
        if clusters_df is not None:
            preview_table.value = (
                "<br><b>📋 3-Tier Clusters Preview (First 15 Terms):</b><br>"
                + clusters_df.head(15).to_html(classes="dataframe", border=0, index=False)
            )
        else:
            preview_table.value = (
                f"<p style='color: #6b7280; font-style: italic;'>Loaded {len(df_input):,} curated terms. "
                "Adjust any tier threshold below and click <b>'▶ Run 3-Tier Clustering & Export'</b>.</p>"
            )

    def handle_run(b):
        global clusters_df
        run_btn.disabled = True
        run_btn.description = "Clustering & Exporting..."
        try:
            with output_area:
                output_area.clear_output()
                print(f"⏳ Running 3-tier semantic clustering on {len(df_input):,} terms...", flush=True)
                emb_dir = lexiscape_embeddings_dir()
                cp_path = lexiscape_ckpt_path(f"{current_project_name}_semantic_clusters_checkpoint.tsv")

                clusters_df = run_multilevel_clustering(
                    df=df_input,
                    text_column="Main form",
                    model_name="intfloat/multilingual-e5-large-instruct",
                    agglom_min_cosine_sim=agglom_sim_slider.value,
                    agglom_linkage=agglom_linkage_dropdown.value,
                    umap_n_neighbors=umap_neighbors_slider.value,
                    min_cosine_sim=cosine_sim_slider.value,
                    louvain_resolution=louvain_res_slider.value,
                    bertopic_umap_neighbors=bt_neighbors_slider.value,
                    bertopic_min_cluster_size=bt_min_cluster_slider.value,
                    bertopic_reduce_outliers=bt_reduce_outliers_cb.value,
                    embeddings_path=emb_dir,
                    checkpoint_paths=[cp_path],
                )
                update_preview()

                # Automatically export sorted, color-coded 02_Semantic_Clusters curation table
                print(f"📤 Automatically exporting '02_Semantic_Clusters' ({curation_target_name})...", flush=True)
                dest = export_semantic_clusters(
                    clusters_df,
                    project_name=current_project_name,
                    export_xlsx=True,
                )
                lexiscape_mark_step_done(4)
                if dest:
                    dest_dir = os.path.dirname(str(dest))
                    xlsx_name = f"LexiScape_{current_project_name}.xlsx"
                    link_html = (
                        f"<code>{os.path.join(dest_dir, xlsx_name)}</code> or <code>{dest}</code> "
                        "(edit either file — LexiScape automatically detects and loads whichever one you edited)"
                    )
                    colab_edit_tip = (
                        f"<br><i>💡 Tip (Google Drive): Double-click <code>{xlsx_name}</code> inside <code>LS_exports/</code> in Google Drive to review the color-coded <code>02_Semantic_Clusters</code> tab directly in Google Sheets.</i>"
                        if LEXISCAPE_RUNTIME == "colab"
                        else ""
                    )
                    lexiscape_status_box(
                        f"✅ Step 4 Complete — Clustered {len(clusters_df):,} Terms & Exported Curation Table",
                        f"<b>Location:</b> {link_html}<br>"
                        "Review <b>02_Semantic_Clusters</b> (sorted by L3 → L2 → L1). "
                        f"To merge near-synonyms into one canonical term, type the target term in column B (<b>Target Canonical Form (Final Merge)</b>) and save.{colab_edit_tip}",
                        next_step="Once you finish any optional merges (or tweak sliders above and re-run — embeddings are cached so re-runs take <1s!), move to <b>Step 5 — Index Curated Terms</b>.",
                    )
                else:
                    lexiscape_status_box(
                        f"✅ 3-Tier Clustering Complete ({len(clusters_df):,} terms)",
                        f"Checkpoint saved to <code>{cp_path}</code>. (Automatic spreadsheet export returned no destination; check messages above.)",
                        next_step="Move to <b>Step 5 — Index Curated Terms</b>.",
                        tone="warning",
                    )
        except Exception as run_err:
            with output_area:
                print(f"❌ Clustering failed: {run_err}", flush=True)
                import traceback
                traceback.print_exc()
        finally:
            run_btn.disabled = False
            run_btn.description = "▶ Run 3-Tier Clustering & Export"

    run_btn.on_click(handle_run)

    header_box = widgets.HTML(f"""
    <div style='background: #eff6ff; border-left: 4px solid #2563eb; padding: 10px 14px; border-radius: 6px; font-family: sans-serif; margin-bottom: 10px;'>
        <div style='font-weight: 700; font-size: 14px; color: #1e3a8a;'>🧩 3-Tier Semantic Clustering — {len(df_input):,} Curated Terms Ready</div>
        <div style='font-size: 12.5px; color: #374151; margin-top: 2px;'>
            Computes strict synonyms (L1), meso-level conceptual neighborhoods (L2), and macro-topics (L3) on cached multilingual embeddings, and automatically exports <code>02_Semantic_Clusters</code>.
        </div>
    </div>
    """)

    _intro_html = globals().get("LEXISCAPE_PANEL_INTRO_HTML", "")
    _cluster_items = (
        ([widgets.HTML(_intro_html)] if _intro_html else [])
        + [header_box]
        + large_vocab_banner
        + [
            widgets.HTML("<b>🔬 Level 1 — Fine (Strict Synonyms)</b><br><span style='font-size:12px;color:#4b5563;'>Groups near-identical phrasings via Agglomerative Cosine Hierarchy; unique terms become <code>Singleton</code>.</span>"),
            _with_dir_hint(agglom_sim_slider),
            widgets.HTML("<hr style='margin: 8px 0; border:none; border-top:1px solid #e5e7eb;'>"),
            widgets.HTML("<b>📊 Level 2 — Meso (Conceptual Neighborhoods)</b><br><span style='font-size:12px;color:#4b5563;'>Links closely related concepts in a semantic similarity graph via Cosine-KNN + Louvain.</span>"),
            _with_dir_hint(cosine_sim_slider),
            _with_dir_hint(louvain_res_slider),
            widgets.HTML("<hr style='margin: 8px 0; border:none; border-top:1px solid #e5e7eb;'>"),
            widgets.HTML("<b>🌐 Level 3 — Coarse (Macro-Topics)</b><br><span style='font-size:12px;color:#4b5563;'>Discovers broad overarching themes across your vocabulary via tuned BERTopic.</span>"),
            _with_dir_hint(bt_min_cluster_slider),
            bt_reduce_outliers_cb,
            adv_accordion,
            widgets.HTML("<hr style='margin: 8px 0; border:none; border-top:1px solid #e5e7eb;'>"),
            run_btn,
            output_area,
            preview_table,
        ]
    )
    ui_panel = widgets.VBox(
        _cluster_items,
        layout=widgets.Layout(
            border="1px solid #d0d7de",
            border_radius="8px",
            padding="12px 16px",
            background="#f8fafc",
            max_width="760px",
        ),
    )

    display(ui_panel)
    update_preview()

except Exception as err:
    print(f"❌ Error setting up Step 4 dashboard: {err}")
    import traceback
    traceback.print_exc()
