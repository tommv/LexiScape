# @title 🌐 Step 6 — Build, Visualize & Export Network
# @markdown **▶ RUN THIS CELL TO LOAD THE USER PANEL** — Build a socio-semantic Bipartite or Term–Term network, explore it interactively right inside this cell, and export Gephi `.gexf`, `.csv`, and standalone `.html` files to `LS_exports/`.

# =========================================================
# EXECUTION & INTERACTIVE CONFIGURATION LAYER
# =========================================================
import os
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, clear_output, FileLink

try:
    current_project_name = globals().get("lexiscape_project_name", "LexiScape_Session")
    dynamic_spreadsheet_title = f"LexiScape_{current_project_name}"

    # 1. Load parsed corpus (including any external metadata attached in Step 2)
    try:
        df_corpus = lexiscape_load_parsed_corpus()
    except FileNotFoundError:
        df_corpus = pd.DataFrame()

    column_options = list(df_corpus.columns) if not df_corpus.empty else ["No columns found - Run Step 2 first"]

    if "doc_code" in column_options:
        default_primary_col = "doc_code"
    elif "lexiscape_id" in column_options:
        default_primary_col = "lexiscape_id"
    else:
        default_primary_col = column_options[0] if column_options else None

    # 2. Load indexed term checkpoints
    ckpt_occ = lexiscape_ckpt_path(f"{current_project_name}_indexed_corpus_output.csv")
    ckpt_terms = lexiscape_ckpt_path(f"{current_project_name}_curated_terms_final.tsv")
    legacy_occ = os.path.join("projects", current_project_name, "checkpoints", f"{current_project_name}_indexed_corpus_output.csv")
    legacy_terms = os.path.join("projects", current_project_name, "checkpoints", f"{current_project_name}_curated_terms_final.tsv")

    if "current_occ_df" in globals() and "current_terms_df" in globals():
        df_occ = current_occ_df.copy()
        df_terms = current_terms_df.copy()
    elif os.path.exists(ckpt_occ) and os.path.exists(ckpt_terms):
        df_occ = pd.read_csv(ckpt_occ)
        df_terms = pd.read_csv(ckpt_terms, sep="\t")
    elif os.path.exists(legacy_occ) and os.path.exists(legacy_terms):
        df_occ = pd.read_csv(legacy_occ)
        df_terms = pd.read_csv(legacy_terms, sep="\t")
    elif os.path.exists("indexed_corpus_output.csv") and os.path.exists("curated_terms_final.tsv"):
        df_occ = pd.read_csv("indexed_corpus_output.csv")
        df_terms = pd.read_csv("curated_terms_final.tsv", sep="\t")
    else:
        raise FileNotFoundError("Indexed checkpoints not found. Please run Step 5 (Index Curated Terms) first.")

    if not df_occ.empty and "term" in df_occ.columns:
        df_occ = df_occ[df_occ["term"] != "__NO_TERM__"].copy()

    # ---------------------------------------------------------
    # SECTION 1: NETWORK STRUCTURE
    # ---------------------------------------------------------
    net_type_widget = widgets.Dropdown(
        options=["Bipartite (two node types)", "Standard (one node type)"],
        value="Bipartite (two node types)",
        description="Network Type:",
        style={"description_width": "210px"},
        layout=widgets.Layout(width="480px"),
    )

    primary_col_widget = widgets.Dropdown(
        options=column_options,
        value=default_primary_col,
        description="Second Partition Column:",
        style={"description_width": "210px"},
        layout=widgets.Layout(width="480px"),
    )

    attr_options = [c for c in column_options if c != "text" and not c.startswith("No columns found")]
    label_col_options = [("(Same as Second Partition Column)", "")] + [(c, c) for c in attr_options]
    label_col_widget = widgets.Dropdown(
        options=label_col_options,
        value="",
        description="Second Partition Label:",
        style={"description_width": "210px"},
        layout=widgets.Layout(width="480px"),
    )

    attr_cols_widget = widgets.SelectMultiple(
        options=attr_options,
        value=(),
        rows=min(7, max(3, len(attr_options))),
        description="Second Partition Attributes:",
        style={"description_width": "210px"},
        layout=widgets.Layout(width="480px"),
    )
    select_all_attrs_btn = widgets.Button(description="Select All", layout=widgets.Layout(width="105px"))
    clear_attrs_btn = widgets.Button(description="Clear", layout=widgets.Layout(width="85px"))

    def _on_select_all_attrs(_b):
        attr_cols_widget.value = tuple(attr_options)

    def _on_clear_attrs(_b):
        attr_cols_widget.value = ()

    select_all_attrs_btn.on_click(_on_select_all_attrs)
    clear_attrs_btn.on_click(_on_clear_attrs)

    bipartite_container = widgets.VBox([
        primary_col_widget,
        widgets.HTML("<small style='color:#4b5563;'><i>First partition is your curated terms; edges are directed from Second Partition → Terms.</i></small>"),
        label_col_widget,
        widgets.HTML("<small style='color:#4b5563;'><i>Metadata column supplying visible node labels for documents / second-partition nodes.</i></small>"),
        widgets.HBox([attr_cols_widget, widgets.VBox([select_all_attrs_btn, clear_attrs_btn], layout=widgets.Layout(margin="0 0 0 6px"))]),
        widgets.HTML("<small style='color:#4b5563;'><i>Optional: attach extra metadata columns as node attributes (for Gephi & Viewer Color-By).</i></small>"),
    ])
    bipartite_container.layout.display = "flex"

    def on_net_type_change(change):
        if "Bipartite" in change["new"] or "two node" in change["new"].lower():
            bipartite_container.layout.display = "flex"
        else:
            bipartite_container.layout.display = "none"

    net_type_widget.observe(on_net_type_change, names="value")

    # ---------------------------------------------------------
    # SECTION 2: EDGE WEIGHTING & GRAPH DENSITY
    # ---------------------------------------------------------
    weight_metric_widget = widgets.Dropdown(
        options=[
            ("Positive NPMI (normalized)", "npmi"),
            ("Positive Dunning G2", "g2"),
            ("Positive Chi-squared (Cortext)", "chi2"),
            ("Raw Frequency (occurrences)", "raw_frequency"),
        ],
        value="npmi",
        description="Edge Weight Metric:",
        style={"description_width": "210px"},
        layout=widgets.Layout(width="480px"),
    )

    target_density_widget = widgets.FloatSlider(
        value=5.0, min=0.5, max=30.0, step=0.5, readout_format=".1f",
        description="Target Density (% terms/node):",
        style={"description_width": "210px"},
        layout=widgets.Layout(width="500px"),
    )

    keep_all_pos_checkbox = widgets.Checkbox(
        value=False,
        description="Keep all positive edges (disable density pruning)",
        indent=False,
        style={"description_width": "initial"},
    )

    def on_keep_all_change(change):
        target_density_widget.disabled = bool(change["new"])

    keep_all_pos_checkbox.observe(on_keep_all_change, names="value")

    # ---------------------------------------------------------
    # SECTION 3: LAYOUT & DISPLAY (COLLAPSIBLE ADVANCED ACCORDION)
    # ---------------------------------------------------------
    fa2_scaling_widget = widgets.FloatSlider(
        value=2.0, min=0.5, max=10.0, step=0.5, readout_format=".1f",
        description="FA2 Scaling Ratio (LinLog):",
        style={"description_width": "210px"},
        layout=widgets.Layout(width="480px"),
    )
    term_color_picker = widgets.ColorPicker(
        concise=False,
        description="Term Node Color:",
        value="#AAAAAA",
        style={"description_width": "210px"},
        layout=widgets.Layout(width="340px"),
    )
    doc_color_picker = widgets.ColorPicker(
        concise=False,
        description="Document Node Color:",
        value="#4F90F3",
        style={"description_width": "210px"},
        layout=widgets.Layout(width="340px"),
    )
    inline_viz_checkbox = widgets.Checkbox(
        value=True,
        description="Render interactive network viewer inline & save standalone .html",
        indent=False,
        style={"description_width": "initial"},
    )
    gexf_checkbox = widgets.Checkbox(
        value=True,
        description="Export Gephi / Gephi Lite .gexf file",
        indent=False,
        style={"description_width": "initial"},
    )

    layout_adv_acc = widgets.Accordion(
        children=[
            widgets.VBox([
                fa2_scaling_widget,
                term_color_picker,
                doc_color_picker,
                inline_viz_checkbox,
                gexf_checkbox,
            ])
        ],
        layout=widgets.Layout(margin="8px 0 6px 0"),
    )
    layout_adv_acc.set_title(0, "🎨 Layout & Display Options (FA2 Scaling, Colors & Export Formats)")
    layout_adv_acc.selected_index = None

    run_btn = widgets.Button(
        description="▶ Build, Visualize & Export Network",
        button_style="success",
        layout=widgets.Layout(width="300px", height="38px", margin="6px 0 4px 0"),
    )
    out_msg = widgets.Output()
    graph_out = widgets.Output()
    preview_out = widgets.Output()
    download_out = widgets.Output()

    def process_and_display(b):
        run_btn.disabled = True
        run_btn.description = "Building network..."
        try:
            with out_msg:
                clear_output(wait=True)
                net_type = net_type_widget.value
                primary_col = primary_col_widget.value
                label_col = label_col_widget.value or None
                weight_metric = weight_metric_widget.value
                target_density = 100.0 if keep_all_pos_checkbox.value else float(target_density_widget.value)
                fa2_scaling = float(fa2_scaling_widget.value)
                term_col_hex = str(term_color_picker.value or "#AAAAAA")
                doc_col_hex = str(doc_color_picker.value or "#4F90F3")
                show_inline_viz = bool(inline_viz_checkbox.value)
                export_gexf = bool(gexf_checkbox.value)

                if "Bipartite" in net_type or "two node" in net_type.lower():
                    if df_corpus.empty:
                        print("❌ Parsed corpus not found. Run Step 2 (Load Corpus & Attach Metadata) first.")
                        return
                    if not primary_col or primary_col.startswith("No columns found"):
                        print("❌ Please select a valid column for the second partition.")
                        return

                    nodes_df, edges_df = generate_bipartite_network(
                        occ_df=df_occ,
                        terms_df=df_terms,
                        corpus_df=df_corpus,
                        primary_col=primary_col,
                        min_term_freq=1,
                        min_edge_weight=0.0,
                        spreadsheet_title=dynamic_spreadsheet_title,
                        project_name=current_project_name,
                        metadata_attr_cols=list(attr_cols_widget.value),
                        edge_weight_metric=weight_metric,
                        target_density_pct=target_density,
                        label_col=label_col,
                        fa2_scaling_ratio=fa2_scaling,
                        term_color=term_col_hex,
                        document_color=doc_col_hex,
                    )
                    prefix = f"{current_project_name}_gephi_bipartite"
                else:
                    total_docs = (
                        int(df_corpus["lexiscape_id"].nunique())
                        if (not df_corpus.empty and "lexiscape_id" in df_corpus.columns)
                        else None
                    )
                    nodes_df, edges_df = generate_standard_network(
                        occ_df=df_occ,
                        terms_df=df_terms,
                        min_term_freq=1,
                        min_edge_weight=0.0,
                        spreadsheet_title=dynamic_spreadsheet_title,
                        project_name=current_project_name,
                        edge_weight_metric=weight_metric,
                        target_density_pct=target_density,
                        total_docs=total_docs,
                        fa2_scaling_ratio=fa2_scaling,
                        term_color=term_col_hex,
                    )
                    prefix = f"{current_project_name}_gephi_standard"

                if nodes_df.empty or edges_df.empty:
                    print(
                        f"⚠️ Resulting network has {len(nodes_df)} nodes and {len(edges_df)} edges "
                        f"(Target Density={target_density}%). Try raising Target Density or keeping all positive edges."
                    )

                nodes_filename = lexiscape_export_path(f"{prefix}_nodes.csv")
                edges_filename = lexiscape_export_path(f"{prefix}_edges.csv")
                nodes_df.to_csv(nodes_filename, index=False)
                edges_df.to_csv(edges_filename, index=False)

                saved_list = [f"<code>{os.path.basename(nodes_filename)}</code>", f"<code>{os.path.basename(edges_filename)}</code>"]

                gexf_filename = None
                if export_gexf:
                    gexf_filename = lexiscape_export_path(f"{prefix}_network.gexf")
                    export_network_to_gexf(nodes_df, edges_df, filename=gexf_filename)
                    saved_list.append(f"<code>{os.path.basename(gexf_filename)}</code>")

                html_filename = None
                if not nodes_df.empty:
                    html_filename = lexiscape_export_path(f"{prefix}_network.html")
                    export_network_to_html(
                        nodes_df,
                        edges_df,
                        filename=html_filename,
                        fa2_scaling_ratio=fa2_scaling,
                    )
                    saved_list.append(f"<code>{os.path.basename(html_filename)}</code>")

                exports_folder = globals().get("lexiscape_exports_dir") or os.path.dirname(nodes_filename)
                lexiscape_mark_step_done(6)
                lexiscape_status_box(
                    f"✅ Step 6 Complete — Network Built ({len(nodes_df):,} nodes · {len(edges_df):,} edges)",
                    f"<b>Mode:</b> {net_type} &nbsp;|&nbsp; <b>Weight:</b> {weight_metric.upper()}<br>"
                    f"<b>Saved to <code>{exports_folder}</code>:</b> {', '.join(saved_list)}",
                    next_step="Explore your network interactively below (adjust Node Size, Edge Opacity, Label Density, run <b>Label Adjust</b>, or click <b>Save PNG</b> / <b>Save SVG</b>), or open the <code>.gexf</code> file in Gephi / Gephi Lite.",
                )

                with graph_out:
                    clear_output(wait=True)
                    if show_inline_viz and not nodes_df.empty:
                        try:
                            display(
                                render_inline_network_html(
                                    nodes_df,
                                    edges_df,
                                    height=680,
                                    title=f"{current_project_name} ({net_type})",
                                )
                            )
                        except Exception as viz_err:
                            print(f"⚠️ Could not render inline network viewer: {viz_err}")

                with download_out:
                    clear_output(wait=True)
                    display(widgets.HTML("<b>📥 Direct File Links:</b>"))
                    display(FileLink(nodes_filename, result_html_prefix="🔗 Nodes CSV: "))
                    display(FileLink(edges_filename, result_html_prefix="🔗 Edges CSV: "))
                    if export_gexf and gexf_filename:
                        display(FileLink(gexf_filename, result_html_prefix="🔗 Gephi / Gephi Lite GEXF: "))
                    if html_filename:
                        display(FileLink(html_filename, result_html_prefix="🔗 Standalone Interactive HTML: "))

                with preview_out:
                    clear_output(wait=True)
                    print("--- Nodes Preview (first 5) ---")
                    display(nodes_df.head(5))
                    print("--- Edges Preview (first 5) ---")
                    display(edges_df.head(5))
        except Exception as e:
            with out_msg:
                print(f"❌ Error during Step 6 network generation: {e}")
                import traceback
                traceback.print_exc()
        finally:
            run_btn.disabled = False
            run_btn.description = "▶ Build, Visualize & Export Network"

    run_btn.on_click(process_and_display)

    preview_acc = widgets.Accordion(children=[preview_out])
    preview_acc.set_title(0, "📋 Inspect Nodes & Edges Tables (Preview)")
    preview_acc.selected_index = None

    _intro_html = globals().get("LEXISCAPE_PANEL_INTRO_HTML", "")
    _net_items = ([widgets.HTML(_intro_html)] if _intro_html else []) + [
        widgets.HTML("<b>📌 1. Network Structure</b>"),
        net_type_widget,
        bipartite_container,
        widgets.HTML("<hr style='margin: 10px 0; border:none; border-top:1px solid #e5e7eb;'>"),
        widgets.HTML("<b>⚖️ 2. Edge Weighting & Graph Density</b>"),
        weight_metric_widget,
        target_density_widget,
        widgets.HTML("<small style='color:#4b5563;'><i>Target % of curated terms connected on average to each document/category (or to each term in one-mode). Threshold is computed automatically.</i></small>"),
        keep_all_pos_checkbox,
        layout_adv_acc,
        run_btn,
    ]
    config_card = widgets.VBox(
        _net_items,
        layout=widgets.Layout(
            border="1px solid #d0d7de",
            border_radius="8px",
            padding="12px 16px",
            background="#f8fafc",
            max_width="760px",
        ),
    )

    display(widgets.VBox([config_card, out_msg, graph_out, download_out, preview_acc]))

except Exception as error:
    print(f"❌ Error initializing Step 6 panel: {error}")
    import traceback
    traceback.print_exc()
