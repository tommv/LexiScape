"""Config-driven local pipeline orchestrator for LexiScape."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from lexiscape.clustering import run_multilevel_clustering
from lexiscape.config import LexiScapeConfig
from lexiscape.curation.local_backend import LocalCsvExcelBackend, _backup_if_exists
from lexiscape.extraction import run_terms_extraction
from lexiscape.indexing import build_advanced_document_term_matrix
from lexiscape.network import (
    export_network_to_gexf,
    export_network_to_html,
    generate_bipartite_network,
    generate_standard_network,
    merge_corpus_metadata,
)
from lexiscape.parsing import parse_corpus_file


def make_local_backend(cfg: LexiScapeConfig) -> LocalCsvExcelBackend:
    return LocalCsvExcelBackend(
        projects_root=str(cfg.paths.root_dir),
        csv_delimiter=cfg.curation.csv_delimiter,
        export_xlsx=cfg.curation.export_xlsx,
        source_preference=cfg.curation.source_preference,
        create_backups=cfg.curation.create_backups,
    )


def run_parse(cfg: LexiScapeConfig) -> pd.DataFrame:
    """Block 1: Parse raw corpus and save project checkpoint."""
    paths = cfg.paths
    paths.ensure_dirs()
    corpus_path = cfg.resolve_path(cfg.parsing.file_path)

    print(f"🚀 [Block 1] Parsing corpus for project '{cfg.safe_project_name}'...")
    df = parse_corpus_file(file_path=str(corpus_path))
    df.to_csv(paths.parsed_corpus_csv, index=False)
    print(f"💾 Checkpoint saved: {paths.parsed_corpus_csv}")
    return df


def run_extract(cfg: LexiScapeConfig, export_curation: bool = True) -> pd.DataFrame:
    """Block 2: Extract candidate terms and export local curation CSV (+ optional XLSX)."""
    paths = cfg.paths
    paths.ensure_dirs()
    if not paths.parsed_corpus_csv.exists():
        raise FileNotFoundError(
            f"Parsed corpus checkpoint not found at '{paths.parsed_corpus_csv}'. Run 'lexiscape parse' first."
        )

    df_corpus = pd.read_csv(paths.parsed_corpus_csv)
    custom_stoplist = (
        str(cfg.resolve_path(cfg.extraction.custom_stoplist_file))
        if cfg.extraction.custom_stoplist_file.strip()
        else ""
    )

    print(f"🚀 [Block 2] Extracting terms for project '{cfg.safe_project_name}'...")
    df_terms = run_terms_extraction(
        df=df_corpus,
        textual_fields=cfg.extraction.textual_fields,
        min_c_value=cfg.extraction.min_c_value,
        min_freq=cfg.extraction.min_freq,
        min_doc_count=cfg.extraction.min_doc_count,
        min_topG2=cfg.extraction.min_topG2,
        list_length=cfg.extraction.list_length,
        language=cfg.extraction.language,
        monograms_forbidden=cfg.extraction.monograms_forbidden,
        max_length=cfg.extraction.max_length,
        linguistic_preprocessing=cfg.extraction.linguistic_preprocessing,
        grammatical_criterion=cfg.extraction.grammatical_criterion,
        ranking_principle=cfg.extraction.ranking_principle,
        use_default_stoplist=cfg.extraction.use_default_stoplist,
        custom_stoplist_file=custom_stoplist,
        stoplist_output_path=str(paths.applied_stoplist_csv),
        detect_named_entities=cfg.extraction.detect_named_entities,
    )

    df_terms.to_csv(paths.extracted_terms_tsv, sep="\t", index=False)
    print(f"💾 Checkpoint saved: {paths.extracted_terms_tsv}")

    if export_curation:
        backend = make_local_backend(cfg)
        backend.export_lexical_curation(
            df_terms,
            project_name=cfg.safe_project_name,
            project_dir=paths.project_dir,
        )
        print(
            "👉 Next step: open 01_Lexical_Curation.csv (or the optional .xlsx workbook) in Excel, "
            "mark rows with 'y' in 'Keep? (y)' / fill 'Merge Into (Target)', save, then run 'lexiscape cluster' or 'lexiscape index'."
        )

    return df_terms


def run_cluster(cfg: LexiScapeConfig, export_curation: bool = True, ignore_guardrail: bool = False) -> pd.DataFrame:
    """Block 2.5: Run multilevel semantic clustering on curated terms."""
    paths = cfg.paths
    paths.ensure_dirs()
    backend = make_local_backend(cfg)

    print(f"🚀 [Block 2.5] Running semantic clustering for project '{cfg.safe_project_name}'...")
    df_input = backend.load_lexical_curation(
        project_name=cfg.safe_project_name,
        project_dir=paths.project_dir,
    )
    if df_input is None or df_input.empty:
        if paths.extracted_terms_tsv.exists():
            df_input = pd.read_csv(paths.extracted_terms_tsv, sep="\t")
            print(
                f"📂 No curated rows found in 01_Lexical_Curation; loaded {len(df_input)} terms from checkpoint: "
                f"{paths.extracted_terms_tsv}"
            )
        else:
            raise FileNotFoundError(
                "No terms found for clustering. Run 'lexiscape extract' and curate 01_Lexical_Curation.csv first."
            )

    max_terms = cfg.clustering.max_terms_guardrail
    if not ignore_guardrail and len(df_input) > max_terms:
        raise ValueError(
            f"Methodological limit exceeded: {len(df_input)} terms selected (max {max_terms}). "
            f"Refine your selection in '{paths.lexical_curation_csv}' or pass --ignore-guardrail."
        )

    df_clusters = run_multilevel_clustering(
        df=df_input,
        text_column="Main form",
        model_name=cfg.clustering.model_name,
        agglom_min_cosine_sim=cfg.clustering.agglom_min_cosine_sim,
        agglom_linkage=cfg.clustering.agglom_linkage,
        umap_n_neighbors=cfg.clustering.umap_n_neighbors,
        min_cosine_sim=cfg.clustering.min_cosine_sim,
        louvain_resolution=cfg.clustering.louvain_resolution,
        bertopic_umap_neighbors=cfg.clustering.bertopic_umap_neighbors,
        bertopic_min_cluster_size=cfg.clustering.bertopic_min_cluster_size,
        bertopic_min_samples=cfg.clustering.bertopic_min_samples,
        bertopic_nr_topics=cfg.clustering.bertopic_nr_topics,
        bertopic_reduce_outliers=cfg.clustering.bertopic_reduce_outliers,
        max_label_terms=cfg.clustering.max_label_terms,
        embeddings_path=str(paths.embeddings_dir),
        checkpoint_paths=[paths.semantic_clusters_tsv],
    )

    if export_curation:
        backend.export_semantic_clusters(
            df_clusters,
            project_name=cfg.safe_project_name,
            project_dir=paths.project_dir,
        )
        print(
            "👉 Next step: review 02_Semantic_Clusters.csv (or the color-coded .xlsx tab) in Excel, "
            "optionally fill 'Target Canonical Form (Final Merge)', save, then run 'lexiscape index'."
        )

    return df_clusters


def run_index(cfg: LexiScapeConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Block 3: Consolidate curated terms and build the document-term occurrence matrix."""
    paths = cfg.paths
    paths.ensure_dirs()
    backend = make_local_backend(cfg)

    if not paths.parsed_corpus_csv.exists():
        raise FileNotFoundError(
            f"Parsed corpus checkpoint not found at '{paths.parsed_corpus_csv}'. Run 'lexiscape parse' first."
        )
    df_corpus = pd.read_csv(paths.parsed_corpus_csv)

    print(f"🚀 [Block 3] Indexing corpus for project '{cfg.safe_project_name}'...")
    df_terms = None
    if cfg.indexing.load_from_curation:
        df_terms = backend.load_consolidated_terms(
            project_name=cfg.safe_project_name,
            project_dir=paths.project_dir,
        )

    if df_terms is None or df_terms.empty:
        if paths.extracted_terms_tsv.exists():
            df_terms = pd.read_csv(paths.extracted_terms_tsv, sep="\t")
            print(f"📂 Loaded terms from checkpoint: {paths.extracted_terms_tsv}")
        else:
            raise FileNotFoundError(
                "No curated or extracted terms found. Run 'lexiscape extract' (and curate) first."
            )

    occ_df, summary_df = build_advanced_document_term_matrix(
        corpus_df=df_corpus,
        terms_df=df_terms,
        textual_fields=cfg.indexing.textual_fields,
        word_boundaries=cfg.indexing.word_boundaries,
        case_sensitive=cfg.indexing.case_sensitive,
        one_occurrence_per_sentence=cfg.indexing.one_occurrence_per_sentence,
        tag_null_documents=False,
        non_overlapping_longest_match=cfg.indexing.non_overlapping_longest_match,
    )

    occ_df.to_csv(paths.indexed_corpus_csv, index=False)
    summary_df.to_csv(paths.curated_terms_final_tsv, sep="\t", index=False)
    print(f"💾 Indexed occurrences saved: {paths.indexed_corpus_csv} ({len(occ_df)} rows)")
    print(f"💾 Final curated terms saved: {paths.curated_terms_final_tsv} ({len(summary_df)} terms)")
    return occ_df, summary_df


def run_enrich_metadata(
    cfg: LexiScapeConfig,
    metadata_file: str | None = None,
    corpus_join_col: str | None = None,
    metadata_join_col: str | None = None,
) -> pd.DataFrame:
    """Appends external CSV/Excel metadata onto the project's parsed corpus checkpoint."""
    paths = cfg.paths
    paths.ensure_dirs()
    if not paths.parsed_corpus_csv.exists():
        raise FileNotFoundError(
            f"Parsed corpus checkpoint not found at '{paths.parsed_corpus_csv}'. Run 'lexiscape parse' first."
        )

    raw_meta_file = metadata_file if metadata_file is not None else cfg.network.metadata_file
    if not raw_meta_file or not str(raw_meta_file).strip():
        raise ValueError("No metadata_file specified. Set network.metadata_file in config or pass --metadata-file.")

    c_col = (corpus_join_col or cfg.network.corpus_join_col or "").strip()
    m_col = (metadata_join_col or cfg.network.metadata_join_col or c_col).strip()
    meta_path = cfg.resolve_path(str(raw_meta_file).strip())

    df_corpus = pd.read_csv(paths.parsed_corpus_csv)
    enriched_df, _ = merge_corpus_metadata(
        corpus_df=df_corpus,
        metadata_file=str(meta_path),
        corpus_join_col=c_col,
        metadata_join_col=m_col,
    )
    if cfg.curation.create_backups:
        _backup_if_exists(paths.parsed_corpus_csv, paths.backups_dir)
    enriched_df.to_csv(paths.parsed_corpus_csv, index=False)
    print(f"💾 Enriched parsed corpus saved: {paths.parsed_corpus_csv}")
    return enriched_df


def run_network(cfg: LexiScapeConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    """Final Block: Optionally enrich parsed corpus with metadata, then export Gephi CSV & .gexf."""
    paths = cfg.paths
    paths.ensure_dirs()
    backend = make_local_backend(cfg)

    if not paths.indexed_corpus_csv.exists() or not paths.curated_terms_final_tsv.exists():
        raise FileNotFoundError(
            "Indexed checkpoints not found. Run 'lexiscape index' first."
        )

    df_occ = pd.read_csv(paths.indexed_corpus_csv)
    df_terms = pd.read_csv(paths.curated_terms_final_tsv, sep="\t")
    if not df_occ.empty and "term" in df_occ.columns:
        df_occ = df_occ[df_occ["term"] != "__NO_TERM__"].copy()

    # Optional external metadata enrichment before network generation
    df_corpus = None
    if cfg.network.metadata_file and cfg.network.metadata_file.strip():
        df_corpus = run_enrich_metadata(cfg)

    clusters_mod_df = backend.load_semantic_clusters_for_network(
        project_name=cfg.safe_project_name,
        project_dir=paths.project_dir,
        fallback_tsv=paths.semantic_clusters_tsv,
    )

    net_type = (cfg.network.network_type or "bipartite").strip().lower()
    is_bipartite = ("bipartite" in net_type) or ("two node" in net_type)
    mode_desc = "bipartite (two node types)" if is_bipartite else "standard (one node type)"
    print(f"🚀 [Final Block] Generating '{mode_desc}' network for project '{cfg.safe_project_name}'...")

    if is_bipartite:
        if df_corpus is None:
            if not paths.parsed_corpus_csv.exists():
                raise FileNotFoundError("Parsed corpus not found. Run 'lexiscape parse' first.")
            df_corpus = pd.read_csv(paths.parsed_corpus_csv)
        selected_col = (cfg.network.primary_col or "").strip().lower()
        if not selected_col or selected_col not in df_corpus.columns:
            if "doc_code" in df_corpus.columns:
                selected_col = "doc_code"
            elif "lexiscape_id" in df_corpus.columns:
                selected_col = "lexiscape_id"
        nodes_df, edges_df = generate_bipartite_network(
            occ_df=df_occ,
            terms_df=df_terms,
            corpus_df=df_corpus,
            primary_col=selected_col,
            min_term_freq=1,
            min_edge_weight=0.0,
            clusters_mod_df=clusters_mod_df,
            project_name=cfg.safe_project_name,
            metadata_attr_cols=cfg.network.metadata_attr_cols,
            edge_weight_metric=cfg.network.edge_weight_metric,
            target_density_pct=cfg.network.target_density_pct,
            label_col=cfg.network.label_col or None,
            spatialize=cfg.network.spatialize,
            fa2_iterations=cfg.network.fa2_iterations,
            fa2_scaling_ratio=cfg.network.fa2_scaling_ratio,
            term_color=cfg.network.term_color,
            document_color=cfg.network.document_color,
        )
        prefix = f"{cfg.safe_project_name}_gephi_bipartite"
    else:
        total_docs = None
        if df_corpus is not None:
            total_docs = int(df_corpus["lexiscape_id"].nunique()) if "lexiscape_id" in df_corpus.columns else len(df_corpus)
        elif paths.parsed_corpus_csv.exists():
            _tmp_corpus = pd.read_csv(paths.parsed_corpus_csv, usecols=["lexiscape_id"])
            total_docs = int(_tmp_corpus["lexiscape_id"].nunique())
        nodes_df, edges_df = generate_standard_network(
            occ_df=df_occ,
            terms_df=df_terms,
            min_term_freq=1,
            min_edge_weight=0.0,
            clusters_mod_df=clusters_mod_df,
            project_name=cfg.safe_project_name,
            edge_weight_metric=cfg.network.edge_weight_metric,
            target_density_pct=cfg.network.target_density_pct,
            total_docs=total_docs,
            spatialize=cfg.network.spatialize,
            fa2_iterations=cfg.network.fa2_iterations,
            fa2_scaling_ratio=cfg.network.fa2_scaling_ratio,
            term_color=cfg.network.term_color,
        )
        prefix = f"{cfg.safe_project_name}_gephi_standard"

    nodes_path = paths.exports_dir / f"{prefix}_nodes.csv"
    edges_path = paths.exports_dir / f"{prefix}_edges.csv"
    nodes_df.to_csv(nodes_path, index=False)
    edges_df.to_csv(edges_path, index=False)

    exported: dict[str, Path] = {"nodes_csv": nodes_path, "edges_csv": edges_path}
    print(f"✅ Generated {len(nodes_df)} nodes and {len(edges_df)} edges.")
    print(f"💾 Nodes CSV: {nodes_path}")
    print(f"💾 Edges CSV: {edges_path}")

    if cfg.network.export_gexf:
        gexf_path = paths.exports_dir / f"{prefix}_network.gexf"
        export_network_to_gexf(nodes_df, edges_df, filename=str(gexf_path))
        exported["gexf"] = gexf_path
        print(f"🌐 Gephi Lite GEXF saved: {gexf_path}")

    if cfg.network.export_html and not nodes_df.empty:
        html_path = paths.exports_dir / f"{prefix}_network.html"
        try:
            export_network_to_html(
                nodes_df,
                edges_df,
                filename=str(html_path),
                fa2_scaling_ratio=cfg.network.fa2_scaling_ratio,
            )
            exported["html"] = html_path
            print(f"🖥️ Interactive HTML viewer saved: {html_path}")
        except Exception as exc:
            print(f"⚠️ Could not save interactive HTML viewer: {exc}")

    return nodes_df, edges_df, exported


STAGE_ORDER = ("parse", "extract", "cluster", "index", "network")


def run_stages(
    cfg: LexiScapeConfig,
    start_stage: str = "parse",
    end_stage: str = "extract",
    ignore_guardrail: bool = False,
) -> None:
    """Runs a contiguous range of stages (e.g., parse->extract or index->network)."""
    if start_stage not in STAGE_ORDER or end_stage not in STAGE_ORDER:
        raise ValueError(f"Stages must be in {STAGE_ORDER}.")
    start_idx = STAGE_ORDER.index(start_stage)
    end_idx = STAGE_ORDER.index(end_stage)
    if start_idx > end_idx:
        raise ValueError(f"start_stage ('{start_stage}') cannot come after end_stage ('{end_stage}').")

    for stage in STAGE_ORDER[start_idx : end_idx + 1]:
        if stage == "parse":
            run_parse(cfg)
        elif stage == "extract":
            run_extract(cfg)
        elif stage == "cluster":
            run_cluster(cfg, ignore_guardrail=ignore_guardrail)
        elif stage == "index":
            run_index(cfg)
        elif stage == "network":
            run_network(cfg)


def project_status(cfg: LexiScapeConfig) -> dict[str, bool]:
    """Reports which artifacts exist for the configured project."""
    p = cfg.paths
    items = {
        "parsed_corpus": p.parsed_corpus_csv,
        "extracted_terms": p.extracted_terms_tsv,
        "lexical_curation_csv": p.lexical_curation_csv,
        "semantic_clusters_tsv": p.semantic_clusters_tsv,
        "semantic_clusters_csv": p.semantic_clusters_csv,
        "curation_xlsx": p.curation_xlsx,
        "indexed_corpus": p.indexed_corpus_csv,
        "curated_terms_final": p.curated_terms_final_tsv,
    }
    print(f"📁 Project '{cfg.safe_project_name}' ({p.project_dir}):")
    status = {}
    for label, path in items.items():
        exists = path.exists()
        status[label] = exists
        mark = "✅" if exists else "⬜"
        print(f"  {mark} {label:24s} -> {path}")
    return status
