"""Pluggable curation backends and shared merge/consolidation logic."""

from lexiscape.curation.logic import (
    apply_lexical_curation_rules,
    apply_semantic_cluster_merges,
    col_to_letter,
    extract_cluster_modularity_table,
    is_cluster_column,
    prepare_lexical_curation_df,
    preserve_lexical_curation_edits,
    preserve_semantic_cluster_edits,
    sort_clusters_for_curation,
)

__all__ = [
    "apply_lexical_curation_rules",
    "apply_semantic_cluster_merges",
    "col_to_letter",
    "extract_cluster_modularity_table",
    "is_cluster_column",
    "prepare_lexical_curation_df",
    "preserve_lexical_curation_edits",
    "preserve_semantic_cluster_edits",
    "sort_clusters_for_curation",
]
