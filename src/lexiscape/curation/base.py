"""Abstract base interface for LexiScape curation backends."""

from abc import ABC, abstractmethod


class CurationBackend(ABC):
    """Defines the contract for exporting and loading human curation tables."""

    @abstractmethod
    def export_lexical_curation(self, df_terms, project_name, **kwargs):
        """Exports Block 2 terms for human curation and returns a path or URL."""

    @abstractmethod
    def load_lexical_curation(self, project_name, **kwargs):
        """Loads and applies lexical curation rules from 01_Lexical_Curation."""

    @abstractmethod
    def export_semantic_clusters(self, df_clusters, project_name, **kwargs):
        """Exports Block 2.5 semantic clusters for review and returns a path or URL."""

    @abstractmethod
    def load_consolidated_terms(self, project_name, **kwargs):
        """Loads and consolidates 01_Lexical_Curation + 02_Semantic_Clusters."""

    @abstractmethod
    def load_semantic_clusters_for_network(self, project_name, **kwargs):
        """Loads modularity columns with final merges applied for network export."""
