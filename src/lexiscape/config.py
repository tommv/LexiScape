"""Configuration dataclasses, TOML loader, and per-project path management."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]


def sanitize_project_name(project_name: str) -> str:
    """Normalizes a project name for safe filesystem and spreadsheet usage."""
    cleaned = re.sub(r"\W+", "_", (project_name or "").strip()).strip("_")
    if not cleaned:
        raise ValueError("Project name cannot be empty. Please define a name for your project.")
    return cleaned


@dataclass
class CurationConfig:
    csv_delimiter: str = ";"
    export_xlsx: bool = True
    source_preference: str = "auto"  # "auto" | "csv" | "xlsx"
    create_backups: bool = True


@dataclass
class ParsingConfig:
    file_path: str = "data/corpus.csv"


@dataclass
class ExtractionConfig:
    textual_fields: str = "text"
    language: str = "english"
    min_c_value: float = 3.0
    min_freq: int = 2
    min_doc_count: int = 1
    min_topG2: float = 6.63
    list_length: int = 1000
    max_length: int = 10
    monograms_forbidden: bool = True
    use_default_stoplist: bool = False
    custom_stoplist_file: str = ""
    linguistic_preprocessing: bool = True
    detect_named_entities: bool | None = None  # None = auto (True on small corpora, False on large)
    grammatical_criterion: str = "extended_noun_phrases"
    ranking_principle: str = "C-value"


@dataclass
class ClusteringConfig:
    model_name: str = "intfloat/multilingual-e5-large-instruct"
    # Level 1 (Fine — Strict Synonyms): Agglomerative Cosine Hierarchy
    agglom_min_cosine_sim: float = 0.92
    agglom_linkage: str = "complete"
    # Level 2 (Intermediate — Meso-Clusters): Cosine-KNN + NetworkX Louvain
    umap_n_neighbors: int = 5
    min_cosine_sim: float = 0.85
    louvain_resolution: float = 1.0
    # Level 3 (Coarse — Macro-Topics): Tuned BERTopic (UMAP + HDBSCAN)
    bertopic_umap_neighbors: int = 12
    bertopic_min_cluster_size: int = 10
    bertopic_min_samples: int = 2
    bertopic_nr_topics: int | None = None
    bertopic_reduce_outliers: bool = True
    # Labeling & safety cap
    max_label_terms: int = 3
    max_terms_guardrail: int = 500


@dataclass
class IndexingConfig:
    textual_fields: str = "text"
    load_from_curation: bool = True
    word_boundaries: bool = True
    case_sensitive: bool = False
    one_occurrence_per_sentence: bool = True
    non_overlapping_longest_match: bool = True


@dataclass
class NetworkConfig:
    metadata_file: str = ""
    corpus_join_col: str = "doc_code"
    metadata_join_col: str = ""
    network_type: str = "bipartite"  # "bipartite" (two node types) | "standard" (one node type)
    primary_col: str = "lexiscape_id"
    label_col: str = ""              # Metadata column for second-partition node labels (blank = use primary_col)
    metadata_attr_cols: list[str] = field(default_factory=list)
    edge_weight_metric: str = "npmi"  # "npmi" | "g2" | "chi2" | "raw_frequency"
    target_density_pct: float = 5.0   # % of curated terms connected on average per second-partition node (100.0 = keep all positive edges)
    spatialize: bool = True           # Run Graphology ForceAtlas2 (LinLog mode, gravity=0)
    fa2_iterations: int = 4000
    fa2_scaling_ratio: float = 2.0
    term_color: str = "#AAAAAA"
    document_color: str = "#4F90F3"
    export_gexf: bool = True
    export_html: bool = True


@dataclass
class ProjectPaths:
    """Canonical directory and file layout for a local LexiScape project."""

    project_name: str
    root_dir: Path

    @property
    def safe_name(self) -> str:
        return sanitize_project_name(self.project_name)

    @property
    def project_dir(self) -> Path:
        return self.root_dir / self.safe_name

    @property
    def checkpoints_dir(self) -> Path:
        return self.project_dir / "checkpoints"

    @property
    def exports_dir(self) -> Path:
        return self.project_dir / "exports"

    @property
    def backups_dir(self) -> Path:
        return self.project_dir / "backups"

    @property
    def embeddings_dir(self) -> Path:
        return self.project_dir / "embeddings_cluster"

    # Curation spreadsheets (primary ;-CSV + optional multi-tab Excel workbook)
    @property
    def lexical_curation_csv(self) -> Path:
        return self.project_dir / "01_Lexical_Curation.csv"

    @property
    def semantic_clusters_csv(self) -> Path:
        return self.project_dir / "02_Semantic_Clusters.csv"

    @property
    def curation_xlsx(self) -> Path:
        return self.project_dir / f"LexiScape_{self.safe_name}.xlsx"

    # Stage checkpoints
    @property
    def parsed_corpus_csv(self) -> Path:
        return self.checkpoints_dir / f"{self.safe_name}_parsed_corpus_output.csv"

    @property
    def extracted_terms_tsv(self) -> Path:
        return self.checkpoints_dir / f"{self.safe_name}_extracted_terms_output.tsv"

    @property
    def applied_stoplist_csv(self) -> Path:
        return self.checkpoints_dir / f"{self.safe_name}_applied_stoplist.csv"

    @property
    def semantic_clusters_tsv(self) -> Path:
        return self.checkpoints_dir / f"{self.safe_name}_semantic_clusters_checkpoint.tsv"

    @property
    def indexed_corpus_csv(self) -> Path:
        return self.checkpoints_dir / f"{self.safe_name}_indexed_corpus_output.csv"

    @property
    def curated_terms_final_tsv(self) -> Path:
        return self.checkpoints_dir / f"{self.safe_name}_curated_terms_final.tsv"

    def ensure_dirs(self) -> None:
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class LexiScapeConfig:
    project_name: str = "Test"
    projects_root: str = "projects"
    curation: CurationConfig = field(default_factory=CurationConfig)
    parsing: ParsingConfig = field(default_factory=ParsingConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    indexing: IndexingConfig = field(default_factory=IndexingConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    base_dir: Path = field(default_factory=Path.cwd)

    @property
    def safe_project_name(self) -> str:
        return sanitize_project_name(self.project_name)

    @property
    def paths(self) -> ProjectPaths:
        root = Path(self.projects_root)
        if not root.is_absolute():
            root = self.base_dir / root
        return ProjectPaths(project_name=self.project_name, root_dir=root)

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if not p.is_absolute():
            p = self.base_dir / p
        return p


def _build_section(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid_fields = set(cls.__dataclass_fields__.keys())
    unknown = set(data.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown config key(s) in {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(config_path: str | Path) -> LexiScapeConfig:
    """Loads a LexiScapeConfig from a .toml or .json file."""
    path = Path(config_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    else:
        with path.open("rb") as f:
            raw = tomllib.load(f)

    proj_section = raw.get("project", {})
    # Resolve relative paths against the workspace root (parent of configs/ if inside configs/)
    base_dir = path.parent.parent if path.parent.name == "configs" else path.parent

    return LexiScapeConfig(
        project_name=proj_section.get("name", "Test"),
        projects_root=proj_section.get("projects_root", "projects"),
        curation=_build_section(CurationConfig, raw.get("curation")),
        parsing=_build_section(ParsingConfig, raw.get("parsing")),
        extraction=_build_section(ExtractionConfig, raw.get("extraction")),
        clustering=_build_section(ClusteringConfig, raw.get("clustering")),
        indexing=_build_section(IndexingConfig, raw.get("indexing")),
        network=_build_section(NetworkConfig, raw.get("network")),
        base_dir=base_dir,
    )
