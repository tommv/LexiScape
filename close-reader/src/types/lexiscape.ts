export type SourcePreference = "auto" | "csv" | "xlsx";

export type TermStage = "extracted" | "lexical_curation" | "semantic_clusters" | "indexed";

export type ArtifactKind =
  | "parsed_corpus"
  | "lexical_curation_csv"
  | "semantic_clusters_csv"
  | "curation_xlsx"
  | "extracted_terms_tsv"
  | "semantic_clusters_tsv"
  | "curated_terms_final_tsv"
  | "indexed_corpus_csv"
  | "network_nodes_csv"
  | "network_edges_csv"
  | "unknown";

export interface LoadedArtifact {
  name: string;
  relativePath: string;
  kind: ArtifactKind;
  lastModified: number;
  size: number;
  rowCount?: number;
  sheets?: string[];
  active?: boolean;
}

export interface CorpusDocument {
  id: string; // lexiscape_id as string
  numericId: number;
  docCode: string;
  title: string;
  text: string;
  textFields: Record<string, string>;
  metadata: Record<string, string>;
  wordCount: number;
}

export interface VariantCount {
  form: string;
  extractedCount?: number;
}

export interface TermRecord {
  id: string; // lowercased mainForm
  mainForm: string;
  rank: number | null;
  frequency: number;
  docCount: number | null;
  cValue: number | null;
  maxG2: number | null;
  gfidf: number | null;
  score: number | null;
  rawForms: string;
  variants: VariantCount[];
  keep: boolean;
  keepRaw: string;
  mergeInto: string;
  finalMerge: string;
  /** Other terms whose Merge Into / Final Merge points to this term */
  mergedChildren: string[];
  /** Own surface variants + merged children's variants (used for close-reading matches) */
  effectiveVariants: string[];
  clusters: Record<string, string>;
  stage: TermStage;
}

export interface IndexedOccurrence {
  docId: string;
  term: string;
  frequency: number;
}

export interface FacetColumn {
  column: string;
  distinctCount: number;
  values: { value: string; docCount: number }[];
}

export interface CurationSourceInfo {
  lexicalSource: "xlsx" | "csv" | "tsv" | "none";
  clusterSource: "xlsx" | "csv" | "tsv" | "none";
  hasBothLexical: boolean;
  hasBothClusters: boolean;
  xlsxModified?: number;
  lexicalCsvModified?: number;
  clusterCsvModified?: number;
}

export interface NetworkNode {
  id: string;
  label: string;
  x: number;
  y: number;
  size: number;
  color: string;
  nodeClass: "Term" | "Metadata_Category";
  degree: number;
  frequency: number | null;
  docCount: number | null;
  attrs: Record<string, string | number>;
}

export interface NetworkEdge {
  source: string;
  target: string;
  weight: number;
  rawFreq: number;
  type: "directed" | "undirected";
}

export interface NetworkDataset {
  id: string;
  title: string;
  kind: "bipartite" | "standard";
  directed: boolean;
  nodes: NetworkNode[];
  edges: NetworkEdge[];
  colorByCols: string[];
  /** Inferred corpus column corresponding to Metadata_Category node IDs (e.g. "doc_code", "collection") */
  inferredPrimaryCol: string | null;
  /** Precomputed mapping: Metadata_Category node ID -> matching corpus document indices */
  entityDocIndices: Record<string, number[]>;
  nodesFileName: string;
  edgesFileName: string;
}

export interface ProjectDataset {
  projectName: string;
  documents: CorpusDocument[];
  textColumns: string[];
  activeTextColumns: string[];
  metadataColumns: string[];
  facetColumns: FacetColumn[];
  terms: TermRecord[];
  termsByStage: Partial<Record<TermStage, TermRecord[]>>;
  activeStage: TermStage | null;
  clusterColumns: string[];
  indexedOccurrences: IndexedOccurrence[];
  networks: NetworkDataset[];
  artifacts: LoadedArtifact[];
  sourceInfo: CurationSourceInfo;
  hasNetworkFiles: boolean;
  warnings: string[];
}

export type ReaderMode = "single" | "compare" | "cluster" | "graph" | "free";
export type ContextMode = "kwic" | "sentence" | "paragraph";
export type KwicSortMode = "document" | "left" | "right" | "variant";
export type GroupByMode = "none" | "document" | "metadata";
export type CooccurrenceScope = "sentence" | "paragraph" | "document";

export interface MatchOptions {
  wordBoundaries: boolean;
  caseSensitive: boolean;
  nonOverlappingLongest: boolean;
}

export interface TargetTermSpec {
  id: string;
  label: string;
  variants: string[];
  groupIndex: number; // 0 = primary/Term A, 1 = Term B, 0..N = cluster member colors
}

export interface HighlightSpan {
  start: number; // relative to excerpt text
  end: number;
  matchedText: string;
  matchedVariant: string;
  termId: string;
  termLabel: string;
  groupIndex: number;
}

export interface ExcerptHit {
  hitId: string;
  docIndex: number;
  docId: string;
  /** Exact character offset of the primary match inside the full document text */
  docStart: number;
  docEnd: number;
  matchedText: string;
  matchedVariant: string;
  termId: string;
  termLabel: string;
  groupIndex: number;
  /** KWIC fields */
  kwicLeft: string;
  kwicRight: string;
  leftSortKey: string;
  rightSortKey: string;
  /** Passage context (sentence / ±N sentences / paragraph) */
  excerptStart: number;
  excerptEnd: number;
  excerptText: string;
  spans: HighlightSpan[];
}

export interface SearchRequest {
  targets: TargetTermSpec[];
  contextMode: ContextMode;
  sentenceRadius: number; // 0, 1, 2
  matchOptions: MatchOptions;
  variantFilter: string | null;
  metadataFilters: Record<string, string[]>;
  /** Optional explicit whitelist of corpus doc indices (e.g. from a bipartite Graph node/edge) */
  allowedDocIndices?: number[] | null;
  /** When true (Compare mode), return only passages/docs where >=2 distinct groups co-occur */
  requireCooccurrence?: boolean;
  cooccurrenceScope?: CooccurrenceScope;
  kwicSort: KwicSortMode;
  maxHits?: number;
}

export interface VariantStat {
  variant: string;
  count: number;
  docCount: number;
}

export interface FacetDistribution {
  column: string;
  buckets: { value: string; hitCount: number; docCount: number }[];
}

export interface SearchResponse {
  hits: ExcerptHit[];
  totalHits: number;
  matchedDocCount: number;
  truncated: boolean;
  variantStats: VariantStat[];
  termStats: { termId: string; label: string; groupIndex: number; hitCount: number; docCount: number }[];
  facetDistributions: Record<string, FacetDistribution>;
  elapsedMs: number;
}

export interface DocumentHighlightsRequest {
  docIndex: number;
  targets: TargetTermSpec[];
  matchOptions: MatchOptions;
}

export interface DocumentHighlightsResponse {
  docIndex: number;
  spans: HighlightSpan[];
}
