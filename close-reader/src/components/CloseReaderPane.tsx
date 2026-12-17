import React, { useEffect, useMemo, useState } from "react";
import {
  BookOpen,
  Check,
  Copy,
  Download,
  Filter,
  SlidersHorizontal,
  X,
} from "lucide-react";
import {
  buildExcerptsCsv,
  buildExcerptsMarkdown,
  formatExcerptForClipboard,
  triggerDownload,
} from "../core/exporter";
import type {
  ContextMode,
  CooccurrenceScope,
  CorpusDocument,
  ExcerptHit,
  GroupByMode,
  KwicSortMode,
  MatchOptions,
  ProjectDataset,
  ReaderMode,
  SearchResponse,
  TargetTermSpec,
  TermRecord,
} from "../types/lexiscape";
import { HighlightedText, groupClassName } from "./HighlightedText";

interface CloseReaderPaneProps {
  dataset: ProjectDataset;
  readerMode: ReaderMode;
  activeTargets: TargetTermSpec[];
  selectedTerm: TermRecord | null;
  compareTermB: TermRecord | null;
  selectedClusterLabel: string | null;
  searchResult: SearchResponse | null;
  searching: boolean;
  contextMode: ContextMode;
  onChangeContextMode: (m: ContextMode) => void;
  sentenceRadius: number;
  onChangeSentenceRadius: (r: number) => void;
  kwicSort: KwicSortMode;
  onChangeKwicSort: (s: KwicSortMode) => void;
  groupBy: GroupByMode;
  onChangeGroupBy: (g: GroupByMode) => void;
  groupByMetaCol: string;
  onChangeGroupByMetaCol: (c: string) => void;
  matchOptions: MatchOptions;
  onChangeMatchOptions: (o: MatchOptions) => void;
  variantFilter: string | null;
  onChangeVariantFilter: (v: string | null) => void;
  metadataFilters: Record<string, string[]>;
  onToggleMetadataFilter: (col: string, val: string) => void;
  onClearMetadataFilters: () => void;
  compareLayout: "side-by-side" | "cooccurrence";
  onChangeCompareLayout: (l: "side-by-side" | "cooccurrence") => void;
  cooccurrenceScope: CooccurrenceScope;
  onChangeCooccurrenceScope: (s: CooccurrenceScope) => void;
  onOpenDocument: (docIndex: number, focusStart: number) => void;
  onNotify: (msg: string) => void;
}

export const CloseReaderPane: React.FC<CloseReaderPaneProps> = ({
  dataset,
  readerMode,
  activeTargets,
  selectedTerm,
  compareTermB,
  selectedClusterLabel,
  searchResult,
  searching,
  contextMode,
  onChangeContextMode,
  sentenceRadius,
  onChangeSentenceRadius,
  kwicSort,
  onChangeKwicSort,
  groupBy,
  onChangeGroupBy,
  groupByMetaCol,
  onChangeGroupByMetaCol,
  matchOptions,
  onChangeMatchOptions,
  variantFilter,
  onChangeVariantFilter,
  metadataFilters,
  onToggleMetadataFilter,
  onClearMetadataFilters,
  compareLayout,
  onChangeCompareLayout,
  cooccurrenceScope,
  onChangeCooccurrenceScope,
  onOpenDocument,
  onNotify,
}) => {
  const [showFacets, setShowFacets] = useState(false);
  const [activeFacetCol, setActiveFacetCol] = useState<string>("");
  const [showMatchOptions, setShowMatchOptions] = useState(false);
  const [visibleHits, setVisibleHits] = useState(100);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    setVisibleHits(100);
  }, [activeTargets, contextMode, variantFilter, metadataFilters, compareLayout, cooccurrenceScope]);

  const chosenFacetCol = activeFacetCol || dataset.facetColumns[0]?.column || "";

  const activeFilterCount = useMemo(
    () => Object.values(metadataFilters).reduce((acc, arr) => acc + arr.length, 0),
    [metadataFilters]
  );

  const queryTitle = useMemo(() => {
    if (readerMode === "compare" && selectedTerm && compareTermB) {
      return `${selectedTerm.mainForm} vs. ${compareTermB.mainForm}`;
    }
    if (readerMode === "cluster" && selectedClusterLabel) {
      return `Cluster: ${selectedClusterLabel}`;
    }
    if (readerMode === "single" && selectedTerm) {
      return selectedTerm.mainForm;
    }
    if (activeTargets.length > 0) {
      return activeTargets.map((t) => t.label).join(" | ");
    }
    return "Select a term to begin close reading";
  }, [readerMode, selectedTerm, compareTermB, selectedClusterLabel, activeTargets]);

  const handleCopyHit = async (hit: ExcerptHit, e: React.MouseEvent) => {
    e.stopPropagation();
    const doc = dataset.documents[hit.docIndex];
    if (!doc) return;
    try {
      await navigator.clipboard.writeText(formatExcerptForClipboard(hit, doc));
      setCopiedId(hit.hitId);
      onNotify("Excerpt & citation copied to clipboard");
      setTimeout(() => setCopiedId((prev) => (prev === hit.hitId ? null : prev)), 1500);
    } catch {
      onNotify("Clipboard unavailable in this browser context");
    }
  };

  const handleExport = (format: "md" | "csv") => {
    if (!searchResult || searchResult.hits.length === 0) return;
    const safeSlug = queryTitle.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 48) || "excerpts";
    if (format === "md") {
      const md = buildExcerptsMarkdown(searchResult.hits, dataset.documents, queryTitle);
      triggerDownload(md, `lexiscape_${safeSlug}_excerpts.md`, "text/markdown;charset=utf-8");
      onNotify(`Exported ${searchResult.hits.length} excerpts as Markdown`);
    } else {
      const csv = buildExcerptsCsv(searchResult.hits, dataset.documents, dataset.metadataColumns);
      triggerDownload(csv, `lexiscape_${safeSlug}_excerpts.csv`, "text/csv;charset=utf-8");
      onNotify(`Exported ${searchResult.hits.length} excerpts as CSV`);
    }
  };

  const groupedHits = useMemo(() => {
    const hits = searchResult?.hits || [];
    if (groupBy === "none") return null;

    const groups = new Map<string, { label: string; sublabel?: string; items: ExcerptHit[] }>();
    for (const hit of hits) {
      const doc = dataset.documents[hit.docIndex];
      let key: string;
      let label: string;
      let sublabel: string | undefined;

      if (groupBy === "document") {
        key = String(hit.docIndex);
        label = doc ? `${doc.docCode} — ${doc.title}` : `Doc #${hit.docId}`;
        sublabel = doc?.metadata["date"] || doc?.metadata["collection"];
      } else {
        const col = groupByMetaCol || dataset.facetColumns[0]?.column || "";
        const val = (doc && col && doc.metadata[col]) || "(Unspecified)";
        key = val;
        label = `${col}: ${val}`;
      }

      let g = groups.get(key);
      if (!g) {
        g = { label, sublabel, items: [] };
        groups.set(key, g);
      }
      g.items.push(hit);
    }
    return Array.from(groups.values());
  }, [searchResult, groupBy, groupByMetaCol, dataset.documents, dataset.facetColumns]);

  const renderDocMetaTags = (doc: CorpusDocument | undefined) => {
    if (!doc) return null;
    const preferred = ["date", "collection", "source class", "language", "author"];
    const shown: string[] = [];
    for (const key of preferred) {
      if (doc.metadata[key]) shown.push(doc.metadata[key]);
      if (shown.length >= 3) break;
    }
    return shown.map((val, idx) => (
      <span key={idx} className="meta-tag">
        {val}
      </span>
    ));
  };

  const renderKwicList = (hits: ExcerptHit[]) => (
    <div className="kwic-table">
      {hits.map((hit) => {
        const doc = dataset.documents[hit.docIndex];
        return (
          <div
            key={hit.hitId}
            className="kwic-row"
            onClick={() => onOpenDocument(hit.docIndex, hit.docStart)}
            title="Click to open full document at this occurrence"
          >
            <span className="kwic-doc" title={doc?.title}>
              {doc?.docCode || hit.docId}
            </span>
            <span className="kwic-left">{hit.kwicLeft}</span>
            <span className="kwic-key">
              <mark className={groupClassName(hit.groupIndex)}>{hit.matchedText}</mark>
            </span>
            <span className="kwic-right">{hit.kwicRight}</span>
            <span className="kwic-actions">
              <button
                className="icon-btn"
                title="Copy passage & citation"
                onClick={(e) => handleCopyHit(hit, e)}
              >
                {copiedId === hit.hitId ? <Check size={13} color="#15803d" /> : <Copy size={13} />}
              </button>
            </span>
          </div>
        );
      })}
    </div>
  );

  const renderPassageCards = (hits: ExcerptHit[]) => (
    <>
      {hits.map((hit) => {
        const doc = dataset.documents[hit.docIndex];
        return (
          <article key={hit.hitId} className="excerpt-card">
            <div className="excerpt-card-head">
              <div className="excerpt-doc-meta">
                <span className="doc-code-badge">{doc?.docCode || hit.docId}</span>
                <span className="doc-title-text">{doc?.title || `Document ${hit.docId}`}</span>
                {renderDocMetaTags(doc)}
              </div>
              <div style={{ display: "flex", gap: 4 }}>
                <button
                  className="btn btn-sm btn-ghost"
                  onClick={(e) => handleCopyHit(hit, e)}
                  title="Copy excerpt with citation"
                >
                  {copiedId === hit.hitId ? <Check size={12} color="#15803d" /> : <Copy size={12} />}
                  Copy
                </button>
                <button
                  className="btn btn-sm"
                  onClick={() => onOpenDocument(hit.docIndex, hit.docStart)}
                >
                  <BookOpen size={12} />
                  Read in doc
                </button>
              </div>
            </div>
            <div className="excerpt-body">
              <HighlightedText text={hit.excerptText} spans={hit.spans} />
            </div>
            <div className="excerpt-card-foot">
              <span>
                Matched form: <strong>{hit.matchedVariant}</strong>
                {hit.spans.length > 1 ? ` · ${hit.spans.length} highlights in passage` : ""}
              </span>
              <span>Offset {hit.docStart.toLocaleString()}</span>
            </div>
          </article>
        );
      })}
    </>
  );

  const renderHitsBlock = (hits: ExcerptHit[]) => {
    if (contextMode === "kwic") return renderKwicList(hits);
    return renderPassageCards(hits);
  };

  const facetDist = chosenFacetCol ? searchResult?.facetDistributions[chosenFacetCol] : undefined;
  const maxBucketHits = facetDist
    ? Math.max(1, ...facetDist.buckets.map((b) => b.hitCount))
    : 1;

  return (
    <main className="reader-pane">
      {/* Header: Active Term / Compare / Cluster + Variant Breakdown */}
      <div className="reader-header">
        <div className="reader-title-row">
          <div className="reader-title">
            <h2>{queryTitle}</h2>
            {searchResult && activeTargets.length > 0 && (
              <>
                <span className="metric-pill">
                  <strong>{searchResult.totalHits.toLocaleString()}</strong>{" "}
                  {readerMode === "compare" && compareLayout === "cooccurrence"
                    ? "co-occurring passages"
                    : "hits"}
                </span>
                <span className="metric-pill">
                  <strong>{searchResult.matchedDocCount}</strong> / {dataset.documents.length} docs
                </span>
                <span className="metric-pill" title="Search execution time in Web Worker">
                  {searchResult.elapsedMs} ms
                </span>
              </>
            )}
            {readerMode === "single" && selectedTerm && (
              <>
                {selectedTerm.cValue !== null && (
                  <span className="metric-pill">C-value: {selectedTerm.cValue.toFixed(1)}</span>
                )}
                {selectedTerm.maxG2 !== null && (
                  <span className="metric-pill">Max G²: {selectedTerm.maxG2.toFixed(1)}</span>
                )}
                {selectedTerm.keep && <span className="badge badge-keep">Keep (y)</span>}
                {(selectedTerm.finalMerge || selectedTerm.mergeInto) && (
                  <span className="badge badge-merge">
                    Merged → {selectedTerm.finalMerge || selectedTerm.mergeInto}
                  </span>
                )}
              </>
            )}
          </div>

          {/* Export Buttons */}
          {searchResult && searchResult.hits.length > 0 && (
            <div style={{ display: "flex", gap: 6 }}>
              <button className="btn btn-sm" onClick={() => handleExport("md")}>
                <Download size={12} />
                Export MD
              </button>
              <button className="btn btn-sm" onClick={() => handleExport("csv")}>
                <Download size={12} />
                Export CSV
              </button>
            </div>
          )}
        </div>

        {/* Merged children notice */}
        {readerMode === "single" && selectedTerm && selectedTerm.mergedChildren.length > 0 && (
          <div style={{ marginTop: 6, fontSize: 12, color: "var(--purple)" }}>
            Includes merged terms: <strong>{selectedTerm.mergedChildren.join(", ")}</strong>
          </div>
        )}

        {/* Cluster member color legend */}
        {readerMode === "cluster" && searchResult && searchResult.termStats.length > 0 && (
          <div className="variant-bar">
            <span className="variant-label">Cluster terms:</span>
            {searchResult.termStats.map((ts) => (
              <span key={ts.termId} className="variant-pill" style={{ cursor: "default" }}>
                <span className={groupClassName(ts.groupIndex)} style={{ fontSize: 11 }}>
                  {ts.label}
                </span>
                <span className="vcount">{ts.hitCount}</span>
              </span>
            ))}
          </div>
        )}

        {/* Surface Variant Breakdown Pills */}
        {searchResult && searchResult.variantStats.length > 1 && readerMode !== "cluster" && (
          <div className="variant-bar">
            <span className="variant-label">Surface forms:</span>
            <button
              className={`variant-pill${variantFilter === null ? " active" : ""}`}
              onClick={() => onChangeVariantFilter(null)}
            >
              All ({searchResult.variantStats.reduce((a, b) => a + b.count, 0).toLocaleString()})
            </button>
            {searchResult.variantStats.map((vs) => (
              <button
                key={vs.variant}
                className={`variant-pill${
                  variantFilter?.toLowerCase() === vs.variant.toLowerCase() ? " active" : ""
                }`}
                onClick={() =>
                  onChangeVariantFilter(
                    variantFilter?.toLowerCase() === vs.variant.toLowerCase() ? null : vs.variant
                  )
                }
                title={`Click to isolate '${vs.variant}' (${vs.count} hits in ${vs.docCount} docs)`}
              >
                <span>{vs.variant}</span>
                <span className="vcount">{vs.count.toLocaleString()}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Controls Toolbar */}
      <div className="controls-bar">
        <div className="controls-group">
          {/* Context Granularity */}
          <div className="seg-group" role="group" aria-label="Context granularity">
            <button
              className={`seg-btn${contextMode === "kwic" ? " active" : ""}`}
              onClick={() => onChangeContextMode("kwic")}
            >
              KWIC
            </button>
            <button
              className={`seg-btn${contextMode === "sentence" && sentenceRadius === 0 ? " active" : ""}`}
              onClick={() => {
                onChangeContextMode("sentence");
                onChangeSentenceRadius(0);
              }}
            >
              Sentence
            </button>
            <button
              className={`seg-btn${contextMode === "sentence" && sentenceRadius === 1 ? " active" : ""}`}
              onClick={() => {
                onChangeContextMode("sentence");
                onChangeSentenceRadius(1);
              }}
            >
              ±1 Sent
            </button>
            <button
              className={`seg-btn${contextMode === "sentence" && sentenceRadius === 2 ? " active" : ""}`}
              onClick={() => {
                onChangeContextMode("sentence");
                onChangeSentenceRadius(2);
              }}
            >
              ±2 Sent
            </button>
            <button
              className={`seg-btn${contextMode === "paragraph" ? " active" : ""}`}
              onClick={() => onChangeContextMode("paragraph")}
            >
              Paragraph
            </button>
          </div>

          {/* Compare Layout Toggle */}
          {readerMode === "compare" && (
            <div className="seg-group">
              <button
                className={`seg-btn${compareLayout === "side-by-side" ? " active" : ""}`}
                onClick={() => onChangeCompareLayout("side-by-side")}
              >
                Side-by-Side
              </button>
              <button
                className={`seg-btn${compareLayout === "cooccurrence" ? " active" : ""}`}
                onClick={() => onChangeCompareLayout("cooccurrence")}
              >
                Co-occurrence
              </button>
            </div>
          )}

          {readerMode === "compare" && compareLayout === "cooccurrence" && (
            <select
              className="select-sm"
              value={cooccurrenceScope}
              onChange={(e) => onChangeCooccurrenceScope(e.target.value as CooccurrenceScope)}
              title="Co-occurrence window scope"
            >
              <option value="sentence">Same sentence window</option>
              <option value="paragraph">Same paragraph</option>
              <option value="document">Same document</option>
            </select>
          )}
        </div>

        <div className="controls-group">
          {/* KWIC Sort */}
          <select
            className="select-sm"
            value={kwicSort}
            onChange={(e) => onChangeKwicSort(e.target.value as KwicSortMode)}
            title="Sort excerpts"
          >
            <option value="document">Order: Document</option>
            <option value="left">Sort: Left word</option>
            <option value="right">Sort: Right word</option>
            <option value="variant">Sort: Variant</option>
          </select>

          {/* Grouping (when not in side-by-side compare) */}
          {!(readerMode === "compare" && compareLayout === "side-by-side") && (
            <select
              className="select-sm"
              value={groupBy}
              onChange={(e) => onChangeGroupBy(e.target.value as GroupByMode)}
              title="Group excerpts"
            >
              <option value="none">Group: Flat</option>
              <option value="document">Group: By Document</option>
              {dataset.facetColumns.length > 0 && <option value="metadata">Group: By Metadata</option>}
            </select>
          )}

          {groupBy === "metadata" && dataset.facetColumns.length > 0 && (
            <select
              className="select-sm"
              value={groupByMetaCol || dataset.facetColumns[0].column}
              onChange={(e) => onChangeGroupByMetaCol(e.target.value)}
            >
              {dataset.facetColumns.map((fc) => (
                <option key={fc.column} value={fc.column}>
                  {fc.column}
                </option>
              ))}
            </select>
          )}

          {/* Metadata Facets Toggle */}
          {dataset.facetColumns.length > 0 && (
            <button
              className={`btn btn-sm${showFacets || activeFilterCount > 0 ? " active" : ""}`}
              onClick={() => setShowFacets((v) => !v)}
            >
              <Filter size={12} />
              Metadata {activeFilterCount > 0 ? `(${activeFilterCount})` : ""}
            </button>
          )}

          {/* Matching Rules Toggle */}
          <button
            className={`btn btn-sm${showMatchOptions ? " active" : ""}`}
            onClick={() => setShowMatchOptions((v) => !v)}
            title="Configure LexiScape matching parity rules"
          >
            <SlidersHorizontal size={12} />
            Match
          </button>
        </div>
      </div>

      {/* Collapsible Match Options Bar */}
      {showMatchOptions && (
        <div className="facets-bar" style={{ display: "flex", flexWrap: "wrap", gap: 16, fontSize: 12 }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={matchOptions.wordBoundaries}
              onChange={(e) =>
                onChangeMatchOptions({ ...matchOptions, wordBoundaries: e.target.checked })
              }
            />
            Word boundaries (Block 3 default)
          </label>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={matchOptions.caseSensitive}
              onChange={(e) =>
                onChangeMatchOptions({ ...matchOptions, caseSensitive: e.target.checked })
              }
            />
            Case sensitive
          </label>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={matchOptions.nonOverlappingLongest}
              onChange={(e) =>
                onChangeMatchOptions({ ...matchOptions, nonOverlappingLongest: e.target.checked })
              }
            />
            Non-overlapping longest match (Block 3 default)
          </label>
        </div>
      )}

      {/* Collapsible Metadata Facets & Distribution */}
      {(showFacets || activeFilterCount > 0) && dataset.facetColumns.length > 0 && (
        <div className="facets-bar">
          <div className="facets-top">
            <span style={{ fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)" }}>
              Facet &amp; Distribution:
            </span>
            <select
              className="select-sm"
              value={chosenFacetCol}
              onChange={(e) => setActiveFacetCol(e.target.value)}
            >
              {dataset.facetColumns.map((fc) => (
                <option key={fc.column} value={fc.column}>
                  {fc.column} ({fc.distinctCount})
                </option>
              ))}
            </select>
            {activeFilterCount > 0 && (
              <button className="btn btn-sm btn-ghost" onClick={onClearMetadataFilters}>
                <X size={12} />
                Clear all filters
              </button>
            )}
          </div>

          <div className="facet-buckets">
            {(
              dataset.facetColumns.find((f) => f.column === chosenFacetCol)?.values || []
            ).map((fv) => {
              const bucket = facetDist?.buckets.find((b) => b.value === fv.value);
              const hitCount = bucket?.hitCount ?? 0;
              const isSelected = (metadataFilters[chosenFacetCol] || []).includes(fv.value);
              const widthPct = Math.round((hitCount / maxBucketHits) * 100);

              return (
                <button
                  key={fv.value}
                  className={`facet-bucket${isSelected ? " active" : ""}`}
                  onClick={() => onToggleMetadataFilter(chosenFacetCol, fv.value)}
                  title={`${fv.value}: ${hitCount} hits across ${bucket?.docCount ?? 0} matching docs (${fv.docCount} total docs)`}
                >
                  <span className="facet-bucket-fill" style={{ width: `${widthPct}%` }} />
                  <span>{fv.value}</span>
                  <span style={{ color: "var(--ink-muted)", fontVariantNumeric: "tabular-nums" }}>
                    {hitCount}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Excerpts Scroll Area */}
      <div className="excerpts-scroll">
        {dataset.documents.length === 0 ? (
          <div className="empty-state">
            <h3>No corpus text loaded</h3>
            <p>
              Add <code>*_parsed_corpus_output.csv</code> via <strong>Add Files</strong> in the top bar to read excerpts.
            </p>
          </div>
        ) : activeTargets.length === 0 ? (
          <div className="empty-state">
            <h3>Select a term, cluster, or phrase</h3>
            <p>
              Pick any term on the left to inspect all its contextual occurrences across{" "}
              <strong>{dataset.documents.length}</strong> corpus documents.
            </p>
          </div>
        ) : searching && !searchResult ? (
          <div className="empty-state">
            <h3>Scanning corpus…</h3>
          </div>
        ) : !searchResult || searchResult.hits.length === 0 ? (
          <div className="empty-state">
            <h3>No matching excerpts found</h3>
            <p>
              {readerMode === "compare" && compareLayout === "cooccurrence"
                ? "These two terms did not co-occur within the selected scope. Try broadening the scope to Paragraph or Document, or switch to Side-by-Side."
                : "Try clearing active metadata/variant filters or adjusting matching options."}
            </p>
          </div>
        ) : readerMode === "compare" && compareLayout === "side-by-side" && selectedTerm && compareTermB ? (
          <div className="compare-grid">
            <div>
              <div className="compare-col-head a">
                <span>A: {selectedTerm.mainForm}</span>
                <span>
                  {searchResult.hits.filter((h) => h.groupIndex === 0).length} hits
                </span>
              </div>
              {renderHitsBlock(
                searchResult.hits.filter((h) => h.groupIndex === 0).slice(0, visibleHits)
              )}
            </div>
            <div>
              <div className="compare-col-head b">
                <span>B: {compareTermB.mainForm}</span>
                <span>
                  {searchResult.hits.filter((h) => h.groupIndex === 1).length} hits
                </span>
              </div>
              {renderHitsBlock(
                searchResult.hits.filter((h) => h.groupIndex === 1).slice(0, visibleHits)
              )}
            </div>
          </div>
        ) : groupedHits ? (
          <>
            {groupedHits.slice(0, 80).map((g) => (
              <section key={g.label}>
                <div className="group-header">
                  <span>
                    {g.label}
                    {g.sublabel ? (
                      <span style={{ fontWeight: 400, marginLeft: 8, opacity: 0.8 }}>
                        ({g.sublabel})
                      </span>
                    ) : null}
                  </span>
                  <span>{g.items.length} hits</span>
                </div>
                {renderHitsBlock(g.items.slice(0, 40))}
              </section>
            ))}
          </>
        ) : (
          <>
            {renderHitsBlock(searchResult.hits.slice(0, visibleHits))}
            {searchResult.hits.length > visibleHits && (
              <div style={{ textAlign: "center", padding: "16px 0" }}>
                <button
                  className="btn"
                  onClick={() => setVisibleHits((n) => n + 150)}
                >
                  Show more excerpts ({searchResult.hits.length - visibleHits} remaining)
                </button>
              </div>
            )}
            {searchResult.truncated && (
              <div style={{ textAlign: "center", fontSize: 12, color: "var(--ink-muted)", paddingTop: 8 }}>
                Showing first {searchResult.hits.length.toLocaleString()} of{" "}
                {searchResult.totalHits.toLocaleString()} total matches. Filter by metadata or surface variant to narrow results.
              </div>
            )}
          </>
        )}
      </div>
    </main>
  );
};
