import React, { useMemo, useState } from "react";
import { Search, X } from "lucide-react";
import { compareClusterLabels } from "../core/curationLogic";
import type { ProjectDataset, ReaderMode, TermRecord, TermStage } from "../types/lexiscape";

type SortKey = "rank" | "frequency" | "docCount" | "cValue" | "maxG2" | "alpha";
type StatusFilter = "all" | "kept" | "merged" | "uncurated";

interface TermNavigatorProps {
  dataset: ProjectDataset;
  activeStage: TermStage | null;
  readerMode: ReaderMode;
  selectedTermId: string | null;
  compareTermBId: string | null;
  onSelectTerm: (term: TermRecord) => void;
  onSelectCompareB: (term: TermRecord) => void;
  selectedClusterCol: string;
  selectedClusterVal: string | null;
  onSelectClusterCol: (col: string) => void;
  onSelectCluster: (col: string, val: string) => void;
  freeQuery: string;
  onChangeFreeQuery: (q: string) => void;
  searchInputRef: React.RefObject<HTMLInputElement>;
}

export const TermNavigator: React.FC<TermNavigatorProps> = ({
  dataset,
  activeStage,
  readerMode,
  selectedTermId,
  compareTermBId,
  onSelectTerm,
  onSelectCompareB,
  selectedClusterCol,
  selectedClusterVal,
  onSelectClusterCol,
  onSelectCluster,
  freeQuery,
  onChangeFreeQuery,
  searchInputRef,
}) => {
  const [filterText, setFilterText] = useState("");
  const [sortBy, setSortBy] = useState<SortKey>("rank");
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [visibleLimit, setVisibleLimit] = useState(200);

  const stageTerms = useMemo(
    () => (activeStage ? dataset.termsByStage[activeStage] || [] : dataset.terms),
    [dataset.termsByStage, dataset.terms, activeStage]
  );

  const hasKeepInfo = useMemo(() => stageTerms.some((t) => t.keep || t.mergeInto || t.finalMerge), [stageTerms]);

  const filteredTerms = useMemo(() => {
    const q = filterText.trim().toLowerCase();
    let list = stageTerms;

    if (statusFilter === "kept") {
      list = list.filter((t) => t.keep);
    } else if (statusFilter === "merged") {
      list = list.filter((t) => Boolean(t.mergeInto || t.finalMerge || t.mergedChildren.length > 0));
    } else if (statusFilter === "uncurated") {
      list = list.filter((t) => !t.keep && !t.mergeInto && !t.finalMerge);
    }

    if (q) {
      list = list.filter(
        (t) =>
          t.mainForm.toLowerCase().includes(q) ||
          t.effectiveVariants.some((v) => v.toLowerCase().includes(q)) ||
          Object.values(t.clusters).some((c) => c.toLowerCase().includes(q))
      );
    }

    const sorted = [...list];
    sorted.sort((a, b) => {
      if (sortBy === "rank") {
        const ra = a.rank ?? 1e9;
        const rb = b.rank ?? 1e9;
        return ra - rb || b.frequency - a.frequency;
      }
      if (sortBy === "frequency") return b.frequency - a.frequency || a.mainForm.localeCompare(b.mainForm);
      if (sortBy === "docCount") return (b.docCount ?? -1) - (a.docCount ?? -1) || b.frequency - a.frequency;
      if (sortBy === "cValue") return (b.cValue ?? -1) - (a.cValue ?? -1);
      if (sortBy === "maxG2") return (b.maxG2 ?? -1) - (a.maxG2 ?? -1);
      return a.mainForm.localeCompare(b.mainForm);
    });
    return sorted;
  }, [stageTerms, filterText, sortBy, statusFilter]);

  const clusterGroups = useMemo(() => {
    if (!selectedClusterCol) return [];
    const groups = new Map<string, TermRecord[]>();
    const q = filterText.trim().toLowerCase();

    for (const t of stageTerms) {
      const val = t.clusters[selectedClusterCol];
      if (!val) continue;
      let arr = groups.get(val);
      if (!arr) {
        arr = [];
        groups.set(val, arr);
      }
      arr.push(t);
    }

    return Array.from(groups.entries())
      .map(([label, members]) => ({
        label,
        members: members.sort((a, b) => b.frequency - a.frequency),
        totalFreq: members.reduce((acc, m) => acc + m.frequency, 0),
      }))
      .filter(
        (g) =>
          !q ||
          g.label.toLowerCase().includes(q) ||
          g.members.some((m) => m.mainForm.toLowerCase().includes(q))
      )
      .sort((a, b) => compareClusterLabels(a.label, b.label));
  }, [stageTerms, selectedClusterCol, filterText]);

  const countsByStatus = useMemo(() => {
    let kept = 0;
    let merged = 0;
    let uncurated = 0;
    for (const t of stageTerms) {
      if (t.keep) kept++;
      if (t.mergeInto || t.finalMerge || t.mergedChildren.length > 0) merged++;
      if (!t.keep && !t.mergeInto && !t.finalMerge) uncurated++;
    }
    return { kept, merged, uncurated };
  }, [stageTerms]);

  return (
    <aside className="sidebar">
      {/* Free-Text Query Mode */}
      {readerMode === "free" ? (
        <div className="sidebar-section" style={{ flex: 1 }}>
          <label style={{ display: "block", fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
            Search any phrase in the corpus
          </label>
          <div className="search-input-wrap">
            <Search size={14} />
            <input
              ref={searchInputRef}
              className="search-input"
              type="text"
              value={freeQuery}
              onChange={(e) => onChangeFreeQuery(e.target.value)}
              placeholder="e.g. disinformation, censorship…"
              autoFocus
            />
            {freeQuery && (
              <button className="search-clear" onClick={() => onChangeFreeQuery("")}>
                <X size={13} />
              </button>
            )}
          </div>
          <p style={{ fontSize: 12, color: "var(--ink-muted)", lineHeight: 1.5, marginTop: 10 }}>
            Tip: Separate multiple phrases with <code>|</code> (e.g.{" "}
            <code>free speech | freedom of speech</code>) to highlight them together in the same
            view.
          </p>
        </div>
      ) : readerMode === "cluster" ? (
        <>
          <div className="sidebar-section">
            <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 8 }}>
              <span style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>Tier:</span>
              <select
                className="select-sm"
                style={{ flex: 1 }}
                value={selectedClusterCol}
                onChange={(e) => onSelectClusterCol(e.target.value)}
              >
                {dataset.clusterColumns.map((col) => (
                  <option key={col} value={col}>
                    {col}
                  </option>
                ))}
              </select>
            </div>
            <div className="search-input-wrap">
              <Search size={14} />
              <input
                ref={searchInputRef}
                className="search-input"
                type="text"
                value={filterText}
                onChange={(e) => setFilterText(e.target.value)}
                placeholder="Filter clusters or member terms…"
              />
              {filterText && (
                <button className="search-clear" onClick={() => setFilterText("")}>
                  <X size={13} />
                </button>
              )}
            </div>
          </div>

          <div className="term-list">
            {clusterGroups.length === 0 ? (
              <div className="empty-state" style={{ padding: "30px 12px" }}>
                No matching clusters in this tier.
              </div>
            ) : (
              clusterGroups.map((g) => (
                <div
                  key={g.label}
                  className={`cluster-card${selectedClusterVal === g.label ? " active" : ""}`}
                  onClick={() => onSelectCluster(selectedClusterCol, g.label)}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 6 }}>
                    <span className="cluster-title">{g.label}</span>
                    <span className="term-freq">{g.members.length} terms</span>
                  </div>
                  <div className="cluster-members">
                    {g.members.slice(0, 6).map((m) => (
                      <span key={m.id} className="cluster-member-pill">
                        {m.mainForm}
                      </span>
                    ))}
                    {g.members.length > 6 && (
                      <span className="cluster-member-pill">+{g.members.length - 6} more</span>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>
        </>
      ) : (
        <>
          {/* Term Search, Sort & Curation Filters */}
          <div className="sidebar-section">
            <div className="search-input-wrap">
              <Search size={14} />
              <input
                ref={searchInputRef}
                className="search-input"
                type="text"
                value={filterText}
                onChange={(e) => {
                  setFilterText(e.target.value);
                  setVisibleLimit(200);
                }}
                placeholder="Filter terms or variants… (press /)"
              />
              {filterText && (
                <button className="search-clear" onClick={() => setFilterText("")}>
                  <X size={13} />
                </button>
              )}
            </div>

            <div className="filter-row">
              <span style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                {filteredTerms.length.toLocaleString()} of {stageTerms.length.toLocaleString()} terms
              </span>
              <select
                className="select-sm"
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value as SortKey)}
                aria-label="Sort terms"
              >
                <option value="rank">Sort: Rank</option>
                <option value="frequency">Sort: Frequency</option>
                <option value="docCount">Sort: Docs</option>
                <option value="cValue">Sort: C-value</option>
                <option value="maxG2">Sort: Max G²</option>
                <option value="alpha">Sort: A–Z</option>
              </select>
            </div>

            {hasKeepInfo && (
              <div className="chip-row">
                <button
                  className={`chip${statusFilter === "all" ? " active" : ""}`}
                  onClick={() => setStatusFilter("all")}
                >
                  All
                </button>
                <button
                  className={`chip${statusFilter === "kept" ? " active" : ""}`}
                  onClick={() => setStatusFilter("kept")}
                >
                  Kept ({countsByStatus.kept})
                </button>
                <button
                  className={`chip${statusFilter === "merged" ? " active" : ""}`}
                  onClick={() => setStatusFilter("merged")}
                >
                  Merged ({countsByStatus.merged})
                </button>
                <button
                  className={`chip${statusFilter === "uncurated" ? " active" : ""}`}
                  onClick={() => setStatusFilter("uncurated")}
                >
                  Uncurated ({countsByStatus.uncurated})
                </button>
              </div>
            )}

            {readerMode === "compare" && (
              <div
                style={{
                  marginTop: 8,
                  padding: "6px 8px",
                  borderRadius: 6,
                  background: "var(--bg)",
                  border: "1px solid var(--border)",
                  fontSize: 11.5,
                  color: "var(--ink-secondary)",
                }}
              >
                Click a row to set <strong>Term A</strong> (yellow), or click <strong>Set B</strong> (blue) to compare or find co-occurrences.
              </div>
            )}
          </div>

          {/* Scrollable Term List */}
          <div className="term-list" role="listbox" aria-label="Extracted and curated terms">
            {filteredTerms.slice(0, visibleLimit).map((term) => {
              const isA = selectedTermId === term.id;
              const isB = readerMode === "compare" && compareTermBId === term.id;
              const mergeTarget = term.finalMerge || term.mergeInto;

              return (
                <div
                  key={term.id}
                  role="option"
                  aria-selected={isA || isB}
                  className={`term-row${isA ? " selected-a" : isB ? " selected-b" : ""}`}
                  onClick={() => onSelectTerm(term)}
                >
                  <div className="term-row-top">
                    <div className="term-name">
                      {term.rank !== null && <span className="term-rank">#{term.rank}</span>}
                      {term.mainForm}
                    </div>
                    <span className="term-freq" title="Frequency in extraction/curation table">
                      {term.frequency.toLocaleString()}
                    </span>
                  </div>
                  <div className="term-row-meta">
                    {isA && readerMode === "compare" && <span className="badge badge-a">A</span>}
                    {isB && <span className="badge badge-b">B</span>}
                    {term.keep && <span className="badge badge-keep">Keep</span>}
                    {mergeTarget && (
                      <span className="badge badge-merge" title={`Merged into ${mergeTarget}`}>
                        → {mergeTarget}
                      </span>
                    )}
                    {term.mergedChildren.length > 0 && (
                      <span
                        className="badge badge-merge"
                        title={`Includes merged terms: ${term.mergedChildren.join(", ")}`}
                      >
                        +{term.mergedChildren.length} merged
                      </span>
                    )}
                    {term.effectiveVariants.length > 1 && (
                      <span className="badge badge-variants">
                        {term.effectiveVariants.length} forms
                      </span>
                    )}
                    {term.docCount !== null && <span>{term.docCount} docs</span>}

                    {readerMode === "compare" ? (
                      <button
                        className="compare-pick-btn"
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelectCompareB(term);
                        }}
                      >
                        {isB ? "Term B ✓" : "Set B"}
                      </button>
                    ) : (
                      !isA && (
                        <button
                          className="compare-pick-btn"
                          title="Compare with currently selected term"
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectCompareB(term);
                          }}
                        >
                          vs
                        </button>
                      )
                    )}
                  </div>
                </div>
              );
            })}

            {filteredTerms.length > visibleLimit && (
              <div style={{ textAlign: "center", padding: "10px 0" }}>
                <button
                  className="btn btn-sm"
                  onClick={() => setVisibleLimit((n) => n + 250)}
                >
                  Show more ({filteredTerms.length - visibleLimit} remaining)
                </button>
              </div>
            )}
          </div>
        </>
      )}
    </aside>
  );
};
