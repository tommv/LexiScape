import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowUpRight,
  ChevronLeft,
  ChevronRight,
  FileText,
  Info,
  X,
} from "lucide-react";
import type {
  CorpusDocument,
  HighlightSpan,
  NetworkNode,
} from "../types/lexiscape";
import { HighlightedText } from "./HighlightedText";

export interface ConnectedTermNeighbor {
  node: NetworkNode;
  weight: number;
  rawFreq: number;
}

interface EntityDocumentPanelProps {
  entityNode: NetworkNode;
  inferredPrimaryCol: string | null;
  documents: CorpusDocument[];
  matchingDocIndices: number[];
  connectedTerms: ConnectedTermNeighbor[];
  focusedTermNodeId: string | null;
  onFocusTermNodeId: (termNodeId: string | null) => void;
  onJumpToNode: (node: NetworkNode) => void;
  activeDocIndex: number | null;
  onSelectDocIndex: (docIdx: number) => void;
  primarySpans: HighlightSpan[];
  secondarySpans: HighlightSpan[];
  onClose: () => void;
}

export const EntityDocumentPanel: React.FC<EntityDocumentPanelProps> = ({
  entityNode,
  inferredPrimaryCol,
  documents,
  matchingDocIndices,
  connectedTerms,
  focusedTermNodeId,
  onFocusTermNodeId,
  onJumpToNode,
  activeDocIndex,
  onSelectDocIndex,
  primarySpans,
  secondarySpans,
  onClose,
}) => {
  const [showMeta, setShowMeta] = useState(false);
  const [activeHitIdx, setActiveHitIdx] = useState(0);
  const spanRefs = useRef<Map<number, HTMLElement>>(new Map());

  const activeDoc = activeDocIndex !== null ? documents[activeDocIndex] || null : null;

  const sortedPrimary = useMemo(
    () => [...primarySpans].sort((a, b) => a.start - b.start),
    [primarySpans]
  );

  useEffect(() => {
    setActiveHitIdx(0);
  }, [activeDocIndex, focusedTermNodeId, entityNode.id]);

  const focusedSpan = sortedPrimary[activeHitIdx];

  useEffect(() => {
    if (!focusedSpan) return;
    const el = spanRefs.current.get(focusedSpan.start);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [focusedSpan, activeDocIndex]);

  const attrEntries = useMemo(
    () =>
      Object.entries(entityNode.attrs || {}).filter(
        ([k, v]) => k !== "Node_Class" && k !== "Degree" && String(v).trim() !== ""
      ),
    [entityNode]
  );

  return (
    <div className="graph-side-panel">
      {/* Header */}
      <div className="graph-panel-header">
        <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: 10 }}>
          <div style={{ minWidth: 0 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap", marginBottom: 4 }}>
              <span className="doc-code-badge" style={{ background: "#dbeafe", color: "#1d4ed8" }}>
                {matchingDocIndices.length === 1
                  ? "Document Node"
                  : `${inferredPrimaryCol || "2nd Partition"} · ${matchingDocIndices.length} docs`}
              </span>
              {activeDoc && (
                <span style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                  {activeDoc.wordCount.toLocaleString()} words
                </span>
              )}
              {activeDoc?.metadata["date"] && (
                <span className="meta-tag">{activeDoc.metadata["date"]}</span>
              )}
            </div>
            <h3 style={{ margin: 0, fontSize: 16, lineHeight: 1.3 }}>{entityNode.label}</h3>
            {entityNode.id !== entityNode.label && (
              <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 2 }}>
                Node ID: <code>{entityNode.id}</code>
              </div>
            )}
          </div>
          <div style={{ display: "flex", gap: 4 }}>
            {attrEntries.length > 0 && (
              <button
                className={`btn btn-sm${showMeta ? " active" : ""}`}
                onClick={() => setShowMeta((v) => !v)}
                title="Show node attributes"
              >
                <Info size={12} />
                Attrs
              </button>
            )}
            <button className="icon-btn" onClick={onClose} title="Close reader panel">
              <X size={16} />
            </button>
          </div>
        </div>

        {showMeta && attrEntries.length > 0 && (
          <div className="drawer-meta-grid" style={{ marginTop: 8 }}>
            {attrEntries.map(([k, v]) => (
              <div key={k} className="drawer-meta-item">
                <strong>{k}</strong>
                <span>{String(v)}</span>
              </div>
            ))}
          </div>
        )}

        {/* Multi-document selector when 2nd partition aggregates multiple corpus docs */}
        {matchingDocIndices.length > 1 && (
          <div style={{ marginTop: 10, display: "flex", alignItems: "center", gap: 8 }}>
            <FileText size={14} color="var(--brand)" />
            <select
              className="select-sm"
              style={{ flex: 1 }}
              value={activeDocIndex ?? ""}
              onChange={(e) => onSelectDocIndex(Number(e.target.value))}
            >
              {matchingDocIndices.map((dIdx) => {
                const d = documents[dIdx];
                return (
                  <option key={dIdx} value={dIdx}>
                    [{d.docCode}] {d.title} ({d.wordCount.toLocaleString()} words)
                  </option>
                );
              })}
            </select>
          </div>
        )}

        {/* Connected Terms Bar (click to jump/focus term inside document) */}
        {connectedTerms.length > 0 && (
          <div style={{ marginTop: 10 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 5 }}>
              <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--ink-secondary)" }}>
                Connected terms ({connectedTerms.length}) — click to highlight &amp; jump:
              </span>
              {focusedTermNodeId && (
                <button
                  className="btn btn-sm btn-ghost"
                  style={{ padding: "1px 6px", fontSize: 11 }}
                  onClick={() => onFocusTermNodeId(null)}
                >
                  Show all
                </button>
              )}
            </div>
            <div className="graph-nbr-pills">
              {connectedTerms.slice(0, 40).map((ct) => {
                const isFocused = focusedTermNodeId === ct.node.id;
                return (
                  <span
                    key={ct.node.id}
                    className={`variant-pill${isFocused ? " active" : ""}`}
                    onClick={() => onFocusTermNodeId(isFocused ? null : ct.node.id)}
                    title={`Weight ${ct.weight.toFixed(3)} · Raw freq ${ct.rawFreq}. Click to highlight in document.`}
                  >
                    <span>{ct.node.label}</span>
                    <span className="vcount">{ct.rawFreq}</span>
                    <button
                      className="nbr-jump-btn"
                      title={`Switch graph focus to term '${ct.node.label}'`}
                      onClick={(e) => {
                        e.stopPropagation();
                        onJumpToNode(ct.node);
                      }}
                    >
                      <ArrowUpRight size={11} />
                    </button>
                  </span>
                );
              })}
            </div>
          </div>
        )}

        {/* Hit navigation when a connected term is focused */}
        {focusedTermNodeId && (
          <div style={{ marginTop: 8, display: "flex", alignItems: "center", gap: 6 }}>
            {sortedPrimary.length > 0 ? (
              <>
                <button
                  className="btn btn-sm"
                  onClick={() =>
                    setActiveHitIdx((i) => (i - 1 + sortedPrimary.length) % sortedPrimary.length)
                  }
                >
                  <ChevronLeft size={13} />
                </button>
                <span style={{ fontSize: 12, fontWeight: 600, fontVariantNumeric: "tabular-nums" }}>
                  Hit {activeHitIdx + 1} / {sortedPrimary.length} in this document
                </span>
                <button
                  className="btn btn-sm"
                  onClick={() => setActiveHitIdx((i) => (i + 1) % sortedPrimary.length)}
                >
                  <ChevronRight size={13} />
                </button>
              </>
            ) : (
              <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                0 occurrences of selected term in this document
              </span>
            )}
          </div>
        )}
      </div>

      {/* Full Document Text Body */}
      <div className="graph-doc-body">
        {!activeDoc ? (
          <div className="empty-state">
            <h3>No matching document found</h3>
            <p>
              Could not link node <code>{entityNode.id}</code> to a row in the loaded corpus CSV.
              Make sure your <code>*_parsed_corpus_output.csv</code> matches this network export.
            </p>
          </div>
        ) : (
          <HighlightedText
            text={activeDoc.text}
            spans={sortedPrimary}
            secondarySpans={focusedTermNodeId ? secondarySpans : secondarySpans}
            focusedSpanStart={focusedSpan?.start}
            onSpanMount={(start, el) => {
              if (el) spanRefs.current.set(start, el);
              else spanRefs.current.delete(start);
            }}
          />
        )}
      </div>
    </div>
  );
};
