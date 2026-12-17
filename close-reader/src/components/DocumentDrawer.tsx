import React, { useEffect, useMemo, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Info, Sparkles, X } from "lucide-react";
import type { CorpusDocument, HighlightSpan } from "../types/lexiscape";
import { HighlightedText } from "./HighlightedText";

interface DocumentDrawerProps {
  doc: CorpusDocument;
  primarySpans: HighlightSpan[];
  secondarySpans: HighlightSpan[];
  initialFocusStart: number;
  highlightCurated: boolean;
  onToggleHighlightCurated: (val: boolean) => void;
  hasCuratedTerms: boolean;
  onClose: () => void;
}

export const DocumentDrawer: React.FC<DocumentDrawerProps> = ({
  doc,
  primarySpans,
  secondarySpans,
  initialFocusStart,
  highlightCurated,
  onToggleHighlightCurated,
  hasCuratedTerms,
  onClose,
}) => {
  const [showMeta, setShowMeta] = useState(false);
  const [activeIdx, setActiveIdx] = useState(0);
  const spanRefs = useRef<Map<number, HTMLElement>>(new Map());

  const sortedPrimary = useMemo(
    () => [...primarySpans].sort((a, b) => a.start - b.start),
    [primarySpans]
  );

  // Locate the span closest to `initialFocusStart` on open
  useEffect(() => {
    if (sortedPrimary.length === 0) {
      setActiveIdx(0);
      return;
    }
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < sortedPrimary.length; i++) {
      const dist = Math.abs(sortedPrimary[i].start - initialFocusStart);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    setActiveIdx(bestIdx);
  }, [doc.id, initialFocusStart, sortedPrimary]);

  const focusedSpan = sortedPrimary[activeIdx];

  // Scroll the focused span cleanly into the center of the reading drawer
  useEffect(() => {
    if (!focusedSpan) return;
    const el = spanRefs.current.get(focusedSpan.start);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [focusedSpan, doc.id]);

  // Close on Escape
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const metaEntries = useMemo(
    () => Object.entries(doc.metadata).filter(([, v]) => v && v.trim().length > 0),
    [doc.metadata]
  );

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div className="doc-drawer" onClick={(e) => e.stopPropagation()} role="dialog" aria-label={doc.title}>
        <div className="drawer-header">
          <div className="drawer-title-row">
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 4 }}>
                <span className="doc-code-badge">{doc.docCode}</span>
                <span style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                  {doc.wordCount.toLocaleString()} words
                </span>
                {doc.metadata["date"] && (
                  <span className="meta-tag">{doc.metadata["date"]}</span>
                )}
              </div>
              <h3>{doc.title}</h3>
            </div>
            <button className="icon-btn" onClick={onClose} title="Close document (Esc)">
              <X size={18} />
            </button>
          </div>

          <div className="drawer-toolbar">
            {/* Hit navigation */}
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              {sortedPrimary.length > 0 ? (
                <>
                  <button
                    className="btn btn-sm"
                    onClick={() =>
                      setActiveIdx((i) => (i - 1 + sortedPrimary.length) % sortedPrimary.length)
                    }
                    title="Previous occurrence in document"
                  >
                    <ChevronLeft size={13} />
                  </button>
                  <span style={{ fontSize: 12, fontWeight: 600, fontVariantNumeric: "tabular-nums" }}>
                    Hit {activeIdx + 1} / {sortedPrimary.length}
                  </span>
                  <button
                    className="btn btn-sm"
                    onClick={() => setActiveIdx((i) => (i + 1) % sortedPrimary.length)}
                    title="Next occurrence in document"
                  >
                    <ChevronRight size={13} />
                  </button>
                </>
              ) : (
                <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>Full document</span>
              )}
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              {hasCuratedTerms && (
                <button
                  className={`btn btn-sm${highlightCurated ? " active" : ""}`}
                  onClick={() => onToggleHighlightCurated(!highlightCurated)}
                  title="Underline other curated/extracted LexiScape terms appearing in this document"
                >
                  <Sparkles size={12} />
                  Other LexiScape terms
                </button>
              )}
              {metaEntries.length > 0 && (
                <button
                  className={`btn btn-sm${showMeta ? " active" : ""}`}
                  onClick={() => setShowMeta((v) => !v)}
                >
                  <Info size={12} />
                  Metadata ({metaEntries.length})
                </button>
              )}
            </div>
          </div>

          {showMeta && (
            <div className="drawer-meta-grid">
              {metaEntries.map(([k, v]) => (
                <div key={k} className="drawer-meta-item">
                  <strong>{k}</strong>
                  <span>{v}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="drawer-body">
          <HighlightedText
            text={doc.text}
            spans={sortedPrimary}
            secondarySpans={highlightCurated ? secondarySpans : undefined}
            focusedSpanStart={focusedSpan?.start}
            onSpanMount={(start, el) => {
              if (el) spanRefs.current.set(start, el);
              else spanRefs.current.delete(start);
            }}
          />
        </div>
      </div>
    </div>
  );
};
