import React from "react";
import type { HighlightSpan } from "../types/lexiscape";

interface HighlightedTextProps {
  text: string;
  spans: HighlightSpan[];
  /** Optional span index (in full-doc coordinates or relative) to highlight & attach a ref to */
  focusedSpanStart?: number;
  secondarySpans?: HighlightSpan[];
  onSpanMount?: (start: number, el: HTMLElement | null) => void;
}

export function groupClassName(groupIndex: number): string {
  return `hl-g${Math.abs(groupIndex) % 7}`;
}

export const HighlightedText: React.FC<HighlightedTextProps> = ({
  text,
  spans,
  focusedSpanStart,
  secondarySpans,
  onSpanMount,
}) => {
  // Merge primary + optional secondary spans (primary always wins on overlap)
  interface RenderSpan {
    start: number;
    end: number;
    className: string;
    title: string;
    isPrimary: boolean;
  }

  const primarySorted = [...spans].sort((a, b) => a.start - b.start || b.end - a.end);
  const merged: RenderSpan[] = [];

  for (const sp of primarySorted) {
    if (merged.length > 0 && sp.start < merged[merged.length - 1].end) continue;
    merged.push({
      start: sp.start,
      end: sp.end,
      className: groupClassName(sp.groupIndex),
      title: `${sp.termLabel} (matched: ${sp.matchedVariant})`,
      isPrimary: true,
    });
  }

  if (secondarySpans && secondarySpans.length > 0) {
    const combined: RenderSpan[] = [...merged];
    for (const sec of secondarySpans) {
      const overlapsPrimary = merged.some((p) => sec.start < p.end && sec.end > p.start);
      if (overlapsPrimary) continue;
      combined.push({
        start: sec.start,
        end: sec.end,
        className: "hl-secondary",
        title: `Curated term: ${sec.termLabel}`,
        isPrimary: false,
      });
    }
    combined.sort((a, b) => a.start - b.start || b.end - a.end);
    // Deduplicate secondary overlaps
    merged.length = 0;
    for (const sp of combined) {
      if (merged.length > 0 && sp.start < merged[merged.length - 1].end) continue;
      merged.push(sp);
    }
  }

  if (merged.length === 0) {
    return <>{text}</>;
  }

  const nodes: React.ReactNode[] = [];
  let cursor = 0;
  for (let i = 0; i < merged.length; i++) {
    const sp = merged[i];
    if (sp.start > cursor) {
      nodes.push(text.slice(cursor, sp.start));
    }
    const isFocused = sp.isPrimary && focusedSpanStart !== undefined && sp.start === focusedSpanStart;
    nodes.push(
      <mark
        key={`${sp.start}-${sp.end}-${i}`}
        className={`${sp.className}${isFocused ? " hl-active-focus" : ""}`}
        title={sp.title}
        ref={
          sp.isPrimary && onSpanMount
            ? (el) => {
                onSpanMount(sp.start, el);
              }
            : undefined
        }
      >
        {text.slice(sp.start, sp.end)}
      </mark>
    );
    cursor = sp.end;
  }
  if (cursor < text.length) {
    nodes.push(text.slice(cursor));
  }

  return <>{nodes}</>;
};
