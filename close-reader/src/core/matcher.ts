import type {
  ContextMode,
  CorpusDocument,
  DocumentHighlightsRequest,
  DocumentHighlightsResponse,
  ExcerptHit,
  FacetColumn,
  FacetDistribution,
  HighlightSpan,
  MatchOptions,
  SearchRequest,
  SearchResponse,
  TargetTermSpec,
  VariantStat,
} from "../types/lexiscape";

const UNICODE_WORD_TOKEN_RE = /[\p{L}\p{N}_]+/gu;
const UNICODE_WORD_CHAR_RE = /[\p{L}\p{N}_]/u;
const FIRST_WORD_RE = /^[\p{L}\p{N}_]+/u;
const WS_COLLAPSE_RE = /\s+/g;

const ABBREVIATIONS = new Set([
  "u.s", "u.k", "e.u", "u.n", "mr", "mrs", "ms", "dr", "prof", "rep", "sen",
  "pres", "gov", "gen", "col", "lt", "sgt", "st", "vs", "etc", "e.g", "i.e",
  "no", "nos", "art", "sec", "fig", "inc", "ltd", "corp", "co", "jr", "sr",
  "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
  "comm", "dept", "al", "cf", "pp", "vol", "ed", "eds",
]);

interface RawSpan {
  start: number;
  end: number;
  matchedVariant: string;
  termId: string;
  termLabel: string;
  groupIndex: number;
}

interface VariantEntry {
  normVariant: string;
  displayVariant: string;
  length: number;
  termId: string;
  termLabel: string;
  groupIndex: number;
}

function escapeRegex(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function isWordCharAt(text: string, idx: number): boolean {
  if (idx < 0 || idx >= text.length) return false;
  return UNICODE_WORD_CHAR_RE.test(text[idx]);
}

/**
 * Splits a document into sentence [start, end] ranges with abbreviation awareness.
 */
export function computeSentenceRanges(text: string): [number, number][] {
  const n = text.length;
  if (n === 0) return [];
  const ranges: [number, number][] = [];
  let segStart = 0;

  // Trim leading whitespace
  while (segStart < n && /\s/.test(text[segStart])) segStart++;

  for (let i = segStart; i < n; i++) {
    const ch = text[i];

    // Blank line always ends a sentence/paragraph
    if (ch === "\n") {
      let j = i + 1;
      while (j < n && (text[j] === " " || text[j] === "\t" || text[j] === "\r")) j++;
      if (j < n && text[j] === "\n") {
        let end = i;
        while (end > segStart && /\s/.test(text[end - 1])) end--;
        if (end > segStart) ranges.push([segStart, end]);
        while (j < n && /\s/.test(text[j])) j++;
        segStart = j;
        i = j - 1;
        continue;
      }
    }

    if (ch === "." || ch === "!" || ch === "?") {
      // Advance past closing quotes/parens or ellipsis
      let endPunct = i;
      while (endPunct + 1 < n && (text[endPunct + 1] === "." || text[endPunct + 1] === "!" || text[endPunct + 1] === "?")) {
        endPunct++;
      }
      let after = endPunct + 1;
      while (after < n && (text[after] === '"' || text[after] === "'" || text[after] === "”" || text[after] === "’" || text[after] === ")" || text[after] === "]")) {
        after++;
      }

      const isBoundaryWhitespace = after >= n || /\s/.test(text[after]);
      if (!isBoundaryWhitespace) continue;

      // Check abbreviations on single period
      if (ch === "." && endPunct === i) {
        // Grab preceding token(s) like "U.S" or "Rep" or single initial "J"
        let tokStart = i - 1;
        while (tokStart >= segStart && /[\p{L}\p{N}.]/u.test(text[tokStart])) {
          tokStart--;
        }
        const tokenBefore = text.slice(tokStart + 1, i).toLowerCase();
        if (
          ABBREVIATIONS.has(tokenBefore) ||
          (tokenBefore.length === 1 && /[\p{L}]/u.test(tokenBefore)) ||
          /^(?:[a-z]\.)+[a-z]$/.test(tokenBefore)
        ) {
          continue;
        }
      }

      if (after > segStart) {
        ranges.push([segStart, after]);
      }
      let nextStart = after;
      while (nextStart < n && /\s/.test(text[nextStart])) nextStart++;
      segStart = nextStart;
      i = nextStart - 1;
    }
  }

  let tailEnd = n;
  while (tailEnd > segStart && /\s/.test(text[tailEnd - 1])) tailEnd--;
  if (tailEnd > segStart) {
    ranges.push([segStart, tailEnd]);
  }
  return ranges;
}

/**
 * Splits a document into paragraph [start, end] ranges.
 * Clamps extremely long unbroken OCR blocks (~1,800 chars) around matches so cards remain readable.
 */
export function computeParagraphRanges(text: string): [number, number][] {
  const n = text.length;
  if (n === 0) return [];
  const hasDoubleNewline = /\n\s*\n/.test(text);
  const splitRe = hasDoubleNewline ? /\r?\n[ \t]*\r?\n+/g : /\r?\n+/g;
  const ranges: [number, number][] = [];
  let cursor = 0;
  let m: RegExpExecArray | null;
  while ((m = splitRe.exec(text)) !== null) {
    let s = cursor;
    let e = m.index;
    while (s < e && /\s/.test(text[s])) s++;
    while (e > s && /\s/.test(text[e - 1])) e--;
    if (e > s) ranges.push([s, e]);
    cursor = m.index + m[0].length;
  }
  let s = cursor;
  let e = n;
  while (s < e && /\s/.test(text[s])) s++;
  while (e > s && /\s/.test(text[e - 1])) e--;
  if (e > s) ranges.push([s, e]);
  return ranges;
}

function findRangeIndex(ranges: [number, number][], pos: number): number {
  let lo = 0;
  let hi = ranges.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const [s, e] = ranges[mid];
    if (pos < s) {
      hi = mid - 1;
    } else if (pos >= e) {
      lo = mid + 1;
    } else {
      return mid;
    }
  }
  return Math.max(0, Math.min(ranges.length - 1, lo));
}

function extractKwic(text: string, start: number, end: number, windowChars = 95): {
  kwicLeft: string;
  kwicRight: string;
  leftSortKey: string;
  rightSortKey: string;
} {
  const rawLeftStart = Math.max(0, start - windowChars);
  const rawRightEnd = Math.min(text.length, end + windowChars);

  let leftSlice = text.slice(rawLeftStart, start).replace(WS_COLLAPSE_RE, " ");
  if (rawLeftStart > 0) {
    const firstSpace = leftSlice.indexOf(" ");
    if (firstSpace >= 0 && firstSpace < 24) {
      leftSlice = "…" + leftSlice.slice(firstSpace);
    } else {
      leftSlice = "…" + leftSlice;
    }
  }

  let rightSlice = text.slice(end, rawRightEnd).replace(WS_COLLAPSE_RE, " ");
  if (rawRightEnd < text.length) {
    const lastSpace = rightSlice.lastIndexOf(" ");
    if (lastSpace > rightSlice.length - 24 && lastSpace > 0) {
      rightSlice = rightSlice.slice(0, lastSpace) + "…";
    } else {
      rightSlice = rightSlice + "…";
    }
  }

  const leftWords = leftSlice.trim().match(/[\p{L}\p{N}_]+/gu);
  const rightWords = rightSlice.trim().match(/[\p{L}\p{N}_]+/gu);
  const leftSortKey = leftWords && leftWords.length > 0 ? leftWords[leftWords.length - 1].toLowerCase() : "";
  const rightSortKey = rightWords && rightWords.length > 0 ? rightWords[0].toLowerCase() : "";

  return {
    kwicLeft: leftSlice,
    kwicRight: rightSlice,
    leftSortKey,
    rightSortKey,
  };
}

/**
 * In-memory corpus search engine designed to run inside a Web Worker (or directly in tests).
 * Ports LexiScape's exact surface-variant longest-match word-trie semantics.
 */
export class CorpusSearchEngine {
  private docs: CorpusDocument[] = [];
  private lowerTexts: string[] = [];
  private facetColumns: FacetColumn[] = [];
  /** Inverted index: lowercase word token -> sorted list of doc indices */
  private invertedIndex = new Map<string, number[]>();
  private sentenceCache = new Map<number, [number, number][]>();
  private paragraphCache = new Map<number, [number, number][]>();

  public loadCorpus(docs: CorpusDocument[], facetColumns: FacetColumn[]): { docCount: number; vocabSize: number; indexMs: number } {
    const t0 = performance.now();
    this.docs = docs;
    this.facetColumns = facetColumns;
    this.lowerTexts = new Array(docs.length);
    this.invertedIndex.clear();
    this.sentenceCache.clear();
    this.paragraphCache.clear();

    for (let docIdx = 0; docIdx < docs.length; docIdx++) {
      const lower = (docs[docIdx].text || "").toLowerCase();
      this.lowerTexts[docIdx] = lower;

      const seenInDoc = new Set<string>();
      UNICODE_WORD_TOKEN_RE.lastIndex = 0;
      let m: RegExpExecArray | null;
      while ((m = UNICODE_WORD_TOKEN_RE.exec(lower)) !== null) {
        const tok = m[0];
        if (!seenInDoc.has(tok)) {
          seenInDoc.add(tok);
          let list = this.invertedIndex.get(tok);
          if (!list) {
            list = [];
            this.invertedIndex.set(tok, list);
          }
          list.push(docIdx);
        }
      }
    }

    return {
      docCount: docs.length,
      vocabSize: this.invertedIndex.size,
      indexMs: Math.round(performance.now() - t0),
    };
  }

  private getSentences(docIdx: number): [number, number][] {
    let cached = this.sentenceCache.get(docIdx);
    if (!cached) {
      cached = computeSentenceRanges(this.docs[docIdx].text || "");
      this.sentenceCache.set(docIdx, cached);
    }
    return cached;
  }

  private getParagraphs(docIdx: number): [number, number][] {
    let cached = this.paragraphCache.get(docIdx);
    if (!cached) {
      cached = computeParagraphRanges(this.docs[docIdx].text || "");
      this.paragraphCache.set(docIdx, cached);
    }
    return cached;
  }

  private docPassesMetadata(doc: CorpusDocument, filters: Record<string, string[]>): boolean {
    for (const [col, allowed] of Object.entries(filters)) {
      if (!allowed || allowed.length === 0) continue;
      const val = doc.metadata[col] || "";
      if (!allowed.includes(val)) return false;
    }
    return true;
  }

  /**
   * Uses the inverted token index to narrow down candidate documents in O(postings)
   * when word boundaries are enabled and variants start with word tokens.
   */
  private getCandidateDocIndices(entries: VariantEntry[], options: MatchOptions): number[] {
    if (!options.wordBoundaries || entries.length === 0) {
      return Array.from({ length: this.docs.length }, (_, i) => i);
    }

    const candidateSet = new Set<number>();
    for (const entry of entries) {
      const lowerVar = entry.displayVariant.toLowerCase();
      const tokens = lowerVar.match(/[\p{L}\p{N}_]+/gu);
      if (!tokens || tokens.length === 0) {
        // Fallback to full scan if a variant has no word chars
        return Array.from({ length: this.docs.length }, (_, i) => i);
      }
      // Intersect postings of all tokens in this variant (starting from rarest token!)
      const lists: number[][] = [];
      let impossible = false;
      for (const tok of tokens) {
        const postings = this.invertedIndex.get(tok);
        if (!postings || postings.length === 0) {
          impossible = true;
          break;
        }
        lists.push(postings);
      }
      if (impossible) continue;
      lists.sort((a, b) => a.length - b.length);
      let current = lists[0];
      for (let i = 1; i < lists.length; i++) {
        const nextSet = new Set(lists[i]);
        current = current.filter((id) => nextSet.has(id));
        if (current.length === 0) break;
      }
      for (const docIdx of current) candidateSet.add(docIdx);
    }

    return Array.from(candidateSet).sort((a, b) => a - b);
  }

  private buildVariantEntries(targets: TargetTermSpec[], options: MatchOptions, variantFilter: string | null): VariantEntry[] {
    const entries: VariantEntry[] = [];
    const seen = new Set<string>();

    for (const target of targets) {
      for (const rawVar of target.variants) {
        const cleaned = rawVar.trim();
        if (!cleaned) continue;
        if (variantFilter && cleaned.toLowerCase() !== variantFilter.toLowerCase()) {
          continue;
        }
        const norm = options.caseSensitive ? cleaned : cleaned.toLowerCase();
        const dedupKey = options.nonOverlappingLongest ? norm : `${target.id}::${norm}`;
        if (seen.has(dedupKey)) continue;
        seen.add(dedupKey);
        entries.push({
          normVariant: norm,
          displayVariant: cleaned,
          length: norm.length,
          termId: target.id,
          termLabel: target.label,
          groupIndex: target.groupIndex,
        });
      }
    }

    // Longest-first order guarantees longest-match priority
    entries.sort((a, b) => b.length - a.length);
    return entries;
  }

  /**
   * Scans a single document text for all variant matches using LexiScape's
   * exact word-trie longest-match logic (or independent regex fallback).
   */
  private scanDocument(
    docIdx: number,
    entries: VariantEntry[],
    options: MatchOptions,
    byFirstWord: Map<string, VariantEntry[]> | null
  ): RawSpan[] {
    const rawText = this.docs[docIdx]?.text || "";
    if (!rawText || entries.length === 0) return [];
    const scanText = options.caseSensitive ? rawText : this.lowerTexts[docIdx];
    const textLen = scanText.length;

    // Fast path: non-overlapping longest-match word-trie (mirrors indexing.py `_scan_text_word_trie`)
    if (options.nonOverlappingLongest && byFirstWord !== null) {
      const spans: RawSpan[] = [];
      let cursor = 0;
      UNICODE_WORD_TOKEN_RE.lastIndex = 0;
      let m: RegExpExecArray | null;
      while ((m = UNICODE_WORD_TOKEN_RE.exec(scanText)) !== null) {
        const start = m.index;
        if (start < cursor) continue;
        const cands = byFirstWord.get(m[0]);
        if (!cands) continue;
        for (const cand of cands) {
          const end = start + cand.length;
          if (end <= textLen && scanText.startsWith(cand.normVariant, start)) {
            if (end === textLen || !isWordCharAt(scanText, end)) {
              spans.push({
                start,
                end,
                matchedVariant: cand.displayVariant,
                termId: cand.termId,
                termLabel: cand.termLabel,
                groupIndex: cand.groupIndex,
              });
              cursor = end;
              break;
            }
          }
        }
      }
      return spans;
    }

    // Fallback: regex alternation (handles non-word-initial variants or wordBoundaries=false or overlapping mode)
    const spans: RawSpan[] = [];
    if (options.nonOverlappingLongest) {
      const patBody = entries.map((e) => escapeRegex(e.normVariant)).join("|");
      const entryByNorm = new Map(entries.map((e) => [e.normVariant, e]));
      const re = new RegExp(patBody, "gu");
      let m: RegExpExecArray | null;
      while ((m = re.exec(scanText)) !== null) {
        const start = m.index;
        const end = start + m[0].length;
        if (options.wordBoundaries) {
          if (isWordCharAt(scanText, start - 1) || isWordCharAt(scanText, end)) {
            re.lastIndex = start + 1;
            continue;
          }
        }
        const entry = entryByNorm.get(m[0]);
        if (entry) {
          spans.push({
            start,
            end,
            matchedVariant: entry.displayVariant,
            termId: entry.termId,
            termLabel: entry.termLabel,
            groupIndex: entry.groupIndex,
          });
        }
      }
    } else {
      // Independent per-term scanning (allows nested/overlapping hits)
      for (const entry of entries) {
        const re = new RegExp(escapeRegex(entry.normVariant), "gu");
        let m: RegExpExecArray | null;
        while ((m = re.exec(scanText)) !== null) {
          const start = m.index;
          const end = start + m[0].length;
          if (options.wordBoundaries) {
            if (isWordCharAt(scanText, start - 1) || isWordCharAt(scanText, end)) {
              continue;
            }
          }
          spans.push({
            start,
            end,
            matchedVariant: entry.displayVariant,
            termId: entry.termId,
            termLabel: entry.termLabel,
            groupIndex: entry.groupIndex,
          });
        }
      }
      spans.sort((a, b) => a.start - b.start || b.end - a.end);
    }

    return spans;
  }

  private prepareFirstWordMap(entries: VariantEntry[], options: MatchOptions): Map<string, VariantEntry[]> | null {
    if (!options.wordBoundaries || !options.nonOverlappingLongest || entries.length === 0) {
      return null;
    }
    const allStartWord = entries.every((e) => FIRST_WORD_RE.test(e.normVariant));
    if (!allStartWord) return null;

    const map = new Map<string, VariantEntry[]>();
    for (const e of entries) {
      const fm = e.normVariant.match(FIRST_WORD_RE);
      if (!fm) return null;
      const fw = fm[0];
      let arr = map.get(fw);
      if (!arr) {
        arr = [];
        map.set(fw, arr);
      }
      arr.push(e);
    }
    for (const arr of map.values()) {
      arr.sort((a, b) => b.length - a.length);
    }
    return map;
  }

  private getExcerptWindow(
    docIdx: number,
    spanStart: number,
    spanEnd: number,
    contextMode: ContextMode,
    sentenceRadius: number
  ): { start: number; end: number } {
    const text = this.docs[docIdx].text || "";
    const textLen = text.length;

    if (contextMode === "paragraph") {
      const paras = this.getParagraphs(docIdx);
      if (paras.length > 0) {
        const idx = findRangeIndex(paras, spanStart);
        let [ps, pe] = paras[idx];
        // Clamp huge unbroken OCR blocks (~1,800 chars) gracefully around the hit
        if (pe - ps > 1800) {
          ps = Math.max(ps, spanStart - 750);
          pe = Math.min(pe, spanEnd + 750);
        }
        return { start: ps, end: pe };
      }
    }

    // Sentence or KWIC (we still provide sentence excerpt for expansion/copying)
    const sents = this.getSentences(docIdx);
    if (sents.length > 0) {
      const idx = findRangeIndex(sents, spanStart);
      const radius = contextMode === "kwic" ? 0 : Math.max(0, Math.min(3, sentenceRadius));
      const first = Math.max(0, idx - radius);
      const last = Math.min(sents.length - 1, idx + radius);
      let s = sents[first][0];
      let e = sents[last][1];
      if (e - s > 2200) {
        s = Math.max(s, spanStart - 800);
        e = Math.min(e, spanEnd + 800);
      }
      return { start: s, end: e };
    }

    return {
      start: Math.max(0, spanStart - 160),
      end: Math.min(textLen, spanEnd + 160),
    };
  }

  private buildHighlightSpansInWindow(
    rawText: string,
    allDocSpans: RawSpan[],
    winStart: number,
    winEnd: number
  ): HighlightSpan[] {
    const out: HighlightSpan[] = [];
    for (const sp of allDocSpans) {
      if (sp.end <= winStart) continue;
      if (sp.start >= winEnd) break;
      const relStart = Math.max(0, sp.start - winStart);
      const relEnd = Math.min(winEnd - winStart, sp.end - winStart);
      if (relEnd > relStart) {
        out.push({
          start: relStart,
          end: relEnd,
          matchedText: rawText.slice(sp.start, sp.end),
          matchedVariant: sp.matchedVariant,
          termId: sp.termId,
          termLabel: sp.termLabel,
          groupIndex: sp.groupIndex,
        });
      }
    }
    return out;
  }

  public search(req: SearchRequest): SearchResponse {
    const t0 = performance.now();
    const maxHits = req.maxHits ?? 2500;

    // Build all variant entries WITHOUT variantFilter first so we can report accurate variant breakdown!
    const allEntries = this.buildVariantEntries(req.targets, req.matchOptions, null);
    const byFirstWord = this.prepareFirstWordMap(allEntries, req.matchOptions);
    let candidateDocs = this.getCandidateDocIndices(allEntries, req.matchOptions);
    if (req.allowedDocIndices && req.allowedDocIndices.length > 0) {
      const allowedSet = new Set(req.allowedDocIndices);
      candidateDocs = candidateDocs.filter((idx) => allowedSet.has(idx));
    } else if (req.allowedDocIndices && req.allowedDocIndices.length === 0) {
      candidateDocs = [];
    }

    const variantHitCounts = new Map<string, { display: string; count: number; docs: Set<number> }>();
    const termHitStats = new Map<string, { label: string; groupIndex: number; count: number; docs: Set<number> }>();
    for (const t of req.targets) {
      termHitStats.set(t.id, { label: t.label, groupIndex: t.groupIndex, count: 0, docs: new Set() });
    }

    // Track metadata distributions across all hits (after metadata filters)
    const facetAcc = new Map<string, Map<string, { hits: number; docs: Set<number> }>>();
    for (const fc of this.facetColumns) {
      facetAcc.set(fc.column, new Map());
    }

    const hits: ExcerptHit[] = [];
    let totalHits = 0;
    const matchedDocIndices = new Set<number>();
    const activeVariantFilter = req.variantFilter ? req.variantFilter.toLowerCase() : null;

    for (const docIdx of candidateDocs) {
      const doc = this.docs[docIdx];
      if (!this.docPassesMetadata(doc, req.metadataFilters)) continue;

      const rawSpans = this.scanDocument(docIdx, allEntries, req.matchOptions, byFirstWord);
      if (rawSpans.length === 0) continue;

      // Record variant stats across all matching spans in this document
      for (const sp of rawSpans) {
        const vk = sp.matchedVariant.toLowerCase();
        let vs = variantHitCounts.get(vk);
        if (!vs) {
          vs = { display: sp.matchedVariant, count: 0, docs: new Set() };
          variantHitCounts.set(vk, vs);
        }
        vs.count++;
        vs.docs.add(docIdx);
      }

      // Apply optional single-variant filter
      const filteredSpans = activeVariantFilter
        ? rawSpans.filter((sp) => sp.matchedVariant.toLowerCase() === activeVariantFilter)
        : rawSpans;
      if (filteredSpans.length === 0) continue;

      // Co-occurrence mode (Compare Pair: require >=2 distinct groups)
      if (req.requireCooccurrence && req.targets.length >= 2) {
        const distinctGroupsInDoc = new Set(filteredSpans.map((s) => s.groupIndex));
        if (distinctGroupsInDoc.size < 2) continue;

        const scope = req.cooccurrenceScope || "sentence";
        if (scope === "document") {
          matchedDocIndices.add(docIdx);
          this.accumulateDocStats(docIdx, doc, filteredSpans, termHitStats, facetAcc);
          totalHits += filteredSpans.length;
          if (hits.length < maxHits) {
            for (let si = 0; si < filteredSpans.length && hits.length < maxHits; si++) {
              hits.push(this.makeExcerptHit(docIdx, doc, filteredSpans[si], filteredSpans, req.contextMode, req.sentenceRadius, si));
            }
          }
        } else {
          // Group spans by paragraph or sentence window and emit windows containing >=2 groups
          const units = scope === "paragraph" ? this.getParagraphs(docIdx) : this.getSentences(docIdx);
          const spansByUnit = new Map<number, RawSpan[]>();
          for (const sp of filteredSpans) {
            const uIdx = units.length > 0 ? findRangeIndex(units, sp.start) : 0;
            let list = spansByUnit.get(uIdx);
            if (!list) {
              list = [];
              spansByUnit.set(uIdx, list);
            }
            list.push(sp);
          }

          const emittedUnitWindows = new Set<string>();
          for (const [uIdx] of spansByUnit) {
            const radius = scope === "sentence" ? Math.max(0, Math.min(2, req.sentenceRadius)) : 0;
            const winFirst = Math.max(0, uIdx - radius);
            const winLast = Math.min(Math.max(0, units.length - 1), uIdx + radius);
            const winKey = `${winFirst}:${winLast}`;
            if (emittedUnitWindows.has(winKey)) continue;

            const winStart = units.length > 0 ? units[winFirst][0] : 0;
            const winEnd = units.length > 0 ? units[winLast][1] : doc.text.length;
            const windowSpans = filteredSpans.filter((sp) => sp.start >= winStart && sp.end <= winEnd);
            const groupsHere = new Set(windowSpans.map((sp) => sp.groupIndex));
            if (groupsHere.size < 2) continue;

            emittedUnitWindows.add(winKey);
            matchedDocIndices.add(docIdx);
            totalHits++;

            // Update stats for co-occurring spans
            for (const sp of windowSpans) {
              const ts = termHitStats.get(sp.termId);
              if (ts) {
                ts.count++;
                ts.docs.add(docIdx);
              }
            }
            this.accumulateFacetHit(docIdx, doc, 1, facetAcc);

            if (hits.length < maxHits) {
              const primary = windowSpans[0];
              const kwic = extractKwic(doc.text, primary.start, primary.end);
              const clampedStart = winEnd - winStart > 2200 ? Math.max(winStart, primary.start - 700) : winStart;
              const clampedEnd = winEnd - winStart > 2200 ? Math.min(winEnd, primary.end + 700) : winEnd;
              const relSpans = this.buildHighlightSpansInWindow(doc.text, filteredSpans, clampedStart, clampedEnd);

              hits.push({
                hitId: `${docIdx}:${clampedStart}:${clampedEnd}`,
                docIndex: docIdx,
                docId: doc.id,
                docStart: primary.start,
                docEnd: primary.end,
                matchedText: doc.text.slice(primary.start, primary.end),
                matchedVariant: primary.matchedVariant,
                termId: primary.termId,
                termLabel: primary.termLabel,
                groupIndex: primary.groupIndex,
                kwicLeft: kwic.kwicLeft,
                kwicRight: kwic.kwicRight,
                leftSortKey: kwic.leftSortKey,
                rightSortKey: kwic.rightSortKey,
                excerptStart: clampedStart,
                excerptEnd: clampedEnd,
                excerptText: doc.text.slice(clampedStart, clampedEnd),
                spans: relSpans,
              });
            }
          }
        }
        continue;
      }

      // Standard single-term / compare / cluster mode
      matchedDocIndices.add(docIdx);
      this.accumulateDocStats(docIdx, doc, filteredSpans, termHitStats, facetAcc);
      totalHits += filteredSpans.length;

      if (hits.length < maxHits) {
        for (let si = 0; si < filteredSpans.length && hits.length < maxHits; si++) {
          hits.push(
            this.makeExcerptHit(
              docIdx,
              doc,
              filteredSpans[si],
              filteredSpans,
              req.contextMode,
              req.sentenceRadius,
              si
            )
          );
        }
      }
    }

    // Apply KWIC / excerpt sorting
    if (req.kwicSort === "left") {
      hits.sort((a, b) => a.leftSortKey.localeCompare(b.leftSortKey) || a.docIndex - b.docIndex);
    } else if (req.kwicSort === "right") {
      hits.sort((a, b) => a.rightSortKey.localeCompare(b.rightSortKey) || a.docIndex - b.docIndex);
    } else if (req.kwicSort === "variant") {
      hits.sort((a, b) => a.matchedVariant.toLowerCase().localeCompare(b.matchedVariant.toLowerCase()) || a.docIndex - b.docIndex);
    }

    const variantStats: VariantStat[] = Array.from(variantHitCounts.values())
      .map((v) => ({ variant: v.display, count: v.count, docCount: v.docs.size }))
      .sort((a, b) => b.count - a.count || a.variant.localeCompare(b.variant));

    const termStats = Array.from(termHitStats.entries())
      .map(([termId, v]) => ({
        termId,
        label: v.label,
        groupIndex: v.groupIndex,
        hitCount: v.count,
        docCount: v.docs.size,
      }))
      .sort((a, b) => b.hitCount - a.hitCount);

    const facetDistributions: Record<string, FacetDistribution> = {};
    for (const [col, valMap] of facetAcc.entries()) {
      const buckets = Array.from(valMap.entries())
        .map(([value, acc]) => ({ value, hitCount: acc.hits, docCount: acc.docs.size }))
        .sort((a, b) => b.hitCount - a.hitCount || a.value.localeCompare(b.value));
      facetDistributions[col] = { column: col, buckets };
    }

    return {
      hits,
      totalHits,
      matchedDocCount: matchedDocIndices.size,
      truncated: totalHits > hits.length,
      variantStats,
      termStats,
      facetDistributions,
      elapsedMs: Math.round(performance.now() - t0),
    };
  }

  private accumulateDocStats(
    docIdx: number,
    doc: CorpusDocument,
    spans: RawSpan[],
    termHitStats: Map<string, { label: string; groupIndex: number; count: number; docs: Set<number> }>,
    facetAcc: Map<string, Map<string, { hits: number; docs: Set<number> }>>
  ) {
    for (const sp of spans) {
      const ts = termHitStats.get(sp.termId);
      if (ts) {
        ts.count++;
        ts.docs.add(docIdx);
      }
    }
    this.accumulateFacetHit(docIdx, doc, spans.length, facetAcc);
  }

  private accumulateFacetHit(
    docIdx: number,
    doc: CorpusDocument,
    hitDelta: number,
    facetAcc: Map<string, Map<string, { hits: number; docs: Set<number> }>>
  ) {
    for (const [col, valMap] of facetAcc.entries()) {
      const val = doc.metadata[col];
      if (!val) continue;
      let bucket = valMap.get(val);
      if (!bucket) {
        bucket = { hits: 0, docs: new Set() };
        valMap.set(val, bucket);
      }
      bucket.hits += hitDelta;
      bucket.docs.add(docIdx);
    }
  }

  private makeExcerptHit(
    docIdx: number,
    doc: CorpusDocument,
    primary: RawSpan,
    allDocSpans: RawSpan[],
    contextMode: ContextMode,
    sentenceRadius: number,
    spanOrdinal: number
  ): ExcerptHit {
    const kwic = extractKwic(doc.text, primary.start, primary.end);
    const win = this.getExcerptWindow(docIdx, primary.start, primary.end, contextMode, sentenceRadius);
    const relSpans = this.buildHighlightSpansInWindow(doc.text, allDocSpans, win.start, win.end);

    return {
      hitId: `${docIdx}:${primary.start}:${spanOrdinal}`,
      docIndex: docIdx,
      docId: doc.id,
      docStart: primary.start,
      docEnd: primary.end,
      matchedText: doc.text.slice(primary.start, primary.end),
      matchedVariant: primary.matchedVariant,
      termId: primary.termId,
      termLabel: primary.termLabel,
      groupIndex: primary.groupIndex,
      kwicLeft: kwic.kwicLeft,
      kwicRight: kwic.kwicRight,
      leftSortKey: kwic.leftSortKey,
      rightSortKey: kwic.rightSortKey,
      excerptStart: win.start,
      excerptEnd: win.end,
      excerptText: doc.text.slice(win.start, win.end),
      spans: relSpans,
    };
  }

  /**
   * Computes all match highlight spans for a single document (used by the Full Document Drawer,
   * both for the active term and optionally for "Highlight other curated terms").
   */
  public getDocumentHighlights(req: DocumentHighlightsRequest): DocumentHighlightsResponse {
    const doc = this.docs[req.docIndex];
    if (!doc) return { docIndex: req.docIndex, spans: [] };

    const entries = this.buildVariantEntries(req.targets, req.matchOptions, null);
    const byFirstWord = this.prepareFirstWordMap(entries, req.matchOptions);
    const rawSpans = this.scanDocument(req.docIndex, entries, req.matchOptions, byFirstWord);

    const spans: HighlightSpan[] = rawSpans.map((sp) => ({
      start: sp.start,
      end: sp.end,
      matchedText: doc.text.slice(sp.start, sp.end),
      matchedVariant: sp.matchedVariant,
      termId: sp.termId,
      termLabel: sp.termLabel,
      groupIndex: sp.groupIndex,
    }));

    return { docIndex: req.docIndex, spans };
  }
}
