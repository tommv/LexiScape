import type { TermRecord, TermStage, VariantCount } from "../types/lexiscape";

const TRAILING_COUNT_RE = /\s*\((\d+)\)\s*$/;

/**
 * Exact TypeScript port of LexiScape's `_extract_surface_variants` from
 * `src/lexiscape/curation/logic.py`.
 */
export function extractSurfaceVariants(formsStr: string | null | undefined, fallbackTerm: string): string[] {
  const variants: string[] = [];
  const seen = new Set<string>();

  const cleanFb = (fallbackTerm || "").trim();
  if (cleanFb) {
    variants.push(cleanFb);
    seen.add(cleanFb.toLowerCase());
  }

  const raw = (formsStr || "").trim();
  if (raw && raw.toLowerCase() !== "nan") {
    for (const rawItem of raw.split("|&|")) {
      const item = rawItem.trim().replace(TRAILING_COUNT_RE, "").trim();
      if (item && !seen.has(item.toLowerCase())) {
        seen.add(item.toLowerCase());
        variants.push(item);
      }
    }
  }
  return variants;
}

/**
 * Parses LexiScape's `|&|`-delimited `Forms` column while retaining extracted counts
 * (e.g. `eu (1549)|&|european union (157)`).
 */
export function parseFormsWithCounts(formsStr: string | null | undefined, fallbackTerm: string): VariantCount[] {
  const results: VariantCount[] = [];
  const seen = new Set<string>();
  const raw = (formsStr || "").trim();

  if (raw && raw.toLowerCase() !== "nan") {
    for (const rawItem of raw.split("|&|")) {
      const trimmed = rawItem.trim();
      if (!trimmed) continue;
      const countMatch = trimmed.match(TRAILING_COUNT_RE);
      const count = countMatch ? Number.parseInt(countMatch[1], 10) : undefined;
      const form = trimmed.replace(TRAILING_COUNT_RE, "").trim();
      if (form && !seen.has(form.toLowerCase())) {
        seen.add(form.toLowerCase());
        results.push({ form, extractedCount: Number.isFinite(count) ? count : undefined });
      }
    }
  }

  const cleanFb = (fallbackTerm || "").trim();
  if (cleanFb && !seen.has(cleanFb.toLowerCase())) {
    results.unshift({ form: cleanFb });
  }
  return results;
}

export function mergeFormsStrings(formsA: string, formsB: string): string {
  const combined = `${formsA || ""}|&|${formsB || ""}`;
  const items: string[] = [];
  const seen = new Set<string>();
  for (const part of combined.split("|&|")) {
    const clean = part.trim();
    if (clean && !seen.has(clean.toLowerCase())) {
      seen.add(clean.toLowerCase());
      items.push(clean);
    }
  }
  return items.join("|&|");
}

/** Exact port of `is_cluster_column` in `src/lexiscape/curation/logic.py`. */
export function isClusterColumn(colName: string): boolean {
  const name = String(colName || "");
  return name.includes("Cluster_L") || name.includes("Modularity");
}

/** Natural ascending sort key matching `_cluster_label_sort_key` in `logic.py`. */
export function compareClusterLabels(a: string, b: string): number {
  const key = (val: string): [number, number, string] => {
    const s = (val || "").trim();
    const low = s.toLowerCase();
    if (!s) return [3, 1e9, ""];
    if (low === "singleton") return [1, 1e9, low];
    if (s.startsWith("-1:")) return [2, 1e9, low];
    const m = s.match(/^(\d+)\s*:/);
    if (m) return [0, Number.parseInt(m[1], 10), low];
    const num = Number(s);
    if (Number.isFinite(num) && s !== "") return [0, num, low];
    return [0, 1e8, low];
  };
  const ka = key(a);
  const kb = key(b);
  if (ka[0] !== kb[0]) return ka[0] - kb[0];
  if (ka[1] !== kb[1]) return ka[1] - kb[1];
  return ka[2].localeCompare(kb[2]);
}

function getCol(row: Record<string, unknown>, candidates: string[]): string {
  for (const key of Object.keys(row)) {
    const norm = key.replace(/^\ufeff/, "").trim().toLowerCase();
    for (const cand of candidates) {
      if (norm === cand.toLowerCase()) {
        const val = row[key];
        if (val === null || val === undefined) return "";
        const s = String(val).trim();
        return s.toLowerCase() === "nan" ? "" : s;
      }
    }
  }
  return "";
}

function toNumber(val: string): number | null {
  if (!val) return null;
  const cleaned = val.replace(/\s+/g, "").replace(",", ".");
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : null;
}

/**
 * Parses tabular rows from any LexiScape terms table (extracted TSV,
 * 01_Lexical_Curation, 02_Semantic_Clusters, or curated_terms_final.tsv)
 * into normalized `TermRecord[]`, computing effective merged surface variants
 * without dropping source rows (read-only exploration during curation).
 */
export function buildTermRecords(
  rows: Record<string, unknown>[],
  stage: TermStage,
  clusterRows?: Record<string, unknown>[]
): { terms: TermRecord[]; clusterColumns: string[] } {
  const clusterByKey = new Map<string, { clusters: Record<string, string>; finalMerge: string }>();
  const clusterColSet = new Set<string>();

  const collectClusterCols = (sampleRows: Record<string, unknown>[]) => {
    if (!sampleRows.length) return;
    for (const k of Object.keys(sampleRows[0])) {
      const clean = k.replace(/^\ufeff/, "").trim();
      if (isClusterColumn(clean)) {
        clusterColSet.add(clean);
      }
    }
  };

  collectClusterCols(rows);
  if (clusterRows && clusterRows.length) {
    collectClusterCols(clusterRows);
    for (const r of clusterRows) {
      const mf = getCol(r, ["main form", "term"]).toLowerCase();
      if (!mf) continue;
      const clusters: Record<string, string> = {};
      for (const col of clusterColSet) {
        const v = getCol(r, [col]);
        if (v) clusters[col] = v;
      }
      const finalMerge = getCol(r, ["target canonical form (final merge)", "target canonical form"]);
      clusterByKey.set(mf, { clusters, finalMerge });
    }
  }

  const terms: TermRecord[] = [];
  const byId = new Map<string, TermRecord>();

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const mainForm = getCol(r, ["main form", "term", "label"]);
    if (!mainForm) continue;
    const id = mainForm.toLowerCase();

    const rawForms = getCol(r, ["forms"]);
    const variants = parseFormsWithCounts(rawForms, mainForm);
    const baseVariants = extractSurfaceVariants(rawForms, mainForm);
    const keepRaw = getCol(r, ["keep? (y)", "keep"]);
    const keep = keepRaw.toLowerCase() === "y" || keepRaw.toLowerCase() === "yes" || keepRaw === "1" || keepRaw.toLowerCase() === "true";
    const mergeInto = getCol(r, ["merge into (target)", "merge into"]);
    let finalMerge = getCol(r, ["target canonical form (final merge)", "target canonical form"]);

    const clusters: Record<string, string> = {};
    for (const col of clusterColSet) {
      const v = getCol(r, [col]);
      if (v) clusters[col] = v;
    }

    const extraCluster = clusterByKey.get(id);
    if (extraCluster) {
      Object.assign(clusters, extraCluster.clusters);
      if (!finalMerge && extraCluster.finalMerge) {
        finalMerge = extraCluster.finalMerge;
      }
    }

    const rec: TermRecord = {
      id,
      mainForm,
      rank: toNumber(getCol(r, ["rank"])),
      frequency: toNumber(getCol(r, ["frequency"])) ?? 0,
      docCount: toNumber(getCol(r, ["document_count", "distinct number of documents", "doc_count"])),
      cValue: toNumber(getCol(r, ["c-value", "c_value"])),
      maxG2: toNumber(getCol(r, ["max_g2", "max g2"])),
      gfidf: toNumber(getCol(r, ["gfidf"])),
      score: toNumber(getCol(r, ["score"])),
      rawForms,
      variants,
      keep,
      keepRaw,
      mergeInto,
      finalMerge,
      mergedChildren: [],
      effectiveVariants: [...baseVariants],
      clusters,
      stage,
    };

    if (!byId.has(id)) {
      byId.set(id, rec);
      terms.push(rec);
    }
  }

  // Roll up merged children's variants onto their canonical target so inspecting the target
  // reflects the exact variants that Block 3 will consolidate.
  for (const term of terms) {
    const targetRaw = (term.finalMerge || term.mergeInto || "").trim();
    if (!targetRaw) continue;
    const targetId = targetRaw.toLowerCase();
    if (targetId === term.id) continue;

    let target = byId.get(targetId);
    if (!target) {
      // Promote synthetic target (mirrors LexiScape's promote-on-new-target behavior)
      target = {
        id: targetId,
        mainForm: targetRaw,
        rank: null,
        frequency: 0,
        docCount: null,
        cValue: null,
        maxG2: null,
        gfidf: null,
        score: null,
        rawForms: targetRaw,
        variants: [{ form: targetRaw }],
        keep: true,
        keepRaw: "y",
        mergeInto: "",
        finalMerge: "",
        mergedChildren: [],
        effectiveVariants: [targetRaw],
        clusters: { ...term.clusters },
        stage,
      };
      byId.set(targetId, target);
      terms.push(target);
    }

    if (!target.mergedChildren.includes(term.mainForm)) {
      target.mergedChildren.push(term.mainForm);
    }
    const existingLower = new Set(target.effectiveVariants.map((v) => v.toLowerCase()));
    for (const v of term.effectiveVariants) {
      if (!existingLower.has(v.toLowerCase())) {
        existingLower.add(v.toLowerCase());
        target.effectiveVariants.push(v);
      }
    }
  }

  // Sort cluster columns in intuitive hierarchy order (L1, L2, L3, then others)
  const clusterColumns = Array.from(clusterColSet).sort((a, b) => {
    const rank = (col: string) => {
      if (col.includes("L1")) return 1;
      if (col.includes("L2")) return 2;
      if (col.includes("L3")) return 3;
      return 10;
    };
    return rank(a) - rank(b) || a.localeCompare(b);
  });

  return { terms, clusterColumns };
}
