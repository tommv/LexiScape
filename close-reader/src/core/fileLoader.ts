import Papa from "papaparse";
import * as XLSX from "xlsx";
import { buildTermRecords } from "./curationLogic";
import { buildNetworkDataset } from "./networkLoader";
import type {
  ArtifactKind,
  CorpusDocument,
  CurationSourceInfo,
  FacetColumn,
  IndexedOccurrence,
  LoadedArtifact,
  NetworkDataset,
  ProjectDataset,
  SourcePreference,
  TermRecord,
  TermStage,
} from "../types/lexiscape";

export interface InputFileEntry {
  file: File;
  relativePath: string;
}

/**
 * Classifies a filename into a known LexiScape pipeline artifact.
 */
export function classifyLexiScapeFile(name: string, relativePath = ""): ArtifactKind {
  const lower = name.toLowerCase();
  const pathLower = relativePath.toLowerCase();

  // Ignore backup artifacts
  if (lower.endsWith(".bak") || pathLower.includes("/backups/") || pathLower.startsWith("backups/")) {
    return "unknown";
  }

  if (lower.endsWith(".xlsx") || lower.endsWith(".xls")) {
    return "curation_xlsx";
  }
  if (lower.includes("parsed_corpus_output") && lower.endsWith(".csv")) {
    return "parsed_corpus";
  }
  if (lower === "01_lexical_curation.csv" || lower.endsWith("_lexical_curation.csv")) {
    return "lexical_curation_csv";
  }
  if (lower === "02_semantic_clusters.csv" || lower.endsWith("_semantic_clusters.csv")) {
    return "semantic_clusters_csv";
  }
  if (lower.includes("extracted_terms_output") && (lower.endsWith(".tsv") || lower.endsWith(".csv"))) {
    return "extracted_terms_tsv";
  }
  if (lower.includes("semantic_clusters_output") && (lower.endsWith(".tsv") || lower.endsWith(".csv"))) {
    return "semantic_clusters_tsv";
  }
  if (lower.includes("curated_terms_final") && (lower.endsWith(".tsv") || lower.endsWith(".csv"))) {
    return "curated_terms_final_tsv";
  }
  if (lower.includes("indexed_corpus_output") && lower.endsWith(".csv")) {
    return "indexed_corpus_csv";
  }
  if (lower.endsWith("_nodes.csv")) {
    return "network_nodes_csv";
  }
  if (lower.endsWith("_edges.csv")) {
    return "network_edges_csv";
  }
  return "unknown";
}

/**
 * Exact port of LexiScape's `_sniff_csv_delimiter` from `local_backend.py`.
 */
export function sniffDelimiter(sample: string, fallback = ","): string {
  const clean = sample.replace(/^\ufeff/, "");
  const firstLine = clean.split(/\r?\n/)[0] || clean;
  const counts: Record<string, number> = {
    ";": (firstLine.match(/;/g) || []).length,
    ",": (firstLine.match(/,/g) || []).length,
    "\t": (firstLine.match(/\t/g) || []).length,
  };
  let best = fallback;
  let bestCount = 0;
  for (const sep of [";", ",", "\t"]) {
    if (counts[sep] > bestCount) {
      bestCount = counts[sep];
      best = sep;
    }
  }
  return bestCount > 0 ? best : fallback;
}

export async function parseTabularText(text: string, defaultSep = ","): Promise<Record<string, string>[]> {
  const cleaned = text.replace(/^\ufeff/, "");
  const delimiter = sniffDelimiter(cleaned.slice(0, 8192), defaultSep);
  const parsed = Papa.parse<Record<string, string>>(cleaned, {
    header: true,
    delimiter,
    skipEmptyLines: "greedy",
    transformHeader: (h) => h.replace(/^\ufeff/, "").trim(),
  });
  return parsed.data || [];
}

export async function parseTabularFile(file: File, defaultSep = ","): Promise<Record<string, string>[]> {
  const text = await file.text();
  return parseTabularText(text, defaultSep);
}

export interface ParsedWorkbook {
  sheets: string[];
  lexicalRows?: Record<string, unknown>[];
  clusterRows?: Record<string, unknown>[];
}

export async function parseXlsxFile(file: File): Promise<ParsedWorkbook> {
  const buf = await file.arrayBuffer();
  const wb = XLSX.read(buf, { type: "array" });
  const result: ParsedWorkbook = { sheets: wb.SheetNames };

  const findSheet = (exact: string, partial: string) =>
    wb.SheetNames.find((n) => n.toLowerCase() === exact.toLowerCase()) ||
    wb.SheetNames.find((n) => n.toLowerCase().includes(partial.toLowerCase()));

  const lexSheet = findSheet("01_Lexical_Curation", "lexical");
  const clusSheet = findSheet("02_Semantic_Clusters", "cluster");

  if (lexSheet) {
    result.lexicalRows = XLSX.utils.sheet_to_json<Record<string, unknown>>(wb.Sheets[lexSheet], { defval: "" });
  }
  if (clusSheet) {
    result.clusterRows = XLSX.utils.sheet_to_json<Record<string, unknown>>(wb.Sheets[clusSheet], { defval: "" });
  }

  // Fallback: if single-sheet custom workbook has "Main form", treat as lexical curation
  if (!result.lexicalRows && !result.clusterRows && wb.SheetNames.length > 0) {
    const firstRows = XLSX.utils.sheet_to_json<Record<string, unknown>>(wb.Sheets[wb.SheetNames[0]], { defval: "" });
    if (firstRows.length > 0) {
      const cols = Object.keys(firstRows[0]).map((c) => c.toLowerCase());
      if (cols.includes("main form") || cols.includes("forms")) {
        if (cols.some((c) => c.includes("cluster_l") || c.includes("modularity"))) {
          result.clusterRows = firstRows;
        } else {
          result.lexicalRows = firstRows;
        }
      }
    }
  }

  return result;
}

/**
 * Recursively collects relevant LexiScape files from a File System Access API directory handle.
 */
export async function readFilesFromDirectoryHandle(
  dirHandle: FileSystemDirectoryHandle,
  prefix = "",
  depth = 0
): Promise<InputFileEntry[]> {
  if (depth > 3) return [];
  const entries: InputFileEntry[] = [];

  for await (const [name, handle] of (dirHandle as unknown as AsyncIterable<[string, FileSystemHandle]>)) {
    if (name.startsWith(".")) continue;
    const rel = prefix ? `${prefix}/${name}` : name;
    if (handle.kind === "file") {
      const lower = name.toLowerCase();
      if (lower.endsWith(".csv") || lower.endsWith(".tsv") || lower.endsWith(".xlsx") || lower.endsWith(".xls")) {
        const file = await (handle as FileSystemFileHandle).getFile();
        entries.push({ file, relativePath: rel });
      }
    } else if (handle.kind === "directory") {
      const lowDir = name.toLowerCase();
      if (lowDir === "backups" || lowDir === "embeddings_cluster" || lowDir === "node_modules") {
        continue;
      }
      const sub = await readFilesFromDirectoryHandle(handle as FileSystemDirectoryHandle, rel, depth + 1);
      entries.push(...sub);
    }
  }
  return entries;
}

function pickColumn(cols: string[], candidates: string[]): string | null {
  const lowerMap = new Map(cols.map((c) => [c.toLowerCase(), c]));
  for (const cand of candidates) {
    const found = lowerMap.get(cand.toLowerCase());
    if (found) return found;
  }
  return null;
}

function countWords(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).length;
}

function detectCorpusStructure(rows: Record<string, string>[]): {
  documents: CorpusDocument[];
  textColumns: string[];
  activeTextColumns: string[];
  metadataColumns: string[];
  facetColumns: FacetColumn[];
} {
  if (rows.length === 0) {
    return {
      documents: [],
      textColumns: [],
      activeTextColumns: [],
      metadataColumns: [],
      facetColumns: [],
    };
  }

  const allCols = Object.keys(rows[0]).filter((c) => c.trim().length > 0);
  const sampleSize = Math.min(rows.length, 40);

  // Measure average character length to identify long text columns
  const avgLen = new Map<string, number>();
  for (const col of allCols) {
    let total = 0;
    for (let i = 0; i < sampleSize; i++) {
      total += (rows[i][col] || "").length;
    }
    avgLen.set(col, total / sampleSize);
  }

  const explicitTextCol = pickColumn(allCols, ["text", "full_text", "body", "content", "abstract"]);
  const textColumns: string[] = [];
  if (explicitTextCol) textColumns.push(explicitTextCol);
  for (const col of allCols) {
    if (col === explicitTextCol) continue;
    if ((avgLen.get(col) || 0) >= 180) {
      textColumns.push(col);
    }
  }
  if (textColumns.length === 0) {
    // Fallback to the longest column
    let longest = allCols[0];
    for (const col of allCols) {
      if ((avgLen.get(col) || 0) > (avgLen.get(longest) || 0)) longest = col;
    }
    if (longest) textColumns.push(longest);
  }

  const activeTextColumns = [textColumns[0]];
  const idCol = pickColumn(allCols, ["lexiscape_id", "id"]);
  const docCodeCol = pickColumn(allCols, ["doc_code", "document_id", "code", "source_file"]);
  const titleCol = pickColumn(allCols, [
    "name",
    "title",
    "source title / filename",
    "document_title",
    "headline",
    "doc_code",
    "source_file",
  ]);

  const textColSet = new Set(textColumns);
  const metadataColumns = allCols.filter((c) => !textColSet.has(c));

  const documents: CorpusDocument[] = rows.map((row, idx) => {
    const rawId = idCol && row[idCol] ? String(row[idCol]).trim() : String(idx + 1);
    const numId = Number.parseInt(rawId, 10);
    const docCode = (docCodeCol && row[docCodeCol] ? String(row[docCodeCol]).trim() : "") || `D${String(idx + 1).padStart(3, "0")}`;
    const rawTitle = (titleCol && row[titleCol] ? String(row[titleCol]).trim() : "") || docCode;

    const textFields: Record<string, string> = {};
    for (const tc of textColumns) {
      textFields[tc] = row[tc] ? String(row[tc]) : "";
    }
    const primaryText = activeTextColumns.map((tc) => textFields[tc] || "").join("\n\n").trim();

    const metadata: Record<string, string> = {};
    for (const mc of metadataColumns) {
      const val = row[mc] ? String(row[mc]).trim() : "";
      if (val && val.toLowerCase() !== "nan") {
        metadata[mc] = val;
      }
    }

    return {
      id: rawId,
      numericId: Number.isFinite(numId) ? numId : idx + 1,
      docCode,
      title: rawTitle,
      text: primaryText,
      textFields,
      metadata,
      wordCount: countWords(primaryText),
    };
  });

  // Identify clean categorical metadata columns for faceted filtering
  const skipFacets = new Set(["lexiscape_id", "doc_code", "source_file", "tracker url (where matched)", "original words", "text words", "v04 words"]);
  const facetColumns: FacetColumn[] = [];

  for (const col of metadataColumns) {
    if (skipFacets.has(col.toLowerCase())) continue;
    const counts = new Map<string, number>();
    let totalLen = 0;
    let nonEmpty = 0;
    for (const doc of documents) {
      const val = doc.metadata[col];
      if (!val) continue;
      nonEmpty++;
      totalLen += val.length;
      counts.set(val, (counts.get(val) || 0) + 1);
    }
    if (nonEmpty === 0) continue;
    const distinct = counts.size;
    const meanLen = totalLen / nonEmpty;
    if (distinct >= 2 && distinct <= 35 && meanLen <= 65) {
      const values = Array.from(counts.entries())
        .map(([value, docCount]) => ({ value, docCount }))
        .sort((a, b) => b.docCount - a.docCount || a.value.localeCompare(b.value));
      facetColumns.push({ column: col, distinctCount: distinct, values });
    }
  }

  return { documents, textColumns, activeTextColumns, metadataColumns, facetColumns };
}

function inferProjectName(entries: InputFileEntry[]): string {
  for (const e of entries) {
    const m1 = e.file.name.match(/^LexiScape_(.+)\.xlsx$/i);
    if (m1) return m1[1];
    const m2 = e.file.name.match(/^(.+)_parsed_corpus_output\.csv$/i);
    if (m2) return m2[1];
  }
  const firstRel = entries[0]?.relativePath || "";
  if (firstRel.includes("/")) {
    return firstRel.split("/")[0];
  }
  return "LexiScape Project";
}

/**
 * Loads a complete (or partial) LexiScape project from local files, automatically
 * detecting stages and respecting `.xlsx` vs `.csv` recency (`sourcePreference`).
 */
export async function loadProjectFromFiles(
  entries: InputFileEntry[],
  sourcePreference: SourcePreference = "auto"
): Promise<ProjectDataset> {
  const warnings: string[] = [];
  const artifacts: LoadedArtifact[] = [];

  const byKind = new Map<ArtifactKind, InputFileEntry[]>();
  const unknownTabular: InputFileEntry[] = [];

  for (const entry of entries) {
    const kind = classifyLexiScapeFile(entry.file.name, entry.relativePath);
    if (kind === "unknown") {
      const lower = entry.file.name.toLowerCase();
      if (lower.endsWith(".csv") || lower.endsWith(".tsv")) {
        unknownTabular.push(entry);
      }
      continue;
    }
    const list = byKind.get(kind) || [];
    list.push(entry);
    byKind.set(kind, list);
  }

  // Helper to pick the most recently modified file if duplicates exist
  const latestOf = (kind: ArtifactKind): InputFileEntry | undefined => {
    const list = byKind.get(kind);
    if (!list || list.length === 0) return undefined;
    return [...list].sort((a, b) => b.file.lastModified - a.file.lastModified)[0];
  };

  let corpusEntry = latestOf("parsed_corpus");
  let lexicalCsvEntry = latestOf("lexical_curation_csv");
  let clusterCsvEntry = latestOf("semantic_clusters_csv");
  const xlsxEntry = latestOf("curation_xlsx");
  let extractedTsvEntry = latestOf("extracted_terms_tsv");
  const clusterTsvEntry = latestOf("semantic_clusters_tsv");
  const finalTermsTsvEntry = latestOf("curated_terms_final_tsv");
  const indexedCsvEntry = latestOf("indexed_corpus_csv");
  const allNodesEntries = byKind.get("network_nodes_csv") || [];
  const allEdgesEntries = byKind.get("network_edges_csv") || [];

  // Header-sniff fallback for renamed CSV/TSV files dropped individually
  for (const entry of unknownTabular) {
    const sample = (await entry.file.slice(0, 4096).text()).replace(/^\ufeff/, "");
    const firstLine = (sample.split(/\r?\n/)[0] || "").toLowerCase();
    if (!corpusEntry && (firstLine.includes("lexiscape_id") || firstLine.includes("text"))) {
      corpusEntry = entry;
    } else if (!lexicalCsvEntry && firstLine.includes("main form") && firstLine.includes("keep")) {
      lexicalCsvEntry = entry;
    } else if (!clusterCsvEntry && firstLine.includes("main form") && (firstLine.includes("cluster_l") || firstLine.includes("modularity"))) {
      clusterCsvEntry = entry;
    } else if (!extractedTsvEntry && firstLine.includes("main form") && firstLine.includes("forms")) {
      extractedTsvEntry = entry;
    }
  }

  // 1. Parse corpus
  let corpusRows: Record<string, string>[] = [];
  if (corpusEntry) {
    corpusRows = await parseTabularFile(corpusEntry.file, ",");
    artifacts.push({
      name: corpusEntry.file.name,
      relativePath: corpusEntry.relativePath,
      kind: "parsed_corpus",
      lastModified: corpusEntry.file.lastModified,
      size: corpusEntry.file.size,
      rowCount: corpusRows.length,
      active: true,
    });
  } else {
    warnings.push("No parsed corpus CSV (`*_parsed_corpus_output.csv`) was found. Add your parsed corpus file to read excerpts.");
  }

  const corpusStruct = detectCorpusStructure(corpusRows);

  // 2. Parse curation sources (.xlsx, .csv, .tsv)
  let parsedXlsx: ParsedWorkbook | null = null;
  if (xlsxEntry) {
    try {
      parsedXlsx = await parseXlsxFile(xlsxEntry.file);
      artifacts.push({
        name: xlsxEntry.file.name,
        relativePath: xlsxEntry.relativePath,
        kind: "curation_xlsx",
        lastModified: xlsxEntry.file.lastModified,
        size: xlsxEntry.file.size,
        sheets: parsedXlsx.sheets,
      });
    } catch (err) {
      warnings.push(`Could not read workbook '${xlsxEntry.file.name}': ${(err as Error).message}`);
    }
  }

  let lexicalCsvRows: Record<string, string>[] | undefined;
  if (lexicalCsvEntry) {
    lexicalCsvRows = await parseTabularFile(lexicalCsvEntry.file, ";");
    artifacts.push({
      name: lexicalCsvEntry.file.name,
      relativePath: lexicalCsvEntry.relativePath,
      kind: "lexical_curation_csv",
      lastModified: lexicalCsvEntry.file.lastModified,
      size: lexicalCsvEntry.file.size,
      rowCount: lexicalCsvRows.length,
    });
  }

  let clusterCsvRows: Record<string, string>[] | undefined;
  if (clusterCsvEntry) {
    clusterCsvRows = await parseTabularFile(clusterCsvEntry.file, ";");
    artifacts.push({
      name: clusterCsvEntry.file.name,
      relativePath: clusterCsvEntry.relativePath,
      kind: "semantic_clusters_csv",
      lastModified: clusterCsvEntry.file.lastModified,
      size: clusterCsvEntry.file.size,
      rowCount: clusterCsvRows.length,
    });
  }

  let extractedTsvRows: Record<string, string>[] | undefined;
  if (extractedTsvEntry) {
    extractedTsvRows = await parseTabularFile(extractedTsvEntry.file, "\t");
    artifacts.push({
      name: extractedTsvEntry.file.name,
      relativePath: extractedTsvEntry.relativePath,
      kind: "extracted_terms_tsv",
      lastModified: extractedTsvEntry.file.lastModified,
      size: extractedTsvEntry.file.size,
      rowCount: extractedTsvRows.length,
    });
  }

  let clusterTsvRows: Record<string, string>[] | undefined;
  if (clusterTsvEntry) {
    clusterTsvRows = await parseTabularFile(clusterTsvEntry.file, "\t");
    artifacts.push({
      name: clusterTsvEntry.file.name,
      relativePath: clusterTsvEntry.relativePath,
      kind: "semantic_clusters_tsv",
      lastModified: clusterTsvEntry.file.lastModified,
      size: clusterTsvEntry.file.size,
      rowCount: clusterTsvRows.length,
    });
  }

  let finalTermsRows: Record<string, string>[] | undefined;
  if (finalTermsTsvEntry) {
    finalTermsRows = await parseTabularFile(finalTermsTsvEntry.file, "\t");
    artifacts.push({
      name: finalTermsTsvEntry.file.name,
      relativePath: finalTermsTsvEntry.relativePath,
      kind: "curated_terms_final_tsv",
      lastModified: finalTermsTsvEntry.file.lastModified,
      size: finalTermsTsvEntry.file.size,
      rowCount: finalTermsRows.length,
    });
  }

  const indexedOccurrences: IndexedOccurrence[] = [];
  if (indexedCsvEntry) {
    const occRows = await parseTabularFile(indexedCsvEntry.file, ",");
    artifacts.push({
      name: indexedCsvEntry.file.name,
      relativePath: indexedCsvEntry.relativePath,
      kind: "indexed_corpus_csv",
      lastModified: indexedCsvEntry.file.lastModified,
      size: indexedCsvEntry.file.size,
      rowCount: occRows.length,
    });
    for (const r of occRows) {
      const term = (r["term"] || r["Term"] || "").trim();
      const docId = (r["lexiscape_id"] || r["doc_id"] || "").trim();
      const freq = Number.parseInt(r["frequency"] || r["Frequency"] || "0", 10);
      if (term && term !== "__NO_TERM__" && docId && freq > 0) {
        indexedOccurrences.push({ docId, term, frequency: freq });
      }
    }
  }

  // Parse all matching (*_nodes.csv, *_edges.csv) network pairs
  const networks: NetworkDataset[] = [];
  const edgesByStem = new Map<string, InputFileEntry>();
  for (const ee of allEdgesEntries) {
    const stem = ee.file.name.replace(/_edges\.csv$/i, "").toLowerCase();
    edgesByStem.set(stem, ee);
    artifacts.push({
      name: ee.file.name,
      relativePath: ee.relativePath,
      kind: "network_edges_csv",
      lastModified: ee.file.lastModified,
      size: ee.file.size,
    });
  }

  for (const ne of allNodesEntries) {
    const stem = ne.file.name.replace(/_nodes\.csv$/i, "").toLowerCase();
    const matchedEdge =
      edgesByStem.get(stem) || (allNodesEntries.length === 1 && allEdgesEntries.length === 1 ? allEdgesEntries[0] : undefined);
    artifacts.push({
      name: ne.file.name,
      relativePath: ne.relativePath,
      kind: "network_nodes_csv",
      lastModified: ne.file.lastModified,
      size: ne.file.size,
    });

    if (matchedEdge) {
      const nodeRows = await parseTabularFile(ne.file, ",");
      const edgeRows = await parseTabularFile(matchedEdge.file, ",");
      if (nodeRows.length > 0) {
        networks.push(
          buildNetworkDataset({
            id: stem || `net_${networks.length}`,
            nodesFileName: ne.file.name,
            edgesFileName: matchedEdge.file.name,
            nodeRows,
            edgeRows,
            documents: corpusStruct.documents,
            metadataColumns: corpusStruct.metadataColumns,
          })
        );
      }
    }
  }
  // Prefer bipartite first when multiple networks exist
  networks.sort((a, b) => (a.kind === "bipartite" ? 0 : 1) - (b.kind === "bipartite" ? 0 : 1) || a.title.localeCompare(b.title));

  // Choose active lexical & cluster sources mirroring LocalCsvExcelBackend (`auto` | `csv` | `xlsx`)
  const hasXlsxLex = Boolean(parsedXlsx?.lexicalRows && parsedXlsx.lexicalRows.length > 0);
  const hasCsvLex = Boolean(lexicalCsvRows && lexicalCsvRows.length > 0);
  const hasXlsxClus = Boolean(parsedXlsx?.clusterRows && parsedXlsx.clusterRows.length > 0);
  const hasCsvClus = Boolean(clusterCsvRows && clusterCsvRows.length > 0);

  const pickSource = (
    hasXlsx: boolean,
    hasCsv: boolean,
    xlsxMtime: number,
    csvMtime: number
  ): "xlsx" | "csv" | "none" => {
    if (hasXlsx && hasCsv) {
      if (sourcePreference === "xlsx") return "xlsx";
      if (sourcePreference === "csv") return "csv";
      return xlsxMtime >= csvMtime ? "xlsx" : "csv";
    }
    if (hasXlsx) return "xlsx";
    if (hasCsv) return "csv";
    return "none";
  };

  const lexChoice = pickSource(
    hasXlsxLex,
    hasCsvLex,
    xlsxEntry?.file.lastModified || 0,
    lexicalCsvEntry?.file.lastModified || 0
  );
  const clusChoice = pickSource(
    hasXlsxClus,
    hasCsvClus,
    xlsxEntry?.file.lastModified || 0,
    clusterCsvEntry?.file.lastModified || 0
  );

  const chosenLexRows =
    lexChoice === "xlsx" ? parsedXlsx?.lexicalRows : lexChoice === "csv" ? lexicalCsvRows : undefined;
  const chosenClusRows =
    clusChoice === "xlsx"
      ? parsedXlsx?.clusterRows
      : clusChoice === "csv"
        ? clusterCsvRows
        : clusterTsvRows;

  const sourceInfo: CurationSourceInfo = {
    lexicalSource: lexChoice !== "none" ? lexChoice : extractedTsvRows ? "tsv" : "none",
    clusterSource: clusChoice !== "none" ? clusChoice : clusterTsvRows ? "tsv" : "none",
    hasBothLexical: hasXlsxLex && hasCsvLex,
    hasBothClusters: hasXlsxClus && hasCsvClus,
    xlsxModified: xlsxEntry?.file.lastModified,
    lexicalCsvModified: lexicalCsvEntry?.file.lastModified,
    clusterCsvModified: clusterCsvEntry?.file.lastModified,
  };

  // Build per-stage term tables so the user can inspect any available stage!
  const termsByStage: Partial<Record<TermStage, TermRecord[]>> = {};
  let clusterColumns: string[] = [];

  if (extractedTsvRows && extractedTsvRows.length > 0) {
    termsByStage.extracted = buildTermRecords(extractedTsvRows, "extracted").terms;
  }
  if (chosenLexRows && chosenLexRows.length > 0) {
    const built = buildTermRecords(chosenLexRows, "lexical_curation");
    termsByStage.lexical_curation = built.terms;
  }
  if (chosenClusRows && chosenClusRows.length > 0) {
    const built = buildTermRecords(chosenClusRows, "semantic_clusters");
    termsByStage.semantic_clusters = built.terms;
    if (built.clusterColumns.length > 0) clusterColumns = built.clusterColumns;
  }
  if (finalTermsRows && finalTermsRows.length > 0) {
    const built = buildTermRecords(finalTermsRows, "indexed", chosenClusRows);
    termsByStage.indexed = built.terms;
    if (built.clusterColumns.length > 0 && clusterColumns.length === 0) {
      clusterColumns = built.clusterColumns;
    }
  }

  // Pick richest available default stage
  const stagePriority: TermStage[] = ["indexed", "semantic_clusters", "lexical_curation", "extracted"];
  const activeStage = stagePriority.find((s) => (termsByStage[s]?.length || 0) > 0) || null;
  const activeTerms = activeStage ? termsByStage[activeStage] || [] : [];

  return {
    projectName: inferProjectName(entries),
    documents: corpusStruct.documents,
    textColumns: corpusStruct.textColumns,
    activeTextColumns: corpusStruct.activeTextColumns,
    metadataColumns: corpusStruct.metadataColumns,
    facetColumns: corpusStruct.facetColumns,
    terms: activeTerms,
    termsByStage,
    activeStage,
    clusterColumns,
    indexedOccurrences,
    networks,
    artifacts,
    sourceInfo,
    hasNetworkFiles: networks.length > 0,
    warnings,
  };
}
