import type {
  CorpusDocument,
  NetworkDataset,
  NetworkEdge,
  NetworkNode,
} from "../types/lexiscape";

const DEFAULT_TERM_COLOR = "#AAAAAA";
const DEFAULT_DOC_COLOR = "#4F90F3";
const SKIP_META_COLS = new Set(["Id", "Label", "x", "y", "Size", "Color"]);
const SKIP_COLORBY_COLS = new Set([
  "Id",
  "Label",
  "x",
  "y",
  "Size",
  "Color",
  "Frequency",
  "Document_Count",
  "Degree",
]);

function readField(row: Record<string, string>, candidates: string[]): string {
  for (const key of Object.keys(row)) {
    const norm = key.replace(/^\ufeff/, "").trim().toLowerCase();
    for (const c of candidates) {
      if (norm === c.toLowerCase()) {
        const v = row[key];
        if (v === undefined || v === null) return "";
        const s = String(v).trim();
        return s.toLowerCase() === "nan" ? "" : s;
      }
    }
  }
  return "";
}

function toFiniteFloat(val: string, fallback: number): number {
  if (!val) return fallback;
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

function toNullableNumber(val: string): number | null {
  if (!val) return null;
  const n = Number(val);
  return Number.isFinite(n) ? n : null;
}

/**
 * Infers which corpus column generated the second-partition (`Metadata_Category`) nodes
 * and maps every `Metadata_Category` node ID to its matching corpus document indices.
 */
export function resolveEntityDocuments(
  nodes: NetworkNode[],
  documents: CorpusDocument[],
  metadataColumns: string[]
): { inferredPrimaryCol: string | null; entityDocIndices: Record<string, number[]> } {
  const entityNodes = nodes.filter((n) => n.nodeClass === "Metadata_Category");
  if (entityNodes.length === 0 || documents.length === 0) {
    return { inferredPrimaryCol: null, entityDocIndices: {} };
  }

  // Build candidate column value -> docIndex[] lookup maps
  const colLookups = new Map<string, Map<string, number[]>>();
  const addVal = (col: string, rawVal: string, docIdx: number) => {
    const key = rawVal.trim().toLowerCase();
    if (!key) return;
    let map = colLookups.get(col);
    if (!map) {
      map = new Map();
      colLookups.set(col, map);
    }
    let arr = map.get(key);
    if (!arr) {
      arr = [];
      map.set(key, arr);
    }
    arr.push(docIdx);
  };

  for (let i = 0; i < documents.length; i++) {
    const doc = documents[i];
    addVal("doc_code", doc.docCode, i);
    addVal("lexiscape_id", doc.id, i);
    addVal("__title__", doc.title, i);
    for (const col of metadataColumns) {
      const v = doc.metadata[col];
      if (v) addVal(col, v, i);
    }
  }

  // Score each candidate column by how many Metadata_Category node IDs match it
  const cleanIds = entityNodes.map((n) => ({
    nodeId: n.id,
    cleanId: n.id.replace(/^meta::/i, "").trim().toLowerCase(),
    cleanLabel: n.label.trim().toLowerCase(),
  }));

  let bestCol: string | null = null;
  let bestScore = 0;

  const candidateCols = [
    "doc_code",
    "lexiscape_id",
    ...metadataColumns.filter((c) => c.toLowerCase() !== "doc_code" && c.toLowerCase() !== "lexiscape_id"),
    "__title__",
  ];

  for (const col of candidateCols) {
    const lookup = colLookups.get(col);
    if (!lookup) continue;
    let matched = 0;
    for (const item of cleanIds) {
      if (lookup.has(item.cleanId)) matched++;
    }
    // Prefer exact ID match; tie-break by candidate order (doc_code -> lexiscape_id -> metadata)
    if (matched > bestScore) {
      bestScore = matched;
      bestCol = col;
    }
  }

  const entityDocIndices: Record<string, number[]> = {};
  const primaryLookup = bestCol ? colLookups.get(bestCol) : undefined;

  for (const item of cleanIds) {
    let found = primaryLookup?.get(item.cleanId);
    if (!found || found.length === 0) {
      // Fallback: check label or other columns if this specific node didn't match bestCol
      for (const col of candidateCols) {
        const lk = colLookups.get(col);
        if (!lk) continue;
        const byId = lk.get(item.cleanId);
        if (byId && byId.length > 0) {
          found = byId;
          break;
        }
        const byLabel = lk.get(item.cleanLabel);
        if (byLabel && byLabel.length > 0) {
          found = byLabel;
          break;
        }
      }
    }
    entityDocIndices[item.nodeId] = found ? [...found] : [];
  }

  return {
    inferredPrimaryCol: bestCol === "__title__" ? "title" : bestCol,
    entityDocIndices,
  };
}

/**
 * Parses LexiScape `*_nodes.csv` and `*_edges.csv` into a `NetworkDataset`
 * matching the exact payload built by `build_network_viewer_html` in `src/lexiscape/network.py`.
 */
export function buildNetworkDataset(params: {
  id: string;
  nodesFileName: string;
  edgesFileName: string;
  nodeRows: Record<string, string>[];
  edgeRows: Record<string, string>[];
  documents: CorpusDocument[];
  metadataColumns: string[];
}): NetworkDataset {
  const { id, nodesFileName, edgesFileName, nodeRows, edgeRows, documents, metadataColumns } = params;

  const nodes: NetworkNode[] = [];
  const rawCols = nodeRows.length > 0 ? Object.keys(nodeRows[0]).map((c) => c.replace(/^\ufeff/, "").trim()) : [];

  // Identify categorical Color-By columns identically to network.py (`1 < nunique <= 30`)
  const colorByCols: string[] = [];
  for (const col of rawCols) {
    if (SKIP_COLORBY_COLS.has(col)) continue;
    const uniq = new Set<string>();
    for (const r of nodeRows) {
      const v = String(r[col] ?? "").trim();
      if (v && v.toLowerCase() !== "nan") uniq.add(v);
    }
    if (uniq.size > 1 && uniq.size <= 30) {
      colorByCols.push(col);
    }
  }

  for (const row of nodeRows) {
    const nodeId = readField(row, ["Id", "id"]);
    if (!nodeId) continue;
    const label = readField(row, ["Label", "label"]) || nodeId;
    const rawClass = readField(row, ["Node_Class", "node_class"]);
    const nodeClass: "Term" | "Metadata_Category" =
      rawClass.toLowerCase() === "metadata_category" || rawClass.toLowerCase() === "document"
        ? "Metadata_Category"
        : "Term";

    const attrs: Record<string, string | number> = {};
    for (const col of rawCols) {
      if (SKIP_META_COLS.has(col)) continue;
      const v = String(row[col] ?? "").trim();
      if (!v || v.toLowerCase() === "nan") continue;
      const num = Number(v);
      attrs[col] = Number.isFinite(num) && v !== "" ? num : v;
    }

    nodes.push({
      id: nodeId,
      label,
      x: toFiniteFloat(readField(row, ["x"]), 0),
      y: toFiniteFloat(readField(row, ["y"]), 0),
      size: toFiniteFloat(readField(row, ["Size", "size"]), 10),
      color:
        readField(row, ["Color", "color"]) ||
        (nodeClass === "Metadata_Category" ? DEFAULT_DOC_COLOR : DEFAULT_TERM_COLOR),
      nodeClass,
      degree: Math.round(toFiniteFloat(readField(row, ["Degree", "degree"]), 0)),
      frequency: toNullableNumber(readField(row, ["Frequency", "frequency"])),
      docCount: toNullableNumber(readField(row, ["Document_Count", "document_count"])),
      attrs,
    });
  }

  // Fallback circular layout if CSV lacked x/y coordinates
  const allZeroXY = nodes.length > 1 && nodes.every((n) => n.x === 0 && n.y === 0);
  if (allZeroXY) {
    const rad = Math.max(120, nodes.length * 4);
    nodes.forEach((n, i) => {
      const angle = (2 * Math.PI * i) / nodes.length;
      n.x = Math.cos(angle) * rad;
      n.y = Math.sin(angle) * rad;
    });
  }

  const edges: NetworkEdge[] = [];
  let hasDirected = false;
  for (const row of edgeRows) {
    const source = readField(row, ["Source", "source"]);
    const target = readField(row, ["Target", "target"]);
    if (!source || !target) continue;
    const rawType = readField(row, ["Type", "type"]).toLowerCase();
    const type: "directed" | "undirected" = rawType === "directed" ? "directed" : "undirected";
    if (type === "directed") hasDirected = true;
    edges.push({
      source,
      target,
      weight: toFiniteFloat(readField(row, ["Weight", "weight"]), 1),
      rawFreq: Math.round(toFiniteFloat(readField(row, ["Raw_Frequency", "raw_frequency"]), 1)),
      type,
    });
  }

  // Backfill degree if missing from CSV
  if (nodes.every((n) => n.degree === 0) && edges.length > 0) {
    const degMap = new Map<string, number>();
    for (const e of edges) {
      degMap.set(e.source, (degMap.get(e.source) || 0) + 1);
      degMap.set(e.target, (degMap.get(e.target) || 0) + 1);
    }
    for (const n of nodes) {
      n.degree = degMap.get(n.id) || 0;
    }
  }

  const hasMetaNodes = nodes.some((n) => n.nodeClass === "Metadata_Category");
  const kind: "bipartite" | "standard" = hasMetaNodes ? "bipartite" : "standard";

  const { inferredPrimaryCol, entityDocIndices } = resolveEntityDocuments(
    nodes,
    documents,
    metadataColumns
  );

  const cleanTitle = nodesFileName
    .replace(/_nodes\.csv$/i, "")
    .replace(/_gephi_/i, " ")
    .replace(/_/g, " ")
    .trim();

  return {
    id,
    title: cleanTitle || (kind === "bipartite" ? "Bipartite Network" : "Standard Term Network"),
    kind,
    directed: hasDirected,
    nodes,
    edges,
    colorByCols,
    inferredPrimaryCol,
    entityDocIndices,
    nodesFileName,
    edgesFileName,
  };
}
