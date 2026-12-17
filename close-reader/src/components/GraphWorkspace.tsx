import React, { useCallback, useEffect, useMemo, useState } from "react";
import { ArrowUpRight, X } from "lucide-react";
import type {
  ContextMode,
  CooccurrenceScope,
  GroupByMode,
  HighlightSpan,
  KwicSortMode,
  MatchOptions,
  NetworkDataset,
  NetworkNode,
  ProjectDataset,
  SearchResponse,
  TargetTermSpec,
  TermRecord,
} from "../types/lexiscape";
import type { SearchWorkerClient } from "../worker/searchClient";
import { CloseReaderPane } from "./CloseReaderPane";
import { EntityDocumentPanel, type ConnectedTermNeighbor } from "./EntityDocumentPanel";
import { NetworkCanvas } from "./NetworkCanvas";

interface GraphWorkspaceProps {
  dataset: ProjectDataset;
  network: NetworkDataset;
  workerClient: SearchWorkerClient | null;
  corpusReadyVersion: number;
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
  cooccurrenceScope: CooccurrenceScope;
  onChangeCooccurrenceScope: (s: CooccurrenceScope) => void;
  initialNodeId?: string | null;
  initialEdgeNodeId?: string | null;
  onSelectionChange?: (nodeId: string | null, edgeNodeId: string | null) => void;
  onOpenDocument: (docIndex: number, focusStart: number, targets: TargetTermSpec[]) => void;
  onNotify: (msg: string) => void;
}

export const GraphWorkspace: React.FC<GraphWorkspaceProps> = ({
  dataset,
  network,
  workerClient,
  corpusReadyVersion,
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
  cooccurrenceScope,
  onChangeCooccurrenceScope,
  initialNodeId = null,
  initialEdgeNodeId = null,
  onSelectionChange,
  onOpenDocument,
  onNotify,
}) => {
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(initialNodeId);
  const [pairedNeighborId, setPairedNeighborId] = useState<string | null>(initialEdgeNodeId);
  const [panNonce, setPanNonce] = useState(initialNodeId ? 1 : 0);

  // Term-node close-reading state
  const [variantFilter, setVariantFilter] = useState<string | null>(null);
  const [metadataFilters, setMetadataFilters] = useState<Record<string, string[]>>({});
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [searching, setSearching] = useState(false);

  // Entity-node full-text reader state
  const [activeEntityDocIdx, setActiveEntityDocIdx] = useState<number | null>(null);
  const [focusedEntityTermId, setFocusedEntityTermId] = useState<string | null>(null);
  const [entityPrimarySpans, setEntityPrimarySpans] = useState<HighlightSpan[]>([]);
  const [entitySecondarySpans, setEntitySecondarySpans] = useState<HighlightSpan[]>([]);

  // Reset selection when switching between networks (unless matching deep-link initialNodeId)
  const prevNetIdRef = React.useRef(network.id);
  useEffect(() => {
    if (prevNetIdRef.current !== network.id) {
      prevNetIdRef.current = network.id;
      setSelectedNodeId(null);
      setPairedNeighborId(null);
      setVariantFilter(null);
      setMetadataFilters({});
      setFocusedEntityTermId(null);
      setActiveEntityDocIdx(null);
    }
  }, [network.id]);

  // Notify parent of active node/edge selection so deep links stay in sync
  useEffect(() => {
    onSelectionChange?.(selectedNodeId, pairedNeighborId || focusedEntityTermId);
  }, [selectedNodeId, pairedNeighborId, focusedEntityTermId, onSelectionChange]);

  // Build lookup of all TermRecords across stages (richest stage first) so any Term node
  // immediately gets its full consolidated surface variants (`Forms`).
  const termLookup = useMemo(() => {
    const map = new Map<string, TermRecord>();
    const priority = [
      dataset.termsByStage.indexed,
      dataset.termsByStage.semantic_clusters,
      dataset.termsByStage.lexical_curation,
      dataset.termsByStage.extracted,
    ];
    for (const list of priority) {
      if (!list) continue;
      for (const t of list) {
        if (!map.has(t.id)) map.set(t.id, t);
      }
    }
    return map;
  }, [dataset.termsByStage]);

  const nodeById = useMemo(() => {
    const map = new Map<string, NetworkNode>();
    for (const n of network.nodes) map.set(n.id, n);
    return map;
  }, [network.nodes]);

  const neighborsByNodeId = useMemo(() => {
    const map = new Map<string, { node: NetworkNode; weight: number; rawFreq: number }[]>();
    for (const n of network.nodes) map.set(n.id, []);
    for (const e of network.edges) {
      const s = nodeById.get(e.source);
      const t = nodeById.get(e.target);
      if (!s || !t) continue;
      map.get(s.id)!.push({ node: t, weight: e.weight, rawFreq: e.rawFreq });
      map.get(t.id)!.push({ node: s, weight: e.weight, rawFreq: e.rawFreq });
    }
    for (const list of map.values()) {
      list.sort((a, b) => b.weight - a.weight || b.rawFreq - a.rawFreq);
    }
    return map;
  }, [network.nodes, network.edges, nodeById]);

  const selectedNode = selectedNodeId ? nodeById.get(selectedNodeId) || null : null;
  const pairedNeighbor = pairedNeighborId ? nodeById.get(pairedNeighborId) || null : null;
  const neighbors = selectedNode ? neighborsByNodeId.get(selectedNode.id) || [] : [];

  const getVariantsForTermNode = (node: NetworkNode): string[] => {
    const rec = termLookup.get(node.id.toLowerCase()) || termLookup.get(node.label.toLowerCase());
    return rec ? rec.effectiveVariants : [node.label];
  };

  const getTermRecordForNode = (node: NetworkNode | null): TermRecord | null => {
    if (!node || node.nodeClass !== "Term") return null;
    const found = termLookup.get(node.id.toLowerCase()) || termLookup.get(node.label.toLowerCase());
    if (found) return found;
    return {
      id: node.id.toLowerCase(),
      mainForm: node.label,
      rank: null,
      frequency: node.frequency ?? 0,
      docCount: node.docCount,
      cValue: null,
      maxG2: null,
      gfidf: null,
      score: null,
      rawForms: node.label,
      variants: [{ form: node.label }],
      keep: true,
      keepRaw: "y",
      mergeInto: "",
      finalMerge: "",
      mergedChildren: [],
      effectiveVariants: [node.label],
      clusters: {},
      stage: "indexed",
    };
  };

  const selectedTermRecord = useMemo(
    () => getTermRecordForNode(selectedNode),
    [selectedNode, termLookup]
  );

  const pairedTermRecord = useMemo(
    () => (pairedNeighbor?.nodeClass === "Term" ? getTermRecordForNode(pairedNeighbor) : null),
    [pairedNeighbor, termLookup]
  );

  // Active targets when a Term node is selected on the graph
  const termSearchTargets: TargetTermSpec[] = useMemo(() => {
    if (!selectedNode || selectedNode.nodeClass !== "Term") return [];
    const list: TargetTermSpec[] = [
      {
        id: selectedNode.id.toLowerCase(),
        label: selectedNode.label,
        variants: getVariantsForTermNode(selectedNode),
        groupIndex: 0,
      },
    ];
    if (pairedNeighbor && pairedNeighbor.nodeClass === "Term" && pairedNeighbor.id !== selectedNode.id) {
      list.push({
        id: pairedNeighbor.id.toLowerCase(),
        label: pairedNeighbor.label,
        variants: getVariantsForTermNode(pairedNeighbor),
        groupIndex: 1,
      });
    }
    return list;
  }, [selectedNode, pairedNeighbor, termLookup]);

  // Allowed doc indices when filtering a Term node by a connected Metadata_Category node
  const allowedDocIndicesForTermEdge = useMemo(() => {
    if (!selectedNode || selectedNode.nodeClass !== "Term") return null;
    if (!pairedNeighbor || pairedNeighbor.nodeClass !== "Metadata_Category") return null;
    return network.entityDocIndices[pairedNeighbor.id] || [];
  }, [selectedNode, pairedNeighbor, network.entityDocIndices]);

  // Run Web Worker search for selected Term node (and optional neighbor edge filter)
  useEffect(() => {
    if (
      !selectedNode ||
      selectedNode.nodeClass !== "Term" ||
      !workerClient ||
      corpusReadyVersion === 0 ||
      dataset.documents.length === 0 ||
      termSearchTargets.length === 0
    ) {
      setSearchResult(null);
      return;
    }

    let cancelled = false;
    setSearching(true);
    const isTermTermCooc = Boolean(pairedNeighbor && pairedNeighbor.nodeClass === "Term");

    (async () => {
      try {
        const res = await workerClient.search({
          targets: termSearchTargets,
          contextMode,
          sentenceRadius,
          matchOptions,
          variantFilter,
          metadataFilters,
          allowedDocIndices: allowedDocIndicesForTermEdge,
          requireCooccurrence: isTermTermCooc,
          cooccurrenceScope,
          kwicSort,
          maxHits: 2000,
        });
        if (!cancelled) setSearchResult(res);
      } catch (err) {
        if (!cancelled) onNotify(`Search error: ${(err as Error).message}`);
      } finally {
        if (!cancelled) setSearching(false);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [
    selectedNode,
    pairedNeighbor,
    workerClient,
    corpusReadyVersion,
    dataset.documents.length,
    termSearchTargets,
    contextMode,
    sentenceRadius,
    matchOptions,
    variantFilter,
    metadataFilters,
    allowedDocIndicesForTermEdge,
    cooccurrenceScope,
    kwicSort,
    onNotify,
  ]);

  // Entity-node document resolution
  const entityDocIndices = useMemo(() => {
    if (!selectedNode || selectedNode.nodeClass !== "Metadata_Category") return [];
    return network.entityDocIndices[selectedNode.id] || [];
  }, [selectedNode, network.entityDocIndices]);

  const entityConnectedTerms: ConnectedTermNeighbor[] = useMemo(() => {
    if (!selectedNode || selectedNode.nodeClass !== "Metadata_Category") return [];
    return neighbors.filter((nb) => nb.node.nodeClass === "Term");
  }, [selectedNode, neighbors]);

  // Default to the first matching document whenever an Entity node is clicked
  useEffect(() => {
    if (selectedNode && selectedNode.nodeClass === "Metadata_Category") {
      setActiveEntityDocIdx(entityDocIndices.length > 0 ? entityDocIndices[0] : null);
      setFocusedEntityTermId(null);
    } else {
      setActiveEntityDocIdx(null);
      setFocusedEntityTermId(null);
    }
  }, [selectedNode?.id, entityDocIndices]);

  // Compute highlights inside the Entity node's full document text
  useEffect(() => {
    if (
      !selectedNode ||
      selectedNode.nodeClass !== "Metadata_Category" ||
      activeEntityDocIdx === null ||
      !workerClient ||
      corpusReadyVersion === 0
    ) {
      setEntityPrimarySpans([]);
      setEntitySecondarySpans([]);
      return;
    }

    let cancelled = false;
    (async () => {
      if (focusedEntityTermId) {
        const focusedNode = nodeById.get(focusedEntityTermId);
        const primaryTargets: TargetTermSpec[] = focusedNode
          ? [
              {
                id: focusedNode.id.toLowerCase(),
                label: focusedNode.label,
                variants: getVariantsForTermNode(focusedNode),
                groupIndex: 0,
              },
            ]
          : [];
        const otherTargets: TargetTermSpec[] = entityConnectedTerms
          .filter((ct) => ct.node.id !== focusedEntityTermId)
          .slice(0, 120)
          .map((ct) => ({
            id: ct.node.id.toLowerCase(),
            label: ct.node.label,
            variants: getVariantsForTermNode(ct.node),
            groupIndex: 0,
          }));

        const [pRes, sRes] = await Promise.all([
          workerClient.getDocumentHighlights({
            docIndex: activeEntityDocIdx,
            targets: primaryTargets,
            matchOptions,
          }),
          otherTargets.length > 0
            ? workerClient.getDocumentHighlights({
                docIndex: activeEntityDocIdx,
                targets: otherTargets,
                matchOptions,
              })
            : Promise.resolve({ docIndex: activeEntityDocIdx, spans: [] }),
        ]);

        if (!cancelled) {
          setEntityPrimarySpans(pRes.spans);
          setEntitySecondarySpans(sRes.spans);
        }
      } else {
        // Highlight all connected terms of this document softly
        const allConnTargets: TargetTermSpec[] = entityConnectedTerms.slice(0, 150).map((ct) => ({
          id: ct.node.id.toLowerCase(),
          label: ct.node.label,
          variants: getVariantsForTermNode(ct.node),
          groupIndex: 0,
        }));
        const res =
          allConnTargets.length > 0
            ? await workerClient.getDocumentHighlights({
                docIndex: activeEntityDocIdx,
                targets: allConnTargets,
                matchOptions,
              })
            : { docIndex: activeEntityDocIdx, spans: [] };
        if (!cancelled) {
          setEntityPrimarySpans([]);
          setEntitySecondarySpans(res.spans);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [
    selectedNode,
    activeEntityDocIdx,
    focusedEntityTermId,
    entityConnectedTerms,
    workerClient,
    corpusReadyVersion,
    matchOptions,
    nodeById,
    termLookup,
  ]);

  const handleSelectNodeFromCanvas = useCallback((node: NetworkNode | null) => {
    setSelectedNodeId(node ? node.id : null);
    setPairedNeighborId(null);
    setVariantFilter(null);
    setMetadataFilters({});
  }, []);

  const handleJumpToNode = useCallback((node: NetworkNode) => {
    setSelectedNodeId(node.id);
    setPairedNeighborId(null);
    setVariantFilter(null);
    setMetadataFilters({});
    setPanNonce((n) => n + 1);
  }, []);

  const handleToggleMetadataFilter = (col: string, val: string) => {
    setMetadataFilters((prev) => {
      const curr = prev[col] || [];
      const next = curr.includes(val) ? curr.filter((v) => v !== val) : [...curr, val];
      const copy = { ...prev };
      if (next.length === 0) delete copy[col];
      else copy[col] = next;
      return copy;
    });
  };

  return (
    <div className={`graph-workspace${selectedNode ? " has-panel" : ""}`}>
      {/* ForceAtlas2 Interactive Canvas */}
      <div className="graph-canvas-pane">
        <NetworkCanvas
          network={network}
          selectedNodeId={selectedNodeId}
          pairedNodeId={pairedNeighborId || focusedEntityTermId}
          panNonce={panNonce}
          onSelectNode={handleSelectNodeFromCanvas}
        />
      </div>

      {/* Synchronized Right Panel on Node Click */}
      {selectedNode && selectedNode.nodeClass === "Term" && (
        <div className="graph-side-panel">
          <div className="graph-node-context-bar">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                <span className="doc-code-badge">Term Node</span>
                <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                  Degree: <strong>{selectedNode.degree}</strong>
                </span>
                {pairedNeighbor && (
                  <span className="badge badge-merge" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    Edge filter: {pairedNeighbor.label}
                    <button
                      className="nbr-jump-btn"
                      onClick={() => setPairedNeighborId(null)}
                      title="Clear edge filter"
                    >
                      <X size={11} />
                    </button>
                  </span>
                )}
              </div>
              <button
                className="icon-btn"
                onClick={() => handleSelectNodeFromCanvas(null)}
                title="Close panel and expand graph"
              >
                <X size={16} />
              </button>
            </div>

            {neighbors.length > 0 && (
              <div style={{ marginTop: 7 }}>
                <div style={{ fontSize: 11, color: "var(--ink-muted)", marginBottom: 4 }}>
                  Connected nodes ({neighbors.length}) — click to filter edge excerpts, or ↗ to jump:
                </div>
                <div className="graph-nbr-pills">
                  {neighbors.slice(0, 35).map((nb) => {
                    const isPaired = pairedNeighborId === nb.node.id;
                    return (
                      <span
                        key={nb.node.id}
                        className={`variant-pill${isPaired ? " active" : ""}`}
                        onClick={() => setPairedNeighborId(isPaired ? null : nb.node.id)}
                        title={
                          nb.node.nodeClass === "Metadata_Category"
                            ? `Filter excerpts to '${nb.node.label}' (weight ${nb.weight.toFixed(3)}, f=${nb.rawFreq})`
                            : `Show co-occurrences with '${nb.node.label}' (weight ${nb.weight.toFixed(3)}, f=${nb.rawFreq})`
                        }
                      >
                        <span
                          className="graph-leg-dot"
                          style={{
                            width: 7,
                            height: 7,
                            background: nb.node.color,
                          }}
                        />
                        <span>{nb.node.label}</span>
                        <span className="vcount">{nb.rawFreq}</span>
                        <button
                          className="nbr-jump-btn"
                          title={`Select '${nb.node.label}' on graph`}
                          onClick={(e) => {
                            e.stopPropagation();
                            handleJumpToNode(nb.node);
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
          </div>

          <div style={{ flex: 1, minHeight: 0, display: "flex" }}>
            <CloseReaderPane
              dataset={dataset}
              readerMode={pairedNeighbor?.nodeClass === "Term" ? "compare" : "single"}
              activeTargets={termSearchTargets}
              selectedTerm={selectedTermRecord}
              compareTermB={pairedTermRecord}
              selectedClusterLabel={null}
              searchResult={searchResult}
              searching={searching}
              contextMode={contextMode}
              onChangeContextMode={onChangeContextMode}
              sentenceRadius={sentenceRadius}
              onChangeSentenceRadius={onChangeSentenceRadius}
              kwicSort={kwicSort}
              onChangeKwicSort={onChangeKwicSort}
              groupBy={groupBy}
              onChangeGroupBy={onChangeGroupBy}
              groupByMetaCol={groupByMetaCol}
              onChangeGroupByMetaCol={onChangeGroupByMetaCol}
              matchOptions={matchOptions}
              onChangeMatchOptions={onChangeMatchOptions}
              variantFilter={variantFilter}
              onChangeVariantFilter={setVariantFilter}
              metadataFilters={metadataFilters}
              onToggleMetadataFilter={handleToggleMetadataFilter}
              onClearMetadataFilters={() => setMetadataFilters({})}
              compareLayout="cooccurrence"
              onChangeCompareLayout={() => {}}
              cooccurrenceScope={cooccurrenceScope}
              onChangeCooccurrenceScope={onChangeCooccurrenceScope}
              onOpenDocument={(docIndex, focusStart) =>
                onOpenDocument(docIndex, focusStart, termSearchTargets)
              }
              onNotify={onNotify}
            />
          </div>
        </div>
      )}

      {selectedNode && selectedNode.nodeClass === "Metadata_Category" && (
        <EntityDocumentPanel
          entityNode={selectedNode}
          inferredPrimaryCol={network.inferredPrimaryCol}
          documents={dataset.documents}
          matchingDocIndices={entityDocIndices}
          connectedTerms={entityConnectedTerms}
          focusedTermNodeId={focusedEntityTermId}
          onFocusTermNodeId={setFocusedEntityTermId}
          onJumpToNode={handleJumpToNode}
          activeDocIndex={activeEntityDocIdx}
          onSelectDocIndex={setActiveEntityDocIdx}
          primarySpans={entityPrimarySpans}
          secondarySpans={entitySecondarySpans}
          onClose={() => handleSelectNodeFromCanvas(null)}
        />
      )}
    </div>
  );
};
