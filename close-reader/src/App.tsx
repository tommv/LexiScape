import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, GitCompare, Layers, Network, Search, Type } from "lucide-react";
import { CloseReaderPane } from "./components/CloseReaderPane";
import { DocumentDrawer } from "./components/DocumentDrawer";
import { GraphWorkspace } from "./components/GraphWorkspace";
import { LandingLoader } from "./components/LandingLoader";
import { ShareModal } from "./components/ShareModal";
import { TermNavigator } from "./components/TermNavigator";
import { TopBar } from "./components/TopBar";
import {
  loadProjectFromFiles,
  readFilesFromDirectoryHandle,
  type InputFileEntry,
} from "./core/fileLoader";
import {
  decompressGzipToString,
  isGzipBytes,
  isLexiScapeBundle,
  loadEntriesFromGist,
  loadEntriesFromUrl,
  parseGistId,
  unpackBundleToEntries,
  type RemoteSourceSpec,
} from "./core/remoteLoader";
import { buildDeepLinkUrl, parseUrlState, type DeepLinkState } from "./core/urlState";
import type {
  ContextMode,
  CooccurrenceScope,
  GroupByMode,
  HighlightSpan,
  KwicSortMode,
  MatchOptions,
  ProjectDataset,
  ReaderMode,
  SearchResponse,
  SourcePreference,
  TargetTermSpec,
  TermRecord,
  TermStage,
} from "./types/lexiscape";
import { SearchWorkerClient } from "./worker/searchClient";

const DEFAULT_MATCH_OPTIONS: MatchOptions = {
  wordBoundaries: true,
  caseSensitive: false,
  nonOverlappingLongest: true,
};

const STAGE_LABELS: Record<TermStage, string> = {
  extracted: "Extracted (TSV)",
  lexical_curation: "01 Lexical Curation",
  semantic_clusters: "02 Semantic Clusters",
  indexed: "Final Indexed",
};

/**
 * Expands any local `.json` or `.json.gz` LexiScape Close Reader bundle files
 * into their inner `InputFileEntry[]`.
 */
async function expandLocalBundles(entries: InputFileEntry[]): Promise<InputFileEntry[]> {
  const out: InputFileEntry[] = [];
  for (const entry of entries) {
    const lower = entry.file.name.toLowerCase();
    if (lower.endsWith(".json.gz") || lower.endsWith(".gz")) {
      const bytes = new Uint8Array(await entry.file.arrayBuffer());
      if (isGzipBytes(bytes)) {
        const text = await decompressGzipToString(bytes);
        const parsed = JSON.parse(text);
        if (isLexiScapeBundle(parsed)) {
          out.push(...unpackBundleToEntries(parsed));
          continue;
        }
      }
    } else if (lower.endsWith(".json")) {
      try {
        const text = await entry.file.text();
        const parsed = JSON.parse(text);
        if (isLexiScapeBundle(parsed)) {
          out.push(...unpackBundleToEntries(parsed));
          continue;
        }
      } catch {
        // Ignore non-bundle JSON files
      }
    }
    out.push(entry);
  }
  return out;
}

export const App: React.FC = () => {
  const [dataset, setDataset] = useState<ProjectDataset | null>(null);
  const [rawEntries, setRawEntries] = useState<InputFileEntry[]>([]);
  const [dirHandle, setDirHandle] = useState<FileSystemDirectoryHandle | null>(null);
  const [remoteSource, setRemoteSource] = useState<RemoteSourceSpec | null>(null);
  const [sourcePreference, setSourcePreference] = useState<SourcePreference>("auto");
  const [loading, setLoading] = useState(false);
  const [reloading, setReloading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [showShareModal, setShowShareModal] = useState(false);

  // Navigation & query state
  const [activeStage, setActiveStage] = useState<TermStage | null>(null);
  const [readerMode, setReaderMode] = useState<ReaderMode>("single");
  const [selectedTermId, setSelectedTermId] = useState<string | null>(null);
  const [compareTermBId, setCompareTermBId] = useState<string | null>(null);
  const [selectedClusterCol, setSelectedClusterCol] = useState<string>("");
  const [selectedClusterVal, setSelectedClusterVal] = useState<string | null>(null);
  const [selectedNetworkId, setSelectedNetworkId] = useState<string>("");
  const [graphNodeId, setGraphNodeId] = useState<string | null>(null);
  const [graphEdgeNodeId, setGraphEdgeNodeId] = useState<string | null>(null);
  const [initialGraphSelection, setInitialGraphSelection] = useState<{
    nodeId: string | null;
    edgeNodeId: string | null;
  }>({ nodeId: null, edgeNodeId: null });
  const [freeQuery, setFreeQuery] = useState<string>("");

  // Close-reading view options
  const [contextMode, setContextMode] = useState<ContextMode>("kwic");
  const [sentenceRadius, setSentenceRadius] = useState<number>(1);
  const [kwicSort, setKwicSort] = useState<KwicSortMode>("document");
  const [groupBy, setGroupBy] = useState<GroupByMode>("none");
  const [groupByMetaCol, setGroupByMetaCol] = useState<string>("");
  const [matchOptions, setMatchOptions] = useState<MatchOptions>(DEFAULT_MATCH_OPTIONS);
  const [variantFilter, setVariantFilter] = useState<string | null>(null);
  const [metadataFilters, setMetadataFilters] = useState<Record<string, string[]>>({});
  const [compareLayout, setCompareLayout] = useState<"side-by-side" | "cooccurrence">("side-by-side");
  const [cooccurrenceScope, setCooccurrenceScope] = useState<CooccurrenceScope>("sentence");

  // Search worker & results
  const workerRef = useRef<SearchWorkerClient | null>(null);
  const [corpusReadyVersion, setCorpusReadyVersion] = useState(0);
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [searching, setSearching] = useState(false);

  // Full document drawer state
  const [openDoc, setOpenDoc] = useState<{
    docIndex: number;
    focusStart: number;
    targetsOverride?: TargetTermSpec[];
  } | null>(null);
  const [docPrimarySpans, setDocPrimarySpans] = useState<HighlightSpan[]>([]);
  const [docSecondarySpans, setDocSecondarySpans] = useState<HighlightSpan[]>([]);
  const [highlightCuratedInDoc, setHighlightCuratedInDoc] = useState(false);

  const [toast, setToast] = useState<string | null>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);

  const supportsDirectoryPicker = typeof window !== "undefined" && "showDirectoryPicker" in window;

  const notify = useCallback((msg: string) => {
    setToast(msg);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 2400);
    return () => clearTimeout(t);
  }, [toast]);

  // Global `/` shortcut to focus search filter
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        e.key === "/" &&
        document.activeElement?.tagName !== "INPUT" &&
        document.activeElement?.tagName !== "TEXTAREA"
      ) {
        e.preventDefault();
        searchInputRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // Initialize Search Worker once
  useEffect(() => {
    const client = new SearchWorkerClient();
    workerRef.current = client;
    return () => {
      client.dispose();
      workerRef.current = null;
    };
  }, []);

  // Load entries into dataset & apply optional deep-link initial state
  const ingestEntries = useCallback(
    async (
      rawInputEntries: InputFileEntry[],
      pref: SourcePreference,
      preserveSelection: boolean,
      deepLink?: DeepLinkState | null
    ) => {
      setLoadError(null);
      if (preserveSelection) setReloading(true);
      else setLoading(true);

      try {
        const entries = await expandLocalBundles(rawInputEntries);
        const loaded = await loadProjectFromFiles(entries, pref);
        if (loaded.documents.length === 0 && loaded.terms.length === 0 && loaded.networks.length === 0) {
          throw new Error(
            "No recognized LexiScape files found. Please select a folder containing `*_parsed_corpus_output.csv`, `01_Lexical_Curation.csv`, `LexiScape_*.xlsx`, network CSVs, or a `.json.gz` bundle."
          );
        }

        setDataset(loaded);
        setRawEntries(entries);

        if (workerRef.current && loaded.documents.length > 0) {
          await workerRef.current.loadCorpus(loaded.documents, loaded.facetColumns);
          setCorpusReadyVersion((v) => v + 1);
        }

        if (!preserveSelection) {
          const dl = deepLink || {};
          // Stage
          const desiredStage =
            dl.stage && (loaded.termsByStage[dl.stage]?.length || 0) > 0
              ? dl.stage
              : loaded.activeStage;
          setActiveStage(desiredStage);

          const stagePool = desiredStage ? loaded.termsByStage[desiredStage] || [] : loaded.terms;

          // Network
          const desiredNet =
            (dl.net && loaded.networks.find((n) => n.id === dl.net || n.title === dl.net)?.id) ||
            loaded.networks[0]?.id ||
            "";
          setSelectedNetworkId(desiredNet);

          // Mode
          let nextMode: ReaderMode = "free";
          if (dl.mode) {
            if (dl.mode === "graph" && loaded.networks.length > 0) nextMode = "graph";
            else if (dl.mode === "cluster" && loaded.clusterColumns.length > 0) nextMode = "cluster";
            else if ((dl.mode === "single" || dl.mode === "compare") && stagePool.length > 0) nextMode = dl.mode;
            else if (dl.mode === "free") nextMode = "free";
          } else if (stagePool.length > 0) {
            nextMode = "single";
          } else if (loaded.networks.length > 0) {
            nextMode = "graph";
          }
          setReaderMode(nextMode);

          // Term A & B
          const findTerm = (query?: string) => {
            if (!query) return null;
            const low = query.toLowerCase();
            return stagePool.find((t) => t.id === low || t.mainForm.toLowerCase() === low) || null;
          };
          const matchedA = findTerm(dl.term) || stagePool[0] || null;
          const matchedB = findTerm(dl.termB) || stagePool[1] || null;
          setSelectedTermId(matchedA?.id || null);
          setCompareTermBId(matchedB?.id || null);

          // Clusters
          const cCol =
            (dl.clusterCol && loaded.clusterColumns.includes(dl.clusterCol) && dl.clusterCol) ||
            loaded.clusterColumns[0] ||
            "";
          setSelectedClusterCol(cCol);
          setSelectedClusterVal(dl.cluster || null);

          // Free query, context, variant, compare co-occurrence, graph node/edge
          setFreeQuery(dl.q || "");
          if (dl.ctx) setContextMode(dl.ctx);
          if (dl.rad !== undefined) setSentenceRadius(dl.rad);
          setVariantFilter(dl.variant || null);
          if (dl.co) setCompareLayout("cooccurrence");
          if (dl.scope) setCooccurrenceScope(dl.scope);

          setInitialGraphSelection({
            nodeId: dl.node || null,
            edgeNodeId: dl.edge || null,
          });
          setGraphNodeId(dl.node || null);
          setGraphEdgeNodeId(dl.edge || null);

          setMetadataFilters({});
          setOpenDoc(null);
        } else {
          if (!selectedNetworkId && loaded.networks.length > 0) {
            setSelectedNetworkId(loaded.networks[0].id);
          }
          notify("Reloaded project files");
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setLoadError(msg);
        if (preserveSelection) notify(`Reload failed: ${msg}`);
      } finally {
        setLoading(false);
        setReloading(false);
      }
    },
    [notify, selectedNetworkId]
  );

  // Load from GitHub Gist or direct URL
  const handleLoadRemote = useCallback(
    async (input: string, deepLink?: DeepLinkState | null) => {
      setLoadError(null);
      setLoading(true);
      try {
        const gistId = parseGistId(input);
        const res = gistId ? await loadEntriesFromGist(gistId) : await loadEntriesFromUrl(input);
        setDirHandle(null);
        setRemoteSource(res.source);
        await ingestEntries(res.entries, sourcePreference, false, deepLink);
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : String(err));
        setLoading(false);
      }
    },
    [ingestEntries, sourcePreference]
  );

  // Auto-load when opened with `?gist=...` or `?url=...` deep link
  const autoLoadedRef = useRef(false);
  useEffect(() => {
    if (autoLoadedRef.current || typeof window === "undefined") return;
    const dl = parseUrlState(window.location.search);
    if (dl.gist) {
      autoLoadedRef.current = true;
      void handleLoadRemote(dl.gist, dl);
    } else if (dl.url) {
      autoLoadedRef.current = true;
      void handleLoadRemote(dl.url, dl);
    }
  }, [handleLoadRemote]);

  const handlePickDirectory = async () => {
    try {
      const picker = (window as unknown as { showDirectoryPicker: () => Promise<FileSystemDirectoryHandle> })
        .showDirectoryPicker;
      const handle = await picker();
      setDirHandle(handle);
      setRemoteSource(null);
      const entries = await readFilesFromDirectoryHandle(handle);
      await ingestEntries(entries, sourcePreference, false);
    } catch (err) {
      if ((err as Error)?.name === "AbortError") return;
      setLoadError((err as Error).message);
    }
  };

  const handleFilesSelected = async (entries: InputFileEntry[]) => {
    setDirHandle(null);
    setRemoteSource(null);
    await ingestEntries(entries, sourcePreference, false);
  };

  const handleAddFiles = async (newEntries: InputFileEntry[]) => {
    const byName = new Map(rawEntries.map((e) => [e.file.name.toLowerCase(), e]));
    for (const ne of newEntries) {
      byName.set(ne.file.name.toLowerCase(), ne);
    }
    await ingestEntries(Array.from(byName.values()), sourcePreference, true);
  };

  const handleReloadFolder = async () => {
    if (!dirHandle) return;
    const entries = await readFilesFromDirectoryHandle(dirHandle);
    await ingestEntries(entries, sourcePreference, true);
  };

  const handleChangeSourcePreference = async (pref: SourcePreference) => {
    setSourcePreference(pref);
    if (rawEntries.length > 0) {
      await ingestEntries(rawEntries, pref, true);
    }
  };

  const handleToggleTextColumn = async (col: string) => {
    if (!dataset) return;
    const updatedDocs = dataset.documents.map((doc) => ({
      ...doc,
      text: doc.textFields[col] || "",
    }));
    const updated: ProjectDataset = {
      ...dataset,
      documents: updatedDocs,
      activeTextColumns: [col],
    };
    setDataset(updated);
    if (workerRef.current) {
      await workerRef.current.loadCorpus(updatedDocs, updated.facetColumns);
      setCorpusReadyVersion((v) => v + 1);
    }
  };

  const stageTerms = useMemo(() => {
    if (!dataset) return [];
    return activeStage ? dataset.termsByStage[activeStage] || [] : dataset.terms;
  }, [dataset, activeStage]);

  const availableStages = useMemo(() => {
    if (!dataset) return [];
    if (readerMode === "cluster") {
      return (["semantic_clusters", "indexed"] as TermStage[]).filter((s) =>
        (dataset.termsByStage[s] || []).some((t) => Object.keys(t.clusters).length > 0)
      );
    }
    return (["lexical_curation", "semantic_clusters", "indexed", "extracted"] as TermStage[]).filter(
      (s) => (dataset.termsByStage[s]?.length || 0) > 0
    );
  }, [dataset, readerMode]);

  const hasClusters = Boolean(dataset && dataset.clusterColumns.length > 0);
  const hasNetworks = Boolean(dataset && dataset.networks.length > 0);

  const activeNetwork = useMemo(() => {
    if (!dataset || dataset.networks.length === 0) return null;
    return dataset.networks.find((n) => n.id === selectedNetworkId) || dataset.networks[0];
  }, [dataset, selectedNetworkId]);

  const selectedTerm = useMemo(
    () => stageTerms.find((t) => t.id === selectedTermId) || null,
    [stageTerms, selectedTermId]
  );

  const compareTermB = useMemo(
    () => stageTerms.find((t) => t.id === compareTermBId) || null,
    [stageTerms, compareTermBId]
  );

  // Current deep-link state (also synced to address bar when a remote source is active)
  const currentLinkState: DeepLinkState = useMemo(
    () => ({
      gist: remoteSource?.type === "gist" ? remoteSource.value : undefined,
      url: remoteSource?.type === "url" ? remoteSource.value : undefined,
      mode: readerMode,
      stage: activeStage || undefined,
      term: selectedTerm?.mainForm,
      termB: compareTermB?.mainForm,
      clusterCol: selectedClusterCol || undefined,
      cluster: selectedClusterVal || undefined,
      q: freeQuery || undefined,
      ctx: contextMode,
      rad: sentenceRadius,
      variant: variantFilter || undefined,
      co: readerMode === "compare" && compareLayout === "cooccurrence",
      scope: cooccurrenceScope,
      net: activeNetwork?.id,
      node: graphNodeId || undefined,
      edge: graphEdgeNodeId || undefined,
    }),
    [
      remoteSource,
      readerMode,
      activeStage,
      selectedTerm,
      compareTermB,
      selectedClusterCol,
      selectedClusterVal,
      freeQuery,
      contextMode,
      sentenceRadius,
      variantFilter,
      compareLayout,
      cooccurrenceScope,
      activeNetwork,
      graphNodeId,
      graphEdgeNodeId,
    ]
  );

  useEffect(() => {
    if (!remoteSource || !dataset || typeof window === "undefined") return;
    try {
      const nextUrl = buildDeepLinkUrl(`${window.location.origin}${window.location.pathname}`, currentLinkState);
      window.history.replaceState(null, "", nextUrl);
    } catch {
      // Ignore history API errors in restricted contexts
    }
  }, [remoteSource, dataset, currentLinkState]);

  // Build active TargetTermSpec[] for non-graph modes
  const activeTargets: TargetTermSpec[] = useMemo(() => {
    if (readerMode === "graph") return [];
    if (readerMode === "free") {
      const parts = freeQuery
        .split("|")
        .map((p) => p.trim())
        .filter((p) => p.length > 0);
      return parts.map((p, idx) => ({
        id: `free:${idx}:${p.toLowerCase()}`,
        label: p,
        variants: [p],
        groupIndex: idx,
      }));
    }

    if (readerMode === "cluster") {
      if (!selectedClusterCol || !selectedClusterVal) return [];
      const members = stageTerms
        .filter((t) => t.clusters[selectedClusterCol] === selectedClusterVal)
        .sort((a, b) => b.frequency - a.frequency);
      return members.map((m, idx) => ({
        id: m.id,
        label: m.mainForm,
        variants: m.effectiveVariants,
        groupIndex: idx % 7,
      }));
    }

    if (readerMode === "compare") {
      const list: TargetTermSpec[] = [];
      if (selectedTerm) {
        list.push({
          id: selectedTerm.id,
          label: selectedTerm.mainForm,
          variants: selectedTerm.effectiveVariants,
          groupIndex: 0,
        });
      }
      if (compareTermB && compareTermB.id !== selectedTerm?.id) {
        list.push({
          id: compareTermB.id,
          label: compareTermB.mainForm,
          variants: compareTermB.effectiveVariants,
          groupIndex: 1,
        });
      }
      return list;
    }

    if (!selectedTerm) return [];
    return [
      {
        id: selectedTerm.id,
        label: selectedTerm.mainForm,
        variants: selectedTerm.effectiveVariants,
        groupIndex: 0,
      },
    ];
  }, [readerMode, freeQuery, selectedClusterCol, selectedClusterVal, stageTerms, selectedTerm, compareTermB]);

  // Execute search in Web Worker for Term / Compare / Clusters / Free modes
  useEffect(() => {
    if (
      readerMode === "graph" ||
      !dataset ||
      dataset.documents.length === 0 ||
      !workerRef.current ||
      corpusReadyVersion === 0
    ) {
      if (readerMode !== "graph") setSearchResult(null);
      return;
    }
    if (activeTargets.length === 0) {
      setSearchResult(null);
      return;
    }

    let cancelled = false;
    setSearching(true);
    const timer = setTimeout(async () => {
      try {
        const res = await workerRef.current!.search({
          targets: activeTargets,
          contextMode,
          sentenceRadius,
          matchOptions,
          variantFilter,
          metadataFilters,
          requireCooccurrence: readerMode === "compare" && compareLayout === "cooccurrence",
          cooccurrenceScope,
          kwicSort,
          maxHits: 2500,
        });
        if (!cancelled) {
          setSearchResult(res);
        }
      } catch (err) {
        if (!cancelled) notify(`Search error: ${(err as Error).message}`);
      } finally {
        if (!cancelled) setSearching(false);
      }
    }, readerMode === "free" ? 160 : 0);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [
    dataset,
    corpusReadyVersion,
    activeTargets,
    contextMode,
    sentenceRadius,
    matchOptions,
    variantFilter,
    metadataFilters,
    readerMode,
    compareLayout,
    cooccurrenceScope,
    kwicSort,
    notify,
  ]);

  // Compute full-document highlights whenever the Document Drawer opens
  useEffect(() => {
    if (!openDoc || !workerRef.current || !dataset) {
      setDocPrimarySpans([]);
      setDocSecondarySpans([]);
      return;
    }

    const targetsForDrawer = openDoc.targetsOverride ?? activeTargets;
    let cancelled = false;
    (async () => {
      const primaryRes = await workerRef.current!.getDocumentHighlights({
        docIndex: openDoc.docIndex,
        targets: targetsForDrawer,
        matchOptions,
      });
      if (!cancelled) setDocPrimarySpans(primaryRes.spans);

      if (highlightCuratedInDoc && stageTerms.length > 0) {
        const kept = stageTerms.filter((t) => t.keep);
        const pool = (kept.length > 0 ? kept : stageTerms.slice(0, 250)).filter(
          (t) => !targetsForDrawer.some((at) => at.id === t.id)
        );
        const secTargets: TargetTermSpec[] = pool.map((t) => ({
          id: t.id,
          label: t.mainForm,
          variants: t.effectiveVariants,
          groupIndex: 0,
        }));
        const secRes = await workerRef.current!.getDocumentHighlights({
          docIndex: openDoc.docIndex,
          targets: secTargets,
          matchOptions,
        });
        if (!cancelled) setDocSecondarySpans(secRes.spans);
      } else if (!cancelled) {
        setDocSecondarySpans([]);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [openDoc, activeTargets, matchOptions, highlightCuratedInDoc, stageTerms, dataset]);

  const handleModeChange = (m: ReaderMode) => {
    setReaderMode(m);
    setVariantFilter(null);
    if (m === "cluster" && dataset) {
      const currentHasClusters =
        activeStage !== null &&
        (dataset.termsByStage[activeStage] || []).some((t) => Object.keys(t.clusters).length > 0);
      if (!currentHasClusters) {
        const clusterStage = (["semantic_clusters", "indexed"] as TermStage[]).find((s) =>
          (dataset.termsByStage[s] || []).some((t) => Object.keys(t.clusters).length > 0)
        );
        if (clusterStage) setActiveStage(clusterStage);
      }
    }
  };

  const handleSelectTerm = (term: TermRecord) => {
    setSelectedTermId(term.id);
    setVariantFilter(null);
  };

  const handleSelectCompareB = (term: TermRecord) => {
    setCompareTermBId(term.id);
    setReaderMode("compare");
    setVariantFilter(null);
  };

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

  const handleGraphSelectionChange = useCallback((nodeId: string | null, edgeNodeId: string | null) => {
    setGraphNodeId(nodeId);
    setGraphEdgeNodeId(edgeNodeId);
  }, []);

  if (!dataset) {
    return (
      <div className="app-shell">
        <LandingLoader
          loading={loading}
          error={loadError}
          onPickDirectory={handlePickDirectory}
          onFilesSelected={handleFilesSelected}
          onLoadRemote={(input) => void handleLoadRemote(input)}
          supportsDirectoryPicker={supportsDirectoryPicker}
        />
      </div>
    );
  }

  return (
    <div className="app-shell">
      <TopBar
        dataset={dataset}
        remoteSource={remoteSource}
        sourcePreference={sourcePreference}
        onChangeSourcePreference={handleChangeSourcePreference}
        canReloadFolder={Boolean(dirHandle)}
        reloading={reloading}
        onReloadFolder={handleReloadFolder}
        onAddFiles={handleAddFiles}
        onOpenShare={() => setShowShareModal(true)}
        onCloseProject={() => {
          setDataset(null);
          setDirHandle(null);
          setRemoteSource(null);
          setRawEntries([]);
          setSearchResult(null);
          setOpenDoc(null);
          if (typeof window !== "undefined" && window.location.search) {
            window.history.replaceState(null, "", window.location.pathname);
          }
        }}
        onToggleTextColumn={handleToggleTextColumn}
      />

      {/* Unified Mode Bar: Term · Compare · Clusters · Graph · Free */}
      <nav className="modebar" aria-label="Close Reader modes">
        <div className="modebar-tabs">
          <button
            className={`modebar-tab${readerMode === "single" ? " active" : ""}`}
            onClick={() => handleModeChange("single")}
            disabled={stageTerms.length === 0}
            title="Inspect one LexiScape term and all its surface variants"
          >
            <Type size={13} />
            Term
          </button>
          <button
            className={`modebar-tab${readerMode === "compare" ? " active" : ""}`}
            onClick={() => handleModeChange("compare")}
            disabled={stageTerms.length < 2}
            title="Compare two terms side-by-side or inspect co-occurrences"
          >
            <GitCompare size={13} />
            Compare
          </button>
          {hasClusters && (
            <button
              className={`modebar-tab${readerMode === "cluster" ? " active" : ""}`}
              onClick={() => handleModeChange("cluster")}
              title="Read excerpts across all terms in a semantic cluster"
            >
              <Layers size={13} />
              Clusters
            </button>
          )}
          <button
            className={`modebar-tab${readerMode === "graph" ? " active" : ""}`}
            onClick={() => handleModeChange("graph")}
            disabled={!hasNetworks}
            title={
              hasNetworks
                ? "Explore the ForceAtlas2 network — click Term nodes for excerpts or Document/2nd-Partition nodes to read full text"
                : "Add *_nodes.csv and *_edges.csv from exports/ to unlock the interactive Graph view"
            }
          >
            <Network size={13} />
            Graph
          </button>
          <button
            className={`modebar-tab${readerMode === "free" ? " active" : ""}`}
            onClick={() => handleModeChange("free")}
            title="Search any custom phrase directly in the corpus"
          >
            <Search size={13} />
            Free
          </button>
        </div>

        <div className="modebar-right">
          {readerMode !== "free" && readerMode !== "graph" && availableStages.length > 1 && activeStage && (
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>Table:</span>
              <select
                className="select-sm"
                value={activeStage}
                onChange={(e) => {
                  const st = e.target.value as TermStage;
                  setActiveStage(st);
                  const nextTerms = dataset.termsByStage[st] || [];
                  if (nextTerms.length > 0 && !nextTerms.some((t) => t.id === selectedTermId)) {
                    setSelectedTermId(nextTerms[0].id);
                  }
                  setVariantFilter(null);
                }}
              >
                {availableStages.map((st) => (
                  <option key={st} value={st}>
                    {STAGE_LABELS[st]} ({dataset.termsByStage[st]?.length || 0})
                  </option>
                ))}
              </select>
            </div>
          )}

          {readerMode === "graph" && dataset.networks.length > 1 && activeNetwork && (
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>Network:</span>
              <select
                className="select-sm"
                value={activeNetwork.id}
                onChange={(e) => setSelectedNetworkId(e.target.value)}
              >
                {dataset.networks.map((net) => (
                  <option key={net.id} value={net.id}>
                    {net.title} ({net.kind}, {net.nodes.length} nodes)
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>
      </nav>

      {dataset.warnings.length > 0 && (
        <div className="warning-banner">
          <AlertTriangle size={14} />
          <span>{dataset.warnings.join(" ")}</span>
        </div>
      )}

      {readerMode === "graph" && activeNetwork ? (
        <GraphWorkspace
          dataset={dataset}
          network={activeNetwork}
          workerClient={workerRef.current}
          corpusReadyVersion={corpusReadyVersion}
          contextMode={contextMode}
          onChangeContextMode={setContextMode}
          sentenceRadius={sentenceRadius}
          onChangeSentenceRadius={setSentenceRadius}
          kwicSort={kwicSort}
          onChangeKwicSort={setKwicSort}
          groupBy={groupBy}
          onChangeGroupBy={setGroupBy}
          groupByMetaCol={groupByMetaCol}
          onChangeGroupByMetaCol={setGroupByMetaCol}
          matchOptions={matchOptions}
          onChangeMatchOptions={setMatchOptions}
          cooccurrenceScope={cooccurrenceScope}
          onChangeCooccurrenceScope={setCooccurrenceScope}
          initialNodeId={initialGraphSelection.nodeId}
          initialEdgeNodeId={initialGraphSelection.edgeNodeId}
          onSelectionChange={handleGraphSelectionChange}
          onOpenDocument={(docIndex, focusStart, targets) =>
            setOpenDoc({ docIndex, focusStart, targetsOverride: targets })
          }
          onNotify={notify}
        />
      ) : (
        <div className="workspace">
          <TermNavigator
            dataset={dataset}
            activeStage={activeStage}
            readerMode={readerMode}
            selectedTermId={selectedTermId}
            compareTermBId={compareTermBId}
            onSelectTerm={handleSelectTerm}
            onSelectCompareB={handleSelectCompareB}
            selectedClusterCol={selectedClusterCol}
            selectedClusterVal={selectedClusterVal}
            onSelectClusterCol={(col) => {
              setSelectedClusterCol(col);
              setSelectedClusterVal(null);
            }}
            onSelectCluster={(col, val) => {
              setSelectedClusterCol(col);
              setSelectedClusterVal(val);
              setVariantFilter(null);
            }}
            freeQuery={freeQuery}
            onChangeFreeQuery={setFreeQuery}
            searchInputRef={searchInputRef}
          />

          <CloseReaderPane
            dataset={dataset}
            readerMode={readerMode}
            activeTargets={activeTargets}
            selectedTerm={selectedTerm}
            compareTermB={compareTermB}
            selectedClusterLabel={selectedClusterVal}
            searchResult={searchResult}
            searching={searching}
            contextMode={contextMode}
            onChangeContextMode={setContextMode}
            sentenceRadius={sentenceRadius}
            onChangeSentenceRadius={setSentenceRadius}
            kwicSort={kwicSort}
            onChangeKwicSort={setKwicSort}
            groupBy={groupBy}
            onChangeGroupBy={setGroupBy}
            groupByMetaCol={groupByMetaCol}
            onChangeGroupByMetaCol={setGroupByMetaCol}
            matchOptions={matchOptions}
            onChangeMatchOptions={setMatchOptions}
            variantFilter={variantFilter}
            onChangeVariantFilter={setVariantFilter}
            metadataFilters={metadataFilters}
            onToggleMetadataFilter={handleToggleMetadataFilter}
            onClearMetadataFilters={() => setMetadataFilters({})}
            compareLayout={compareLayout}
            onChangeCompareLayout={setCompareLayout}
            cooccurrenceScope={cooccurrenceScope}
            onChangeCooccurrenceScope={setCooccurrenceScope}
            onOpenDocument={(docIndex, focusStart) => setOpenDoc({ docIndex, focusStart })}
            onNotify={notify}
          />
        </div>
      )}

      {openDoc && dataset.documents[openDoc.docIndex] && (
        <DocumentDrawer
          doc={dataset.documents[openDoc.docIndex]}
          primarySpans={docPrimarySpans}
          secondarySpans={docSecondarySpans}
          initialFocusStart={openDoc.focusStart}
          highlightCurated={highlightCuratedInDoc}
          onToggleHighlightCurated={setHighlightCuratedInDoc}
          hasCuratedTerms={stageTerms.length > 0}
          onClose={() => setOpenDoc(null)}
        />
      )}

      {showShareModal && (
        <ShareModal
          projectName={dataset.projectName}
          rawEntries={rawEntries}
          remoteSource={remoteSource}
          currentLinkState={currentLinkState}
          onClose={() => setShowShareModal(false)}
          onNotify={notify}
        />
      )}

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
};

export default App;
