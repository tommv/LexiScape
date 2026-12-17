import React, { useRef } from "react";
import { BookOpen, FolderOpen, Globe, Plus, RefreshCw, Share2, X } from "lucide-react";
import type { InputFileEntry } from "../core/fileLoader";
import type { RemoteSourceSpec } from "../core/remoteLoader";
import type { ProjectDataset, SourcePreference } from "../types/lexiscape";

interface TopBarProps {
  dataset: ProjectDataset;
  remoteSource: RemoteSourceSpec | null;
  sourcePreference: SourcePreference;
  onChangeSourcePreference: (pref: SourcePreference) => void;
  canReloadFolder: boolean;
  reloading: boolean;
  onReloadFolder: () => void;
  onAddFiles: (entries: InputFileEntry[]) => void;
  onOpenShare: () => void;
  onCloseProject: () => void;
  onToggleTextColumn: (col: string) => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  dataset,
  remoteSource,
  sourcePreference,
  onChangeSourcePreference,
  canReloadFolder,
  reloading,
  onReloadFolder,
  onAddFiles,
  onOpenShare,
  onCloseProject,
  onToggleTextColumn,
}) => {
  const addInputRef = useRef<HTMLInputElement>(null);

  const hasCorpus = dataset.documents.length > 0;
  const hasLexical = Boolean(dataset.termsByStage.lexical_curation?.length || dataset.termsByStage.extracted?.length);
  const hasClusters = Boolean(dataset.termsByStage.semantic_clusters?.length || dataset.clusterColumns.length > 0);
  const hasIndexed = Boolean(dataset.termsByStage.indexed?.length || dataset.indexedOccurrences.length > 0);
  const showSourcePicker = dataset.sourceInfo.hasBothLexical || dataset.sourceInfo.hasBothClusters;

  return (
    <header className="topbar">
      <div className="topbar-left">
        <div className="brand-mark">
          <BookOpen size={18} />
          <span>LexiScape</span>
          <span className="brand-badge">Close Reader</span>
        </div>

        <span className="project-pill" title={dataset.projectName}>
          {remoteSource && <Globe size={11} style={{ marginRight: 5, verticalAlign: "-1px", color: "var(--brand)" }} />}
          {dataset.projectName}
        </span>

        <div className="stage-strip" aria-label="Loaded pipeline stages">
          <span className={`stage-dot${hasCorpus ? " ready" : ""}`}>
            Corpus {hasCorpus ? `(${dataset.documents.length})` : "—"}
          </span>
          <span className={`stage-dot${hasLexical ? " ready" : ""}`}>
            Curation {hasLexical ? "✓" : "—"}
          </span>
          <span className={`stage-dot${hasClusters ? " ready" : ""}`}>
            Clusters {hasClusters ? "✓" : "—"}
          </span>
          <span className={`stage-dot${hasIndexed ? " ready" : ""}`}>
            Indexed {hasIndexed ? "✓" : "—"}
          </span>
          <span className={`stage-dot${dataset.hasNetworkFiles ? " ready" : ""}`}>
            Graph {dataset.hasNetworkFiles ? `(${dataset.networks.length})` : "—"}
          </span>
        </div>
      </div>

      <div className="topbar-right">
        {dataset.textColumns.length > 1 && (
          <select
            className="select-sm"
            value={dataset.activeTextColumns[0] || ""}
            onChange={(e) => onToggleTextColumn(e.target.value)}
            title="Active corpus text column"
          >
            {dataset.textColumns.map((col) => (
              <option key={col} value={col}>
                Field: {col}
              </option>
            ))}
          </select>
        )}

        {showSourcePicker && (
          <select
            className="select-sm"
            value={sourcePreference}
            onChange={(e) => onChangeSourcePreference(e.target.value as SourcePreference)}
            title={`Active curation file: ${dataset.sourceInfo.lexicalSource.toUpperCase()}`}
          >
            <option value="auto">
              Source: Auto ({dataset.sourceInfo.lexicalSource.toUpperCase()})
            </option>
            <option value="xlsx">Source: Excel (.xlsx)</option>
            <option value="csv">Source: CSV (.csv)</option>
          </select>
        )}

        {canReloadFolder && (
          <button
            className="btn btn-sm"
            onClick={onReloadFolder}
            disabled={reloading}
            title="Re-read files from the open project folder (picks up Excel/CSV curation edits)"
          >
            <RefreshCw size={13} className={reloading ? "spin" : ""} />
            {reloading ? "Reloading…" : "Reload"}
          </button>
        )}

        <button
          className="btn btn-sm"
          onClick={onOpenShare}
          title="Export a portable bundle or copy a shareable deep link"
        >
          <Share2 size={13} />
          Share
        </button>

        <button
          className="btn btn-sm"
          onClick={() => addInputRef.current?.click()}
          title="Add or update .csv, .tsv, or .xlsx files in this session"
        >
          <Plus size={13} />
          Add Files
        </button>

        <button
          className="btn btn-sm btn-ghost"
          onClick={onCloseProject}
          title="Close project and load another folder"
        >
          <FolderOpen size={13} />
          <X size={13} />
        </button>

        <input
          ref={addInputRef}
          type="file"
          multiple
          accept=".csv,.tsv,.xlsx,.xls"
          style={{ display: "none" }}
          onChange={(e) => {
            const files = e.target.files;
            if (!files || files.length === 0) return;
            const entries: InputFileEntry[] = [];
            for (let i = 0; i < files.length; i++) {
              entries.push({ file: files[i], relativePath: files[i].name });
            }
            onAddFiles(entries);
            e.target.value = "";
          }}
        />
      </div>
    </header>
  );
};
