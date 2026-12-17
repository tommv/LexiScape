import React, { useRef, useState } from "react";
import { BookOpen, FolderOpen, FileSpreadsheet, Globe, ShieldCheck, Upload } from "lucide-react";
import type { InputFileEntry } from "../core/fileLoader";

interface LandingLoaderProps {
  loading: boolean;
  error: string | null;
  onPickDirectory: () => void;
  onFilesSelected: (entries: InputFileEntry[]) => void;
  onLoadRemote: (input: string) => void;
  supportsDirectoryPicker: boolean;
}

export const LandingLoader: React.FC<LandingLoaderProps> = ({
  loading,
  error,
  onPickDirectory,
  onFilesSelected,
  onLoadRemote,
  supportsDirectoryPicker,
}) => {
  const [dragging, setDragging] = useState(false);
  const [remoteInput, setRemoteInput] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);

  const handleFileList = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const entries: InputFileEntry[] = [];
    for (let i = 0; i < fileList.length; i++) {
      const f = fileList[i];
      const rel = (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name;
      entries.push({ file: f, relativePath: rel });
    }
    onFilesSelected(entries);
  };

  const handleDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);

    // Support dropping a whole folder or multiple files
    const items = e.dataTransfer.items;
    if (items && items.length > 0 && "webkitGetAsEntry" in items[0]) {
      const collected: InputFileEntry[] = [];
      const walkEntry = (entry: FileSystemEntry, prefix = ""): Promise<void> =>
        new Promise((resolve) => {
          if (entry.isFile) {
            (entry as FileSystemFileEntry).file(
              (f) => {
                collected.push({ file: f, relativePath: prefix ? `${prefix}/${f.name}` : f.name });
                resolve();
              },
              () => resolve()
            );
          } else if (entry.isDirectory) {
            const dirReader = (entry as FileSystemDirectoryEntry).createReader();
            const nextPrefix = prefix ? `${prefix}/${entry.name}` : entry.name;
            const readBatch = () => {
              dirReader.readEntries(
                async (batch) => {
                  if (batch.length === 0) {
                    resolve();
                    return;
                  }
                  for (const child of batch) {
                    await walkEntry(child, nextPrefix);
                  }
                  readBatch();
                },
                () => resolve()
              );
            };
            readBatch();
          } else {
            resolve();
          }
        });

      const tasks: Promise<void>[] = [];
      for (let i = 0; i < items.length; i++) {
        const entry = items[i].webkitGetAsEntry();
        if (entry) tasks.push(walkEntry(entry));
      }
      await Promise.all(tasks);
      if (collected.length > 0) {
        onFilesSelected(collected);
        return;
      }
    }

    handleFileList(e.dataTransfer.files);
  };

  return (
    <div className="landing-wrap">
      <div className="landing-card">
        <div className="landing-header">
          <div style={{ display: "inline-flex", alignItems: "center", gap: 8, color: "var(--brand)" }}>
            <BookOpen size={26} />
            <span className="brand-badge">Close Reader · Read-Only</span>
          </div>
          <h1>LexiScape Close Reader</h1>
          <p>
            Read every contextual excerpt behind your LexiScape terms, surface variants, semantic
            clusters, and curation spreadsheets—right inside your browser.
          </p>
        </div>

        <div
          className={`dropzone${dragging ? " dragging" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
        >
          <Upload size={32} color="#1c5491" />
          <div style={{ fontSize: 15, fontWeight: 600, marginTop: 8 }}>
            {loading ? "Loading and indexing LexiScape project…" : "Drop a LexiScape project folder or export files here"}
          </div>
          <div className="dropzone-actions">
            {supportsDirectoryPicker ? (
              <button className="btn btn-primary" onClick={onPickDirectory} disabled={loading}>
                <FolderOpen size={15} />
                Open Project Folder (Live Reload)
              </button>
            ) : (
              <button
                className="btn btn-primary"
                onClick={() => folderInputRef.current?.click()}
                disabled={loading}
              >
                <FolderOpen size={15} />
                Select Project Folder
              </button>
            )}
            <button className="btn" onClick={() => fileInputRef.current?.click()} disabled={loading}>
              <FileSpreadsheet size={15} />
              Select Files (.csv, .tsv, .xlsx, .json.gz)
            </button>
          </div>
          <div className="dropzone-hint">
            Point to your <code>LS_exports/</code> or <code>projects/&lt;name&gt;/</code> directory,
            or pick individual files / a portable bundle.
          </div>
          <div className="privacy-note">
            <ShieldCheck size={14} />
            100% client-side — your corpus never leaves your browser
          </div>
        </div>

        {/* Remote Gist / URL Loader */}
        <form
          className="remote-loader-box"
          onSubmit={(e) => {
            e.preventDefault();
            if (remoteInput.trim()) onLoadRemote(remoteInput.trim());
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5, fontWeight: 600, color: "var(--ink)", marginBottom: 6 }}>
            <Globe size={14} color="var(--brand)" />
            Or load remotely from a GitHub Gist or URL
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <input
              type="text"
              className="search-input"
              style={{ paddingLeft: 10 }}
              value={remoteInput}
              onChange={(e) => setRemoteInput(e.target.value)}
              placeholder="Paste Gist ID / gist.github.com URL, or direct URL to .json.gz / .json / manifest.json…"
              disabled={loading}
            />
            <button
              type="submit"
              className="btn btn-primary"
              disabled={loading || !remoteInput.trim()}
            >
              Load Remote
            </button>
          </div>
        </form>

        {error && (
          <div
            style={{
              marginTop: 14,
              padding: "10px 14px",
              borderRadius: 8,
              background: "#fef2f2",
              border: "1px solid #fecaca",
              color: "#991b1b",
              fontSize: 13,
            }}
          >
            {error}
          </div>
        )}

        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".csv,.tsv,.xlsx,.xls,.json,.gz"
          style={{ display: "none" }}
          onChange={(e) => {
            handleFileList(e.target.files);
            e.target.value = "";
          }}
        />
        <input
          ref={folderInputRef}
          type="file"
          // @ts-expect-error non-standard folder upload attribute supported in all modern browsers
          webkitdirectory=""
          multiple
          style={{ display: "none" }}
          onChange={(e) => {
            handleFileList(e.target.files);
            e.target.value = "";
          }}
        />

        <div className="stages-grid">
          <div className="stage-card">
            <h4>1. Corpus</h4>
            <p>
              <code>*_parsed_corpus_output.csv</code> unlocks instant KWIC &amp; passage search with metadata facets.
            </p>
          </div>
          <div className="stage-card">
            <h4>2. Lexical Curation</h4>
            <p>
              <code>01_Lexical_Curation.csv</code> or <code>LexiScape_*.xlsx</code> adds surface variants, Keep/Merge status &amp; pair comparison.
            </p>
          </div>
          <div className="stage-card">
            <h4>3. Semantic Clusters</h4>
            <p>
              <code>02_Semantic_Clusters.csv</code> or <code>.xlsx</code> unlocks L1–L3 cluster close reading.
            </p>
          </div>
          <div className="stage-card">
            <h4>4. Indexed &amp; Network Graph</h4>
            <p>
              <code>*_nodes.csv</code> &amp; <code>*_edges.csv</code> unlock the interactive ForceAtlas2 <strong>Graph</strong> tab linked directly to excerpts and full documents.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
