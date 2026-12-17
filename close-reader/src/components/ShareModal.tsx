import React, { useMemo, useState } from "react";
import { Check, Copy, Download, Globe, Link2, Package, X } from "lucide-react";
import type { InputFileEntry } from "../core/fileLoader";
import {
  buildShareableBundle,
  compressStringToGzip,
  parseGistId,
  type RemoteSourceSpec,
} from "../core/remoteLoader";
import { buildDeepLinkUrl, type DeepLinkState } from "../core/urlState";

interface ShareModalProps {
  projectName: string;
  rawEntries: InputFileEntry[];
  remoteSource: RemoteSourceSpec | null;
  currentLinkState: DeepLinkState;
  onClose: () => void;
  onNotify: (msg: string) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export const ShareModal: React.FC<ShareModalProps> = ({
  projectName,
  rawEntries,
  remoteSource,
  currentLinkState,
  onClose,
  onNotify,
}) => {
  const [includeXlsx, setIncludeXlsx] = useState(false);
  const [exporting, setExporting] = useState<"gz" | "json" | null>(null);
  const [customRemoteInput, setCustomRemoteInput] = useState(remoteSource?.value || "");
  const [copiedLink, setCopiedLink] = useState(false);

  const estimatedRawBytes = useMemo(
    () => rawEntries.reduce((acc, e) => acc + e.file.size, 0),
    [rawEntries]
  );

  const shareLinkUrl = useMemo(() => {
    const baseHref = typeof window !== "undefined" ? `${window.location.origin}${window.location.pathname}` : "https://example.org/";
    const input = customRemoteInput.trim();
    const state: DeepLinkState = { ...currentLinkState };
    delete state.gist;
    delete state.url;

    if (input) {
      const gistId = parseGistId(input);
      if (gistId) state.gist = gistId;
      else state.url = input;
    } else if (remoteSource?.type === "gist") {
      state.gist = remoteSource.value;
    } else if (remoteSource?.type === "url") {
      state.url = remoteSource.value;
    } else {
      return null;
    }
    return buildDeepLinkUrl(baseHref, state);
  }, [customRemoteInput, remoteSource, currentLinkState]);

  const handleCopyLink = async () => {
    if (!shareLinkUrl) return;
    try {
      await navigator.clipboard.writeText(shareLinkUrl);
      setCopiedLink(true);
      onNotify("Deep link copied to clipboard");
      setTimeout(() => setCopiedLink(false), 1800);
    } catch {
      onNotify("Could not access clipboard");
    }
  };

  const handleExportBundle = async (format: "gz" | "json") => {
    setExporting(format);
    try {
      const bundle = await buildShareableBundle(rawEntries, projectName, { includeXlsx });
      const jsonStr = JSON.stringify(bundle);
      const slug =
        projectName
          .toLowerCase()
          .replace(/[^a-z0-9]+/g, "_")
          .replace(/^_|_$/g, "") || "lexiscape";

      if (format === "gz") {
        const gzBytes = await compressStringToGzip(jsonStr);
        const copy = new Uint8Array(gzBytes.byteLength);
        copy.set(gzBytes);
        downloadBlob(new Blob([copy], { type: "application/gzip" }), `${slug}_close_reader_bundle.json.gz`);
        onNotify(`Exported compressed bundle (${formatBytes(gzBytes.byteLength)})`);
      } else {
        const blob = new Blob([jsonStr], { type: "application/json;charset=utf-8" });
        downloadBlob(blob, `${slug}_close_reader_bundle.json`);
        onNotify(`Exported JSON bundle (${formatBytes(blob.size)})`);
      }
    } catch (err) {
      onNotify(`Export failed: ${(err as Error).message}`);
    } finally {
      setExporting(null);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Share or Publish Close Reader">
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Globe size={18} color="var(--brand)" />
            <h3 style={{ margin: 0, fontSize: 16 }}>Publish &amp; Share Deep Links</h3>
          </div>
          <button className="icon-btn" onClick={onClose} title="Close">
            <X size={17} />
          </button>
        </div>

        <div className="modal-body">
          {/* Section 1: Deep Link Generator */}
          <section className="share-section">
            <div className="share-section-title">
              <Link2 size={15} />
              Shareable Deep Link to Current View
            </div>
            <p className="share-desc">
              Link directly to the active term, comparison, cluster, or graph node—ideal for papers,
              appendices, or collaborative review.
            </p>

            <label style={{ display: "block", fontSize: 11.5, fontWeight: 600, color: "var(--ink-secondary)", marginBottom: 4 }}>
              Published GitHub Gist ID / URL or hosted bundle URL:
            </label>
            <input
              type="text"
              className="search-input"
              style={{ paddingLeft: 10 }}
              value={customRemoteInput}
              onChange={(e) => setCustomRemoteInput(e.target.value)}
              placeholder="e.g. a1b2c3d4e5... or https://your-site.org/study_bundle.json.gz"
            />

            {shareLinkUrl ? (
              <div className="deeplink-box">
                <code className="deeplink-text">{shareLinkUrl}</code>
                <button className="btn btn-sm btn-primary" onClick={handleCopyLink}>
                  {copiedLink ? <Check size={12} /> : <Copy size={12} />}
                  {copiedLink ? "Copied" : "Copy Link"}
                </button>
              </div>
            ) : (
              <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 8 }}>
                Export a bundle below and upload it to GitHub Gist, GitHub Pages, Zenodo, or any static host, then paste its Gist ID or URL above to build a deep link.
              </div>
            )}
          </section>

          {/* Section 2: Export Portable Bundle */}
          {rawEntries.length > 0 && (
            <section className="share-section" style={{ marginTop: 16 }}>
              <div className="share-section-title">
                <Package size={15} />
                Export Read-Only Bundle for Remote Hosting
              </div>
              <p className="share-desc">
                Packages your loaded LexiScape corpus, curation tables, clusters, and network CSVs
                into a single portable file ({rawEntries.length} files, ~{formatBytes(estimatedRawBytes)} raw).
              </p>

              <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12, marginBottom: 12, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={includeXlsx}
                  onChange={(e) => setIncludeXlsx(e.target.checked)}
                />
                Include Excel <code>.xlsx</code> workbook (skip when CSVs exist to keep bundle smaller)
              </label>

              <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                <button
                  className="btn btn-primary"
                  disabled={exporting !== null}
                  onClick={() => handleExportBundle("gz")}
                >
                  <Download size={14} />
                  {exporting === "gz" ? "Compressing…" : "Download .json.gz (Static Host / Zenodo)"}
                </button>
                <button
                  className="btn"
                  disabled={exporting !== null}
                  onClick={() => handleExportBundle("json")}
                >
                  <Download size={14} />
                  {exporting === "json" ? "Packing…" : "Download .json (GitHub Gist)"}
                </button>
              </div>

              <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 10, lineHeight: 1.5 }}>
                <strong>Hosting tip:</strong> GitHub Gist works smoothly for bundles up to ~10–15 MB.
                For larger corpora, upload the compressed <code>.json.gz</code> bundle (or raw files + a{" "}
                <code>manifest.json</code>) to GitHub Pages, Zenodo, OSF, or any static web server and load via{" "}
                <code>?url=...</code>. You can also generate bundles from the CLI via{" "}
                <code>lexiscape export-reader</code>.
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  );
};
