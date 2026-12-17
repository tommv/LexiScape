import type { InputFileEntry } from "./fileLoader";
import { classifyLexiScapeFile } from "./fileLoader";

export interface LexiScapeBundleFile {
  name: string;
  relativePath: string;
  lastModified?: number;
  encoding: "utf-8" | "base64";
  content: string;
}

export interface LexiScapeBundle {
  format: "lexiscape-close-reader-bundle";
  version: 1;
  projectName: string;
  createdAt: string;
  files: LexiScapeBundleFile[];
}

export interface LexiScapeManifest {
  projectName?: string;
  files: string[];
}

export interface RemoteSourceSpec {
  type: "gist" | "url";
  value: string; // normalized Gist ID or HTTPS URL
  label: string;
}

/**
 * Extracts a GitHub Gist ID from either a raw hex ID or a full gist.github.com URL.
 */
export function parseGistId(input: string): string | null {
  const trimmed = (input || "").trim();
  if (!trimmed) return null;
  // Raw Gist ID (GitHub IDs are hex strings, typically 20–32 chars, or shorter for legacy numeric IDs)
  if (/^[a-f0-9]{6,64}$/i.test(trimmed)) {
    return trimmed;
  }
  try {
    const parsed = new URL(trimmed);
    const host = parsed.hostname.toLowerCase();
    if (host === "gist.github.com" || host === "gist.githubusercontent.com" || host === "api.github.com") {
      const parts = parsed.pathname.split("/").filter(Boolean);
      // gist.github.com/<user>/<id> or gist.github.com/<id> or api.github.com/gists/<id>
      for (let i = parts.length - 1; i >= 0; i--) {
        if (/^[a-f0-9]{6,64}$/i.test(parts[i])) {
          return parts[i];
        }
      }
    }
  } catch {
    return null;
  }
  return null;
}

function uint8ToBase64(bytes: Uint8Array): string {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function base64ToUint8(b64: string): Uint8Array {
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

function makeFileFromBytes(bytes: Uint8Array, name: string, lastModified?: number): File {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy]);
  if (typeof File !== "undefined") {
    return new File([copy], name, { lastModified: lastModified ?? Date.now() });
  }
  return Object.assign(blob, { name, lastModified: lastModified ?? Date.now() }) as unknown as File;
}

function makeFileFromText(text: string, name: string, lastModified?: number): File {
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  if (typeof File !== "undefined") {
    return new File([text], name, { lastModified: lastModified ?? Date.now() });
  }
  return Object.assign(blob, { name, lastModified: lastModified ?? Date.now() }) as unknown as File;
}

export function isGzipBytes(bytes: Uint8Array): boolean {
  return bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
}

export async function decompressGzipToString(bytes: Uint8Array): Promise<string> {
  if (typeof DecompressionStream === "undefined") {
    throw new Error(
      "This browser does not support native gzip decompression (DecompressionStream). Please use an uncompressed .json bundle or a modern browser."
    );
  }
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const ds = new DecompressionStream("gzip");
  const stream = new Blob([copy]).stream().pipeThrough(ds);
  return await new Response(stream).text();
}

export async function compressStringToGzip(text: string): Promise<Uint8Array> {
  if (typeof CompressionStream === "undefined") {
    throw new Error("This browser does not support native gzip compression (CompressionStream).");
  }
  const cs = new CompressionStream("gzip");
  const stream = new Blob([text]).stream().pipeThrough(cs);
  const buf = await new Response(stream).arrayBuffer();
  return new Uint8Array(buf);
}

export function isLexiScapeBundle(obj: unknown): obj is LexiScapeBundle {
  return (
    typeof obj === "object" &&
    obj !== null &&
    (obj as LexiScapeBundle).format === "lexiscape-close-reader-bundle" &&
    Array.isArray((obj as LexiScapeBundle).files)
  );
}

export function isLexiScapeManifest(obj: unknown): obj is LexiScapeManifest {
  return (
    typeof obj === "object" &&
    obj !== null &&
    Array.isArray((obj as LexiScapeManifest).files) &&
    (obj as LexiScapeManifest).files.every((f) => typeof f === "string")
  );
}

/**
 * Unpacks a `LexiScapeBundle` JSON structure into `InputFileEntry[]` compatible
 * with `loadProjectFromFiles()`.
 */
export function unpackBundleToEntries(bundle: LexiScapeBundle): InputFileEntry[] {
  const entries: InputFileEntry[] = [];
  for (const bf of bundle.files) {
    const file =
      bf.encoding === "base64"
        ? makeFileFromBytes(base64ToUint8(bf.content), bf.name, bf.lastModified)
        : makeFileFromText(bf.content, bf.name, bf.lastModified);
    entries.push({
      file,
      relativePath: bf.relativePath || bf.name,
    });
  }
  return entries;
}

/**
 * Packs loaded project files into a portable `LexiScapeBundle` JSON object.
 * By default skips `.xlsx` when `.csv` curation tables are already present to keep bundles lean.
 */
export async function buildShareableBundle(
  entries: InputFileEntry[],
  projectName: string,
  options: { includeXlsx?: boolean } = {}
): Promise<LexiScapeBundle> {
  const includeXlsx = options.includeXlsx ?? false;
  const hasCsvCuration = entries.some((e) => {
    const k = classifyLexiScapeFile(e.file.name, e.relativePath);
    return k === "lexical_curation_csv" || k === "semantic_clusters_csv";
  });

  const files: LexiScapeBundleFile[] = [];
  for (const entry of entries) {
    const kind = classifyLexiScapeFile(entry.file.name, entry.relativePath);
    if (kind === "unknown") continue;
    if (kind === "curation_xlsx" && !includeXlsx && hasCsvCuration) continue;

    const lower = entry.file.name.toLowerCase();
    if (lower.endsWith(".xlsx") || lower.endsWith(".xls")) {
      const buf = new Uint8Array(await entry.file.arrayBuffer());
      files.push({
        name: entry.file.name,
        relativePath: entry.relativePath || entry.file.name,
        lastModified: entry.file.lastModified,
        encoding: "base64",
        content: uint8ToBase64(buf),
      });
    } else {
      const text = await entry.file.text();
      files.push({
        name: entry.file.name,
        relativePath: entry.relativePath || entry.file.name,
        lastModified: entry.file.lastModified,
        encoding: "utf-8",
        content: text,
      });
    }
  }

  return {
    format: "lexiscape-close-reader-bundle",
    version: 1,
    projectName,
    createdAt: new Date().toISOString(),
    files,
  };
}

interface GitHubGistFile {
  filename: string;
  raw_url: string;
  truncated?: boolean;
  content?: string;
}

interface GitHubGistResponse {
  id: string;
  description?: string;
  files: Record<string, GitHubGistFile>;
}

/**
 * Fetches a LexiScape project from a public GitHub Gist (either a multi-file Gist
 * of raw LexiScape CSV/TSV exports, or a single-file LexiScape bundle JSON).
 */
export async function loadEntriesFromGist(gistInput: string): Promise<{
  entries: InputFileEntry[];
  source: RemoteSourceSpec;
}> {
  const gistId = parseGistId(gistInput);
  if (!gistId) {
    throw new Error(`Invalid GitHub Gist ID or URL: "${gistInput}".`);
  }

  const resp = await fetch(`https://api.github.com/gists/${encodeURIComponent(gistId)}`, {
    headers: { Accept: "application/vnd.github+json" },
  });
  if (!resp.ok) {
    if (resp.status === 404) {
      throw new Error(`GitHub Gist "${gistId}" was not found (ensure it is public or secret-link accessible).`);
    }
    if (resp.status === 403) {
      throw new Error("GitHub API rate limit reached. Try again shortly or host the bundle at a direct URL.");
    }
    throw new Error(`Could not fetch Gist "${gistId}" (HTTP ${resp.status}).`);
  }

  const gist = (await resp.json()) as GitHubGistResponse;
  const gistFiles = Object.values(gist.files || {});
  if (gistFiles.length === 0) {
    throw new Error(`Gist "${gistId}" contains no files.`);
  }

  const getFileText = async (gf: GitHubGistFile): Promise<string> => {
    if (!gf.truncated && typeof gf.content === "string") {
      return gf.content;
    }
    const rawResp = await fetch(gf.raw_url);
    if (!rawResp.ok) {
      throw new Error(`Failed to fetch raw file "${gf.filename}" from Gist (HTTP ${rawResp.status}).`);
    }
    return await rawResp.text();
  };

  // 1. Check if the Gist contains a LexiScape bundle JSON
  const jsonFile = gistFiles.find((f) => f.filename.toLowerCase().endsWith(".json"));
  if (jsonFile) {
    const text = await getFileText(jsonFile);
    try {
      const parsed = JSON.parse(text);
      if (isLexiScapeBundle(parsed)) {
        return {
          entries: unpackBundleToEntries(parsed),
          source: { type: "gist", value: gistId, label: `Gist ${gistId.slice(0, 8)}…` },
        };
      }
    } catch {
      // Fall through to multi-file Gist handling
    }
  }

  // 2. Otherwise treat the Gist as a multi-file collection of LexiScape exports (.csv, .tsv)
  const entries: InputFileEntry[] = [];
  for (const gf of gistFiles) {
    const lower = gf.filename.toLowerCase();
    if (!lower.endsWith(".csv") && !lower.endsWith(".tsv")) continue;
    const text = await getFileText(gf);
    entries.push({
      file: makeFileFromText(text, gf.filename),
      relativePath: gf.filename,
    });
  }

  if (entries.length === 0) {
    throw new Error(
      `Gist "${gistId}" did not contain a LexiScape bundle JSON or recognizable .csv/.tsv export files.`
    );
  }

  return {
    entries,
    source: { type: "gist", value: gistId, label: `Gist ${gistId.slice(0, 8)}…` },
  };
}

/**
 * Fetches a LexiScape project from any CORS-enabled URL:
 * - `.json.gz` compressed bundle
 * - `.json` bundle OR `manifest.json` listing relative LexiScape files
 * - Single `.csv` / `.tsv` / `.xlsx` file
 */
export async function loadEntriesFromUrl(rawUrl: string): Promise<{
  entries: InputFileEntry[];
  source: RemoteSourceSpec;
}> {
  const url = (rawUrl || "").trim();
  if (!url) throw new Error("URL cannot be empty.");

  let parsedUrl: URL;
  try {
    parsedUrl = new URL(url, typeof window !== "undefined" ? window.location.href : undefined);
  } catch {
    throw new Error(`Invalid URL: "${url}".`);
  }

  const resp = await fetch(parsedUrl.toString());
  if (!resp.ok) {
    throw new Error(`Could not fetch "${parsedUrl.toString()}" (HTTP ${resp.status}).`);
  }

  const fileName = decodeURIComponent(parsedUrl.pathname.split("/").pop() || "remote_file");
  const lower = fileName.toLowerCase();
  const bytes = new Uint8Array(await resp.arrayBuffer());

  // Compressed gzip bundle (.json.gz or gzip-encoded bytes)
  if (lower.endsWith(".gz") || isGzipBytes(bytes)) {
    const text = await decompressGzipToString(bytes);
    const json = JSON.parse(text);
    if (!isLexiScapeBundle(json)) {
      throw new Error(`Gzipped file "${fileName}" is not a valid LexiScape Close Reader bundle.`);
    }
    return {
      entries: unpackBundleToEntries(json),
      source: { type: "url", value: parsedUrl.toString(), label: fileName },
    };
  }

  // Plain JSON (bundle OR manifest.json)
  if (lower.endsWith(".json") || resp.headers.get("content-type")?.includes("application/json")) {
    const text = new TextDecoder("utf-8").decode(bytes);
    const json = JSON.parse(text);
    if (isLexiScapeBundle(json)) {
      return {
        entries: unpackBundleToEntries(json),
        source: { type: "url", value: parsedUrl.toString(), label: fileName },
      };
    }
    if (isLexiScapeManifest(json)) {
      const entries: InputFileEntry[] = await Promise.all(
        json.files.map(async (relPath) => {
          const childUrl = new URL(relPath, parsedUrl).toString();
          const childResp = await fetch(childUrl);
          if (!childResp.ok) {
            throw new Error(`Failed to fetch manifest file "${relPath}" (HTTP ${childResp.status}).`);
          }
          const childBytes = new Uint8Array(await childResp.arrayBuffer());
          const childName = decodeURIComponent(relPath.split("/").pop() || relPath);
          return {
            file: makeFileFromBytes(childBytes, childName),
            relativePath: relPath,
          };
        })
      );
      return {
        entries,
        source: { type: "url", value: parsedUrl.toString(), label: json.projectName || fileName },
      };
    }
    throw new Error(`JSON file "${fileName}" is neither a LexiScape bundle nor a file manifest.`);
  }

  // Direct CSV / TSV / XLSX URL
  return {
    entries: [{ file: makeFileFromBytes(bytes, fileName), relativePath: fileName }],
    source: { type: "url", value: parsedUrl.toString(), label: fileName },
  };
}
