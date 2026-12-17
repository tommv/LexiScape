"""Read-only exporter that packages existing LexiScape project files into a portable Close Reader bundle."""

from __future__ import annotations

import base64
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


_RECOGNIZED_SUFFIXES = (".csv", ".tsv", ".xlsx", ".xls")
_SKIP_DIRS = {"backups", "embeddings_cluster", "node_modules", "__pycache__"}


def _is_relevant_lexiscape_file(path: Path) -> bool:
    name = path.name.lower()
    if name.startswith(".") or name.endswith(".bak"):
        return False
    if not name.endswith(_RECOGNIZED_SUFFIXES):
        return False
    return (
        "parsed_corpus_output" in name
        or name in ("01_lexical_curation.csv", "02_semantic_clusters.csv")
        or name.endswith("_lexical_curation.csv")
        or name.endswith("_semantic_clusters.csv")
        or name.endswith(".xlsx")
        or name.endswith(".xls")
        or "extracted_terms_output" in name
        or "semantic_clusters_output" in name
        or "curated_terms_final" in name
        or "indexed_corpus_output" in name
        or name.endswith("_nodes.csv")
        or name.endswith("_edges.csv")
    )


def collect_project_files(project_dir: Path, include_xlsx: bool = False) -> list[Path]:
    """Walks a LexiScape project or LS_exports directory (read-only) and returns relevant files."""
    if not project_dir.exists() or not project_dir.is_dir():
        raise FileNotFoundError(f"Project directory not found: {project_dir}")

    found: list[Path] = []

    def _walk(curr: Path, depth: int = 0) -> None:
        if depth > 3:
            return
        for entry in sorted(curr.iterdir(), key=lambda p: p.name.lower()):
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                if entry.name.lower() not in _SKIP_DIRS:
                    _walk(entry, depth + 1)
            elif entry.is_file() and _is_relevant_lexiscape_file(entry):
                found.append(entry)

    _walk(project_dir)

    has_csv_curation = any(
        p.name.lower() in ("01_lexical_curation.csv", "02_semantic_clusters.csv")
        for p in found
    )
    if not include_xlsx and has_csv_curation:
        found = [p for p in found if not p.name.lower().endswith((".xlsx", ".xls"))]

    return found


def export_close_reader_bundle(
    project_dir: str | Path,
    output_path: str | Path,
    project_name: str | None = None,
    fmt: str = "gz",
    include_xlsx: bool = False,
) -> Path:
    """
    Packages an existing LexiScape project directory into a portable Close Reader bundle:
    - `gz`: gzipped JSON bundle (`*.json.gz`) for static hosts, GitHub Pages, or Zenodo
    - `json`: plain JSON bundle (`*.json`) for GitHub Gist or static hosts
    - `manifest`: lightweight `manifest.json` referencing the existing relative files in-place
    """
    proj_path = Path(project_dir).resolve()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    files = collect_project_files(proj_path, include_xlsx=include_xlsx)
    if not files:
        raise ValueError(f"No recognized LexiScape export files found in '{proj_path}'.")

    resolved_name = project_name or proj_path.name

    if fmt == "manifest":
        rel_paths = [p.relative_to(proj_path).as_posix() for p in files]
        manifest = {
            "projectName": resolved_name,
            "files": rel_paths,
        }
        out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_path

    bundle_files: list[dict[str, object]] = []
    for fpath in files:
        rel = fpath.relative_to(proj_path).as_posix()
        mtime_ms = int(fpath.stat().st_mtime * 1000)
        if fpath.name.lower().endswith((".xlsx", ".xls")):
            encoded = base64.b64encode(fpath.read_bytes()).decode("ascii")
            bundle_files.append(
                {
                    "name": fpath.name,
                    "relativePath": rel,
                    "lastModified": mtime_ms,
                    "encoding": "base64",
                    "content": encoded,
                }
            )
        else:
            text = fpath.read_text(encoding="utf-8-sig", errors="replace")
            bundle_files.append(
                {
                    "name": fpath.name,
                    "relativePath": rel,
                    "lastModified": mtime_ms,
                    "encoding": "utf-8",
                    "content": text,
                }
            )

    payload = {
        "format": "lexiscape-close-reader-bundle",
        "version": 1,
        "projectName": resolved_name,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "files": bundle_files,
    }
    raw_json = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    if fmt == "gz":
        with gzip.open(out_path, "wb", compresslevel=6) as gz_f:
            gz_f.write(raw_json)
    elif fmt == "json":
        out_path.write_bytes(raw_json)
    else:
        raise ValueError(f"Unsupported bundle format '{fmt}'. Expected 'gz', 'json', or 'manifest'.")

    return out_path
