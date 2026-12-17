# LexiScape Close Reader

Read-only, 100% client-side companion web app for close reading texts across every stage of the LexiScape pipeline—from initial lexical curation (`01_Lexical_Curation`) and semantic clustering (`02_Semantic_Clusters`) to interactive ForceAtlas2 network exploration (**Graph**).

Runs directly on top of standard LexiScape exports (`.csv`, `.tsv`, `.xlsx`, `*_nodes.csv`, `*_edges.csv`) with zero backend server and zero data uploads.

---

## Quick Start (Local)

```bash
cd close-reader
npm install
npm run dev
```

Open the local URL shown by Vite (default `http://localhost:5173`), click **Open Project Folder (Live Reload)** (Chrome/Edge/Arc) or **Select Files**, and point it at your `LS_exports/` or `projects/<project_name>/` folder (e.g. `data/LS_exports/`).

---

## Publishing Online (Static Website, GitHub Pages, or GitHub Gist)

### 1. Build the static web app

```bash
cd close-reader
npm run build
```

Upload the contents of `close-reader/dist/` to any static host (GitHub Pages, Netlify, Cloudflare Pages, or an institutional web server).

### 2. Package your LexiScape project (read-only)

Either click **Share** inside the Close Reader UI, or run the CLI helper from the repo root:

```bash
# Compact gzipped bundle (recommended for GitHub Pages, Zenodo, OSF, or any static host)
lexiscape export-reader --project-dir data/LS_exports --format gz -o study_bundle.json.gz

# Plain JSON bundle (easy to upload directly into a GitHub Gist; <= 10–15 MB recommended)
lexiscape export-reader --project-dir data/LS_exports --format json -o study_bundle.json

# Or generate a lightweight manifest.json alongside your existing files on a static host
lexiscape export-reader --project-dir data/LS_exports --format manifest
```

### 3. Share live deep links

Once your bundle (or multi-file Gist) is hosted, share direct links to the whole project or to a specific term, comparison, cluster, or graph node:

```text
# Load from a GitHub Gist (single-file bundle or multi-file CSV/TSV Gist)
https://<your-site>/close-reader/?gist=<GIST_ID>

# Load from any static URL (.json.gz, .json, manifest.json, or single .csv)
https://<your-site>/close-reader/?url=https://<host>/study_bundle.json.gz

# Deep-link straight to a term, co-occurrence comparison, or Graph node
https://<your-site>/close-reader/?gist=<GIST_ID>&mode=single&term=free+speech&ctx=sentence
https://<your-site>/close-reader/?gist=<GIST_ID>&mode=compare&term=free+speech&termB=hate+speech&co=1&scope=paragraph
https://<your-site>/close-reader/?url=https://<host>/study_bundle.json.gz&mode=graph&node=D001
```

---

## Run Tests

```bash
cd close-reader
npm test
```
