# LexiScape

Modular NLP, multilevel semantic clustering, and socio-semantic network cartography pipeline.

**Single source of truth** in `src/lexiscape/` that runs three ways:
1. **Local CLI / config-driven pipeline** (on macOS or any single computer) with Excel-ready `;`-delimited CSV curation + optional color-coded `.xlsx` workbook.
2. **Self-contained Google Colab `.ipynb`** compiled to `dist/LexiScape_<version>.ipynb` (ready to upload, duplicate, or share on Google Drive with Google Sheets integration intact).
3. **Self-contained local JupyterLab `.ipynb`** compiled to `dist/LexiScape_<version>_jupyter.ipynb` (same `ipywidgets` dashboards, powered by the local `;`-CSV / `.xlsx` backend).

---

## Project Layout

```text
LexiScape/
├── pyproject.toml                  # Dependencies & CLI entrypoint (`lexiscape`)
├── configs/
│   └── project.example.toml        # Template config for local CLI runs
├── src/lexiscape/
│   ├── config.py                   # TOML/JSON config loader & per-project paths
│   ├── parsing.py                  # Block 1: Corpus parsing & temporal filtering
│   ├── extraction.py               # Block 2: spaCy lexical extraction & scoring
│   ├── clustering.py               # Block 2.5: Multilingual E5 + UMAP + Louvain
│   ├── indexing.py                 # Block 3: Document-term indexing
│   ├── network.py                  # Final Block: Standard, Bipartite & GEXF export
│   ├── pipeline.py                 # Local stage orchestrator
│   ├── cli.py                      # `lexiscape` CLI
│   └── curation/
│       ├── logic.py                # Shared merge/consolidation rules (Colab + Local)
│       ├── local_backend.py        # ';'-CSV (UTF-8 BOM) + optional formatted .xlsx
│       └── colab_sheets.py         # Google Colab + Google Sheets backend
├── notebook_cells/                 # Thin UI cells & intro guide for notebook compilation
├── scripts/
│   └── build_notebook.py           # Compiles self-contained Colab & JupyterLab .ipynb
├── projects/<project_name>/        # Per-project local workspace (CSV/XLSX, checkpoints, exports)
├── dist/                           # Compiled self-contained .ipynb releases
└── tests/                          # Automated tests
```

---

## Local Setup (Python 3.12 Recommended on Apple Silicon)

```bash
python3.12 -m venv .venv
source .venv/bin/activate

# Core + Excel + CLI + tests
pip install -e ".[dev]"

# Add spaCy (Block 2), semantic clustering (Block 2.5), and/or JupyterLab as needed:
pip install -e ".[all]"
```

---

## Local CLI Workflow (Human-in-the-Loop)

```bash
# 1. Create a project config
lexiscape init --output configs/my_study.toml --name MyStudy --corpus data/corpus.csv

# 2. Block 1 & Block 2: Parse corpus and extract candidate terms
lexiscape run --config configs/my_study.toml --from parse --to extract
```

This creates:
- `projects/MyStudy/01_Lexical_Curation.csv` (`;`-delimited UTF-8 BOM for Excel)
- `projects/MyStudy/LexiScape_MyStudy.xlsx` (optional formatted Excel workbook with `01_Lexical_Curation` tab)

Open either file in Excel, mark kept terms (`y` in `Keep? (y)`) and synonyms (`Merge Into (Target)`), and save. LexiScape automatically reads whichever file was modified most recently.

```bash
# 3. Block 2.5 (optional): Multilevel semantic clustering
lexiscape cluster --config configs/my_study.toml
```

This exports `projects/MyStudy/02_Semantic_Clusters.csv` (sorted by cluster) and updates the color-coded `02_Semantic_Clusters` tab in `LexiScape_MyStudy.xlsx`.

```bash
# 4. Block 3 & Final Block: Consolidate curations, index corpus, and export Gephi CSV + .gexf
lexiscape run --config configs/my_study.toml --from index --to network

# Check project artifacts at any time
lexiscape status --config configs/my_study.toml
```

---

## Compiling Self-Contained Notebooks for Google Drive / JupyterLab

After tweaking code in `src/lexiscape/` or `notebook_cells/`, compile fresh standalone notebooks with one command:

```bash
# Build both Colab (for Google Drive) and JupyterLab versions
python scripts/build_notebook.py --target both --version 1.3
# Or via the CLI:
lexiscape build-notebook --target colab --version 1.3
lexiscape build-notebook --target jupyter --version 1.3
```

Outputs:
- `dist/LexiScape_1_3.ipynb` — 100% self-contained Google Colab notebook (upload to Google Drive so anyone can run, duplicate, or download it).
- `dist/LexiScape_1_3_jupyter.ipynb` — 100% self-contained local JupyterLab notebook using `;`-CSV + `.xlsx` curation.
