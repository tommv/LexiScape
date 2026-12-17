# Welcome to LexiScape in {runtime_title} (Version {version}) 🚀

Transform unstructured and semi-structured text corpora into interactive, publication-ready socio-semantic networks—transparently, reproducibly, and directly inside your notebook. Drawing inspiration from *CorText Manager* and controversy-cartography methodologies, **LexiScape** combines modern multilingual NLP with a human-in-the-loop curation workflow.

---

## 🧭 Pipeline Overview (Step 0 → Step 6)

Execute each step **sequentially from top to bottom** (never click *"Run All"*, since human curation happens between Steps 3, 4, and 5). **Resuming previous work:** if you are returning to an existing project (even in a brand-new runtime), simply run **Step 0** and **Step 1**—LexiScape automatically detects saved checkpoints and curation tables in `<project_folder>/LS_exports/` and tells you which step you can jump straight to!

0. **⚙️ Step 0 — Setup & Engine Loader *(Run Once)*:** Loads all LexiScape functions (Steps 1–6) from a single clearly sectioned cell so advanced users can easily inspect or customize any step.
1. **📁 Step 1 — Select Project Folder & Resume Session:** Point to the folder where your project data, checkpoints, and exports live. {storage_summary} LexiScape immediately scans `<project_folder>/LS_exports/` for any previous work, restores saved data into memory, and shows which stage you can resume from (you can always re-run any earlier step if you prefer).
2. **📂 Step 2 — Load Corpus & Attach Metadata *(Optional)*:** Select your raw corpus file (`.csv`, `.tsv`, `.xlsx`, `.json`, `.txt`) or a folder of `.txt` files inside your project folder (format is auto-detected) to generate clean document IDs (`lexiscape_id`). Right inside the same panel, optionally attach an external `.csv`, `.tsv`, or `.xlsx` metadata table so every document attribute is available for inspection and network building later.
3. **🔍 Step 3 — Extract & Curate Terms:** Extract candidate phrases with multilingual **spaCy** (`en`, `pt`, `es`, `fr`) using `extended_noun_phrases` (capturing rich prepositional tails), optional size-aware **Named Entity** variant merging (`U.S.` ↔ `United States`, `E.U.` ↔ `European Union`), exact nested `C-value`, and document keyness (`Max_G2`). Automatically exports **{curation_target}** (`01_Lexical_Curation`) so you can mark terms to keep (`y`) and merge variants.
4. **🧩 Step 4 — Cluster Terms Semantically:** Encode your curated vocabulary with `intfloat/multilingual-e5-large-instruct` (cached in memory and on disk so slider re-runs take `< 1s`) and compute three complementary labeled tiers:
   - **Level 1 (`Cluster_L1_Agglom`)** — Agglomerative Cosine Hierarchy for strict synonyms (`Singleton` for unique terms).
   - **Level 2 (`Cluster_L2_Louvain`)** — Cosine-KNN + NetworkX Louvain for meso-level conceptual neighborhoods.
   - **Level 3 (`Cluster_L3_BERTopic`)** — Tuned BERTopic (`UMAP + HDBSCAN`) for coarse macro-topics.
   Automatically exports the sorted, color-coded table (`02_Semantic_Clusters`) to **{curation_target}** for optional canonical merges.
5. **📊 Step 5 — Index Curated Terms:** Reconcile all lexical and semantic merges from **{curation_target}**, scan the full corpus with linear-time word-boundary matching, longest-phrase priority, and once-per-sentence counting, and save the synchronized document–term matrix.
6. **🌐 Step 6 — Build, Visualize & Export Network:** Build a **Bipartite (Document/Metadata → Terms)** or **Standard (Term–Term)** network weighted by **Positive NPMI** *(or Dunning G², Chi², Raw Frequency)* with automatic **Target Density (%)** pruning. Spatialize with **Graphology ForceAtlas2 (LinLog mode, gravity = 0)** + **Noverlap**, explore inline in the built-in interactive HTML viewer (with Node Size, Edge Opacity, Label Density, Label Size, gentle 1-second Label Adjust, and 1-click **PNG** / **SVG** export), and export `.csv` tables plus a null-safe **Gephi / Gephi Lite `.gexf`**.

---

## ⚙️ Architecture Highlights
* **Resumable `LS_exports/` Workspace:** Every curation spreadsheet, checkpoint, and network export lives cleanly inside `<project_folder>/LS_exports/`, letting you close your notebook and resume seamlessly from any completed step in a new session.
* **Smart Curation Preservation:** {curation_details}
* **Normalized Edge Weights & Density Control:** Positive NPMI normalizes for both term frequency and document length, while the Target Density slider automatically finds the exact edge-weight threshold needed to hit your desired average connectivity.
* **Gephi-Ready `.gexf` + Self-Contained HTML Viewer:** Every `.gexf` embeds pre-computed ForceAtlas2 coordinates, per-partition degree sizing, partition colors, and 3-tier cluster attributes (`Cluster_L1_Agglom`, `Cluster_L2_Louvain`, `Cluster_L3_BERTopic`), while the interactive HTML viewer runs 100% offline with zero external CDN dependencies.
