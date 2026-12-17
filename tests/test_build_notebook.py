"""Tests for the dual-target self-contained notebook compiler (Colab + JupyterLab)."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_notebook  # type: ignore[import-not-found]
from lexiscape.network import build_network_viewer_html


class TestBuildNotebook(unittest.TestCase):
    def _assert_valid_self_contained_notebook(self, nb_path: Path, expected_runtime: str) -> dict:
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(nb["cells"][0]["cell_type"], "markdown")

        # Symmetric layout: 15 cells for JupyterLab (Steps 0..6), 17 cells for Colab (Steps 0..7)
        expected_code_count = 8 if expected_runtime == "colab" else 7
        expected_md_count = expected_code_count + 1
        self.assertEqual(len(nb["cells"]), expected_code_count + expected_md_count)
        md_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(md_cells), expected_md_count)
        self.assertEqual(len(code_cells), expected_code_count)

        # Markdown step titles carry ONLY the step heading (subtitles live inside loaded panels)
        expected_titles = [
            "Step 0 — Setup & Engine Loader",
            "Step 1 — Select Project Folder & Resume Session",
            "Step 2 — Load Corpus & Attach Metadata (Optional)",
            "Step 3 — Extract & Curate Terms",
            "Step 4 — Cluster Terms Semantically",
            "Step 5 — Index Curated Terms",
            "Step 6 — Build, Visualize & Export Network",
        ]
        if expected_runtime == "colab":
            expected_titles.append("Step 7 — Disconnect Google Drive & Revoke Access (Optional)")
        for md_cell, expected in zip(md_cells[1:], expected_titles):
            md_text = "".join(md_cell["source"]).strip()
            self.assertIn(expected, md_text)
            self.assertEqual(len(md_text.splitlines()), 1, f"Markdown header should be title-only: {md_text!r}")

        expected_prompts = {
            1: "TO SELECT YOUR PROJECT FOLDER & RESUME SESSION",
            2: "TO LOAD CORPUS AND METADATA",
            3: "TO EXTRACT & CURATE TERMS",
            4: "TO CLUSTER TERMS SEMANTICALLY",
            5: "TO INDEX CURATED TERMS",
            6: "TO BUILD, VISUALIZE & EXPORT NETWORK",
            7: "TO DISCONNECT GOOGLE DRIVE & REVOKE ACCESS",
        }
        view_hint = "click 'Show code' to view code" if expected_runtime == "colab" else "click '•••' to view code"
        all_code = ""
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            first_line = src.splitlines()[0] if src.splitlines() else ""
            if idx == 0:
                self.assertIn(f"RUN THIS CELL ONCE TO LOAD ALL LEXISCAPE FUNCTIONS ({view_hint})", first_line)
            elif expected_runtime == "colab" and idx == 1:
                self.assertIn(f"RUN THIS CELL TO SELECT YOUR PROJECT FOLDER & CHECK RESUME STATUS ({view_hint})", first_line)
            else:
                self.assertIn(f"RUN THIS CELL TO LOAD THE USER PANEL {expected_prompts[idx]} ({view_hint})", first_line)
                if idx <= 6:
                    self.assertIn(f"lexiscape_require_step_ready({idx})", src)
            self.assertNotIn("auto-enabled for small corpus", src)

            all_code += "\n" + src
            self.assertNotIn("from lexiscape", src, f"Code cell {idx} leaked internal import")
            self.assertNotIn("import lexiscape", src, f"Code cell {idx} leaked internal import")

            sanitized = "".join(
                ("pass\n" if line.lstrip().startswith("!") else line)
                for line in src.splitlines(keepends=True)
            )
            ast.parse(sanitized)

        step0_src = "".join(code_cells[0]["source"])
        for step_num in range(1, 7):
            self.assertIn(f"STEP {step_num} FUNCTIONS", step0_src)
        self.assertIn("lexiscape_select_project_folder", step0_src)
        self.assertIn("lexiscape_scan_workspace", step0_src)
        self.assertIn("lexiscape_require_step_ready", step0_src)
        self.assertIn("lexiscape_status_box", step0_src)
        self.assertIn(f'LEXISCAPE_RUNTIME = "{expected_runtime}"', all_code)
        return nb

    def test_compile_colab_notebook(self) -> None:
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "LexiScape_1_2.ipynb"
            build_notebook.build(target="colab", version="1.2", output_path=out)
            nb = self._assert_valid_self_contained_notebook(out, expected_runtime="colab")

            self.assertIn("colab", nb["metadata"])
            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            for cc in code_cells:
                self.assertEqual(cc["metadata"].get("cellView"), "form")

            intro = "".join(nb["cells"][0]["source"])
            self.assertIn("Google Colab (Version 1.2)", intro)
            self.assertIn("Select Project Folder & Resume Session", intro)
            self.assertIn("Recommended Google Colab Runtime", intro)
            self.assertIn("T4 GPU", intro)

            step0 = "".join(code_cells[0]["source"])
            all_colab_code = "\n".join("".join(c["source"]) for c in code_cells)
            self.assertNotIn("_colab_drive.mount", step0)
            self.assertIn("!pip install -q openpyxl", step0)
            self.assertIn("!npm install --no-save --silent graphology", step0)
            self.assertIn("LocalCsvExcelBackend", step0)

            # Minimal permissions guardrail: zero Google Cloud / Sheets API OAuth anywhere in Colab notebook
            self.assertNotIn("authenticate_user", all_colab_code)
            self.assertNotIn("gspread", all_colab_code)
            self.assertNotIn("googleapis.com/auth/", all_colab_code)
            self.assertNotIn("googleapiclient", all_colab_code)

            step1 = "".join(code_cells[1]["source"])
            self.assertIn("use_drive_folder", step1)
            self.assertIn("drive_folder_path", step1)
            self.assertIn("_colab_drive.mount", step1)
            self.assertIn("lexiscape_resolve_drive_folder_input", step1)
            self.assertIn("lexiscape_scan_workspace", step1)
            self.assertIn("Privacy & Minimal Permissions", step1)

            # Colab rejects any `# @<tag>` outside {@title, @markdown, @param}
            allowed_colab_tags = {"@title", "@markdown", "@param"}
            for c_idx, cell in enumerate(code_cells):
                for line in "".join(cell["source"]).splitlines():
                    m_tag = re.match(r"^\s*#\s*(@[A-Za-z_]\w*)", line)
                    if m_tag:
                        self.assertIn(
                            m_tag.group(1),
                            allowed_colab_tags,
                            f"Illegal Colab annotation {m_tag.group(1)} in code cell {c_idx}: {line}",
                        )

            step3_src = "".join(code_cells[3]["source"])
            step4_src = "".join(code_cells[4]["source"])
            self.assertNotIn("Save TSV Checkpoint", step3_src)
            self.assertNotIn("Export to Google Sheets", step3_src)
            self.assertNotIn("Export to Google Sheets", step4_src)
            self.assertIn("Run 3-Tier Clustering & Export", step4_src)
            self.assertIn("Large Vocabulary Advisory", step4_src)
            self.assertIn("SelectionSlider", step4_src)
            self.assertIn("range(25, 1, -1)", step4_src)
            self.assertNotIn("Methodological Limit Exceeded", step4_src)
            self.assertNotIn("Too Many Terms Selected", step0)

            step7_src = "".join(code_cells[7]["source"])
            self.assertIn("flush_and_unmount", step7_src)
            self.assertIn("myaccount.google.com/permissions", step7_src)
            self.assertIn("Unmount Drive & Revoke Access", step7_src)

    def test_compile_jupyter_notebook_guards_and_cross_runtime_resume(self) -> None:
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "LexiScape_1_2_jupyter.ipynb"
            build_notebook.build(target="jupyter", version="1.2", output_path=out)
            nb = self._assert_valid_self_contained_notebook(out, expected_runtime="jupyter")

            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            intro_jup = "".join(nb["cells"][0]["source"])
            self.assertNotIn("Recommended Google Colab Runtime", intro_jup)
            self.assertNotIn("colab", nb["metadata"])
            for cc in code_cells:
                self.assertNotIn("cellView", cc["metadata"])
                self.assertTrue(cc["metadata"].get("jupyter", {}).get("source_hidden"))

            all_code = "\n".join("".join(c["source"]) for c in code_cells)
            self.assertNotIn("!pip install", all_code)
            self.assertIn("_lexiscape_ensure_local_dependencies", all_code)
            self.assertIn("sentence-transformers", all_code)
            self.assertIn("graphology-layout-forceatlas2", all_code)
            self.assertNotIn("google.colab", all_code)
            self.assertIn("LocalCsvExcelBackend", all_code)
            self.assertIn("▶ Connect Project Folder & Check Status", all_code)
            self.assertIn("▶ Load Corpus", all_code)
            self.assertIn("🔗 Merge Metadata into Corpus", all_code)
            self.assertIn("▶ Run Step 3: Extract Terms", all_code)
            self.assertIn("detect_named_entities", all_code)
            self.assertIn("L2 Semantic Neighbors (KNN):", all_code)
            self.assertIn("▶ Run Step 5: Index Corpus", all_code)
            self.assertIn("Select All", all_code)
            self.assertIn("_adv_acc_0", all_code)

            # --- SESSION 1: Run Step 0 -> Step 1 -> Step 2 (Corpus + Metadata) -> Step 3 -> Curate ---
            data_dir = Path(tmp) / "study_resume"
            data_dir.mkdir()
            (data_dir / "D001.txt").write_text("The United States and U.S. discussed freedom of expression.", encoding="utf-8")
            (data_dir / "D002.txt").write_text("The European Union and E.U. debated freedom of expression.", encoding="utf-8")
            (data_dir / "metadata.csv").write_text("doc_code,name,category\nD001,Alpha,US_Camp\nD002,Beta,EU_Camp\n", encoding="utf-8")

            ns1: dict = {}
            # Running Step 1 before Step 0 must NOT crash or create _w_project_folder
            exec("".join(code_cells[1]["source"]), ns1)
            self.assertNotIn("_w_project_folder", ns1)

            # Run Step 0: Steps 2..6 must stay blocked until Step 1 connects a project folder
            exec("".join(code_cells[0]["source"]), ns1)
            for s in (2, 3, 4, 5, 6):
                self.assertFalse(ns1["lexiscape_require_step_ready"](s))

            # Run Step 1: connect project folder (fresh folder -> unlocks Step 2 only)
            exec("".join(code_cells[1]["source"]), ns1)
            ns1["_w_project_folder"].value = str(data_dir)
            ns1["_on_run_block"](None)
            self.assertTrue(ns1["lexiscape_require_step_ready"](2))
            self.assertFalse(ns1["lexiscape_require_step_ready"](3))

            # Run Step 2: load corpus ('.') AND attach metadata.csv right in the same panel
            exec("".join(code_cells[2]["source"]), ns1)
            ns1["on_load_corpus_clicked"](None)
            self.assertTrue(ns1["lexiscape_require_step_ready"](3))
            self.assertFalse(ns1["lexiscape_require_step_ready"](4))
            ns1["on_inspect_clicked"](None)
            self.assertEqual(ns1["meta_col_dd"].__class__.__name__, "Dropdown")
            self.assertEqual(list(ns1["meta_col_dd"].options), ["doc_code", "name", "category"])
            ns1["on_merge_clicked"](None)
            self.assertIn("category", ns1["parsed_corpus_df"].columns)

            # Run Step 3: extract & auto-export uncurated 01_Lexical_Curation -> Step 4 stays locked until curated!
            exec("".join(code_cells[3]["source"]), ns1)
            self.assertEqual(ns1["_w_textual_fields"].__class__.__name__, "Dropdown")
            self.assertIn("text", ns1["_w_textual_fields"].options)
            self.assertIn("category", ns1["_w_textual_fields"].options)
            self.assertEqual(ns1["_w_textual_fields"].value, "text")
            ns1["_w_min_freq"].value = 1
            ns1["_w_min_c_value"].value = 0.0
            ns1["_w_min_topG2"].value = 0.0
            ns1["_on_run_block"](None)
            self.assertFalse(ns1["lexiscape_require_step_ready"](4))

            # Curate 01_Lexical_Curation.csv (mark 'y') + simulate completed Step 4 & Step 5 checkpoints on disk
            exp_dir = data_dir / "LS_exports"
            cur_csv = exp_dir / "01_Lexical_Curation.csv"
            df_cur = pd.read_csv(cur_csv, sep=";", encoding="utf-8-sig")
            df_cur["Keep? (y)"] = "y"
            df_cur.to_csv(cur_csv, sep=";", index=False, encoding="utf-8-sig")
            xlsx_p = exp_dir / "LexiScape_study_resume.xlsx"
            if xlsx_p.exists():
                xlsx_p.unlink()

            # Write a synthetic Step 4 clusters checkpoint so we can run Step 5 cleanly
            cl_df = pd.DataFrame(
                {
                    "Main form": df_cur["Main form"].tolist(),
                    "Target Canonical Form (Final Merge)": [""] * len(df_cur),
                    "Frequency": df_cur["Frequency"].tolist(),
                    "Cluster_L1_Agglom": ["Singleton"] * len(df_cur),
                    "Cluster_L2_Louvain": ["00: freedom of expression"] * len(df_cur),
                    "Cluster_L3_BERTopic": ["00: freedom of expression"] * len(df_cur),
                }
            )
            cl_df.to_csv(exp_dir / "checkpoints" / "study_resume_semantic_clusters_checkpoint.tsv", sep="\t", index=False)

            # Run Step 5 in Session 1 to persist indexed checkpoints
            exec("".join(code_cells[5]["source"]), ns1)
            self.assertEqual(ns1["_w_textual_fields"].__class__.__name__, "Dropdown")
            self.assertIn("category", ns1["_w_textual_fields"].options)
            ns1["_on_run_block"](None)
            self.assertTrue(ns1["lexiscape_require_step_ready"](6))

            # --- SESSION 2 (BRAND-NEW RUNTIME): Run ONLY Step 0 + Step 1, then jump straight to Step 6! ---
            ns2: dict = {}
            exec("".join(code_cells[0]["source"]), ns2)
            exec("".join(code_cells[1]["source"]), ns2)
            ns2["_w_project_folder"].value = str(data_dir)
            ns2["_on_run_block"](None)

            # Verify automatic cross-runtime restoration & unlocked stages
            self.assertIn("parsed_corpus_df", ns2)
            self.assertIn("category", ns2["parsed_corpus_df"].columns)
            self.assertTrue(ns2["lexiscape_require_step_ready"](2))
            self.assertTrue(ns2["lexiscape_require_step_ready"](3))
            self.assertTrue(ns2["lexiscape_require_step_ready"](4))
            self.assertTrue(ns2["lexiscape_require_step_ready"](5))
            self.assertTrue(ns2["lexiscape_require_step_ready"](6))

            # Jump directly to Step 6 in the fresh runtime and export network!
            exec("".join(code_cells[6]["source"]), ns2)
            ns2["weight_metric_widget"].value = "raw_frequency"
            ns2["keep_all_pos_checkbox"].value = True
            ns2["process_and_display"](None)
            self.assertTrue((exp_dir / "study_resume_gephi_bipartite_network.gexf").exists())
            self.assertTrue((exp_dir / "study_resume_gephi_bipartite_network.html").exists())

    def test_colab_drive_folder_url_and_path_resolution(self) -> None:
        ns: dict = {"LEXISCAPE_RUNTIME": "colab"}
        exec(build_notebook._build_workspace_helpers_src(), ns)
        resolve_fn = ns["lexiscape_resolve_drive_folder_input"]

        with TemporaryDirectory() as tmp:
            mount = Path(tmp) / "drive"
            proj = mount / "MyDrive" / "LexiScape" / "CaseStudy"
            proj.mkdir(parents=True)
            shortcut = mount / ".shortcut-targets-by-id" / "1SharedFolderID987654" / "SharedCorpus"
            shortcut.mkdir(parents=True)

            id_map = {
                str(proj): "1AbCdEfGhIjKlMnOpQrSt",
                str(shortcut): "1SharedFolderID987654",
            }
            getter = lambda p: id_map.get(str(p), "")

            # 1. Relative path
            self.assertEqual(
                resolve_fn("LexiScape/CaseStudy", mount_root=str(mount)),
                str(mount / "MyDrive" / "LexiScape" / "CaseStudy"),
            )
            # 2. Full mounted path
            self.assertEqual(
                resolve_fn(str(proj), mount_root=str(mount)),
                str(proj),
            )
            # 3. Google Drive folder URL (with /u/0/ and query params)
            self.assertEqual(
                resolve_fn(
                    "https://drive.google.com/drive/u/0/folders/1AbCdEfGhIjKlMnOpQrSt?usp=sharing",
                    mount_root=str(mount),
                    xattr_getter=getter,
                ),
                str(proj),
            )
            # 4. Shared shortcut URL (resolved in O(1) via .shortcut-targets-by-id)
            self.assertEqual(
                resolve_fn(
                    "https://drive.google.com/drive/folders/1SharedFolderID987654",
                    mount_root=str(mount),
                    xattr_getter=getter,
                ),
                str(shortcut),
            )
            # 5. Root My Drive URL
            self.assertEqual(
                resolve_fn("https://drive.google.com/drive/my-drive", mount_root=str(mount)),
                str(mount / "MyDrive"),
            )
            # 6. Unknown folder URL raises clear FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                resolve_fn(
                    "https://drive.google.com/drive/folders/1DoesNotExistAtAll999",
                    mount_root=str(mount),
                    xattr_getter=getter,
                )

    def test_html_viewer_js_syntax_and_controls(self) -> None:
        nodes_df = pd.DataFrame(
            [
                {"Id": "D001", "Label": "Doc One", "Node_Class": "Metadata_Category", "Degree": 1, "Size": 40.0, "Color": "#4F90F3", "x": -100.0, "y": 50.0},
                {"Id": "freedom of expression", "Label": "freedom of expression", "Node_Class": "Term", "Degree": 1, "Size": 40.0, "Color": "#AAAAAA", "x": 100.0, "y": -50.0},
            ]
        )
        edges_df = pd.DataFrame(
            [{"Source": "D001", "Target": "freedom of expression", "Weight": 0.65, "Raw_Frequency": 3, "Type": "directed"}]
        )
        html_doc = build_network_viewer_html(nodes_df, edges_df, title="Test Viewer", directed=True)

        for ctrl_id in ("nodeSizeSlider", "edgeOpacitySlider", "labelDensitySlider", "labelSizeSlider", "labelAdjustBtn", "savePngBtn", "saveSvgBtn"):
            self.assertIn(ctrl_id, html_doc)
        self.assertIn("DURATION_MS = 1000", html_doc)
        self.assertNotIn("Math.min(8, Math.max(4.5", html_doc)

        m = re.search(r"<script>(.*)</script>", html_doc, flags=re.DOTALL)
        self.assertIsNotNone(m)
        js_code = m.group(1)  # type: ignore[union-attr]
        with TemporaryDirectory() as tmp:
            js_file = Path(tmp) / "viewer.js"
            js_file.write_text(js_code, encoding="utf-8")
            proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"Viewer JS syntax error: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
