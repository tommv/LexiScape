"""End-to-end tests for LexiScape parsing, CSV/Excel curation, indexing, and network export."""

from __future__ import annotations

import importlib.util
import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from lexiscape.config import LexiScapeConfig, load_config
from lexiscape.curation.local_backend import LocalCsvExcelBackend, read_csv_smart
from lexiscape.indexing import build_advanced_document_term_matrix
from lexiscape.parsing import parse_corpus_file
from lexiscape.pipeline import project_status, run_index, run_network, run_parse

HAS_OPENPYXL = importlib.util.find_spec("openpyxl") is not None
HAS_NETWORKX = importlib.util.find_spec("networkx") is not None


class TestLexiScapeCorePipeline(unittest.TestCase):
    def test_parse_corpus_semicolon_csv(self) -> None:
        with TemporaryDirectory() as tmp:
            corpus_path = Path(tmp) / "corpus.csv"
            corpus_path.write_text(
                "Title;Text;Year;Author\n"
                "Doc 1;Política pública e energia limpa;1999;Alice\n"
                "Doc 2;Política pública e transição energética;2022;Bob\n"
                "Doc 3;Políticas públicas e energia solar;2024;Alice\n",
                encoding="utf-8-sig",
            )
            df = parse_corpus_file(file_path=str(corpus_path))
            self.assertEqual(len(df), 3)
            self.assertEqual(list(df["lexiscape_id"]), [1, 2, 3])
            self.assertIn("title", df.columns)
            self.assertIn("year", df.columns)
            self.assertNotIn("lexiscape_year", df.columns)

            # Verify CSV cells larger than Python's 131,072-byte default csv.field_size_limit parse cleanly
            big_csv = Path(tmp) / "big_text.csv"
            long_text = ("digital services act " * 8000).strip()  # ~168 KB (> 131072 bytes)
            big_csv.write_text(f"doc_code;text\nD001;{long_text}\n", encoding="utf-8-sig")
            big_df = parse_corpus_file(file_path=str(big_csv))
            self.assertEqual(len(big_df), 1)
            self.assertGreater(len(big_df.loc[0, "text"]), 131072)

    def test_local_csv_curation_semicolon_utf8_bom_and_preservation(self) -> None:
        with TemporaryDirectory() as tmp:
            backend = LocalCsvExcelBackend(
                projects_root=tmp,
                csv_delimiter=";",
                export_xlsx=HAS_OPENPYXL,
                create_backups=True,
            )
            terms_df = pd.DataFrame(
                [
                    {
                        "Rank": 1,
                        "Main form": "política pública",
                        "Forms": "política pública (10)|&|políticas públicas (4)",
                        "Frequency": 14,
                        "Score": 42.0,
                    },
                    {
                        "Rank": 2,
                        "Main form": "politica publica",
                        "Forms": "politica publica (3)",
                        "Frequency": 3,
                        "Score": 12.0,
                    },
                    {
                        "Rank": 3,
                        "Main form": "energia solar",
                        "Forms": "energia solar (8)",
                        "Frequency": 8,
                        "Score": 25.0,
                    },
                    {
                        "Rank": 4,
                        "Main form": "noise term",
                        "Forms": "noise term (2)",
                        "Frequency": 2,
                        "Score": 4.0,
                    },
                ]
            )

            csv_path = Path(backend.export_lexical_curation(terms_df, project_name="Demo Study"))
            self.assertTrue(csv_path.exists())
            raw_bytes = csv_path.read_bytes()
            # UTF-8 BOM check + semicolon delimiter check
            self.assertTrue(raw_bytes.startswith(b"\xef\xbb\xbf"))
            self.assertIn("Rank;Main form;Frequency;Keep? (y);Merge Into (Target);Forms", raw_bytes.decode("utf-8-sig"))

            # Simulate user curating the CSV in Excel (keeping 2 terms, merging 1, dropping 1)
            df_edit = read_csv_smart(csv_path)
            df_edit.loc[df_edit["Main form"] == "política pública", "Keep? (y)"] = "y"
            df_edit.loc[df_edit["Main form"] == "politica publica", "Merge Into (Target)"] = "política pública"
            df_edit.loc[df_edit["Main form"] == "energia solar", "Keep? (y)"] = "y"
            df_edit.to_csv(csv_path, sep=";", index=False, encoding="utf-8-sig")

            # Verify re-export preserves manual edits and creates backup
            backend.export_lexical_curation(terms_df, project_name="Demo Study")
            reloaded_raw = read_csv_smart(csv_path)
            self.assertEqual(
                reloaded_raw.loc[reloaded_raw["Main form"] == "política pública", "Keep? (y)"].iloc[0],
                "y",
            )
            self.assertEqual(
                reloaded_raw.loc[reloaded_raw["Main form"] == "politica publica", "Merge Into (Target)"].iloc[0],
                "política pública",
            )
            backups = list((csv_path.parent / "backups").glob("*.bak"))
            self.assertGreaterEqual(len(backups), 1)

            # Verify lexical curation consolidation rules
            curated = backend.load_lexical_curation(project_name="Demo Study")
            self.assertEqual(len(curated), 2)
            pol_row = curated[curated["Main form"] == "política pública"].iloc[0]
            self.assertEqual(int(float(pol_row["Frequency"])), 17)
            self.assertIn("politica publica (3)", pol_row["Forms"])

            # Verify semantic clusters export sorting + preservation + consolidation
            clusters_df = pd.DataFrame(
                [
                    {
                        "Main form": "energia solar",
                        "Frequency": 8,
                        "Modularity_L1 (res=0.2)": 1,
                        "Target Canonical Form (Final Merge)": "",
                    },
                    {
                        "Main form": "política pública",
                        "Frequency": 17,
                        "Modularity_L1 (res=0.2)": 0,
                        "Target Canonical Form (Final Merge)": "",
                    },
                ]
            )
            cl_csv = Path(backend.export_semantic_clusters(clusters_df, project_name="Demo Study"))
            cl_read = read_csv_smart(cl_csv)
            # Sorted by Modularity_L1 ascending -> cluster 0 comes first
            self.assertEqual(cl_read.iloc[0]["Main form"], "política pública")

            # Add a semantic rename in CSV and verify consolidation picks it up
            cl_read.loc[cl_read["Main form"] == "energia solar", "Target Canonical Form (Final Merge)"] = "solar energy"
            cl_read.to_csv(cl_csv, sep=";", index=False, encoding="utf-8-sig")
            # Ensure CSV mtime is newer than any xlsx written just before
            future = time.time() + 2
            os.utime(cl_csv, (future, future))

            consolidated = backend.load_consolidated_terms(project_name="Demo Study")
            self.assertIn("solar energy", set(consolidated["Main form"]))
            mod_table = backend.load_semantic_clusters_for_network(project_name="Demo Study")
            self.assertIsNotNone(mod_table)
            self.assertIn("solar energy", set(mod_table["join_key"]))

    def test_extended_noun_phrases_prepositional_extraction(self) -> None:
        from lexiscape.extraction import run_terms_extraction

        df_docs = pd.DataFrame(
            [
                {"text": "The importance of doubling moderation effort protects freedom of expression."},
                {"text": "The Code of Practice on Disinformation defends freedom of expression across Europe."},
                {"text": "The President of the United States debated the Code of Practice on Disinformation."},
                {"text": "Regulators stressed the importance of doubling moderation effort."},
            ]
        )
        res = run_terms_extraction(
            df=df_docs,
            textual_fields="text",
            min_c_value=1.0,
            min_freq=1,
            min_topG2=0.0,
            list_length=100,
            language="english",
            monograms_forbidden=True,
            max_length=10,
            linguistic_preprocessing=True,
            grammatical_criterion="extended_noun_phrases",
            ranking_principle="C-value",
            use_default_stoplist=False,
            stoplist_output_path="",
        )
        terms = set(res["Main form"])
        self.assertIn("freedom of expression", terms)
        self.assertIn("importance of doubling moderation effort", terms)
        self.assertIn("code of practice on disinformation", terms)
        self.assertIn("president of the united states", terms)

        # Verify min_freq=2 drops single-occurrence phrases like 'president of the united states'
        res_strict = run_terms_extraction(
            df=df_docs,
            textual_fields="text",
            min_c_value=3.0,
            min_freq=2,
            min_topG2=0.0,
            list_length=100,
            language="english",
            monograms_forbidden=True,
            max_length=10,
            linguistic_preprocessing=True,
            grammatical_criterion="extended_noun_phrases",
            ranking_principle="C-value",
            use_default_stoplist=False,
            stoplist_output_path="",
        )
        strict_terms = set(res_strict["Main form"])
        self.assertIn("freedom of expression", strict_terms)
        self.assertIn("importance of doubling moderation effort", strict_terms)
        self.assertNotIn("president of the united states", strict_terms)

    def test_nested_c_value_and_non_overlapping_indexing(self) -> None:
        from lexiscape.extraction import run_terms_extraction

        # 'article 10 of the european convention' ONLY appears nested inside the full phrase,
        # whereas 'human rights' also appears standalone, and 'jim jordan' appears standalone
        # independently of 'rep. jim jordan' (must NOT be falsely penalized!).
        df_docs = pd.DataFrame(
            [
                {"lexiscape_id": 1, "text": "Courts cited Article 10 of the European Convention on Human Rights repeatedly. Article 10 of the European Convention on Human Rights protects expression. Rep. Jim Jordan spoke. Rep. Jim Jordan testified. Rep. Jim Jordan asked."},
                {"lexiscape_id": 2, "text": "Article 10 of the European Convention on Human Rights applies here. Regulators must respect human rights online. Jim Jordan responded. Jim Jordan agreed."},
                {"lexiscape_id": 3, "text": "Defending human rights and international human rights standards remains central. Rep. Jim Jordan concluded."},
            ]
        )

        # 1. Exact span nested C-value drops the pure fragment while keeping full title, standalone 'human rights', and standalone 'jim jordan'
        extracted = run_terms_extraction(
            df=df_docs,
            textual_fields="text",
            min_c_value=2.0,
            min_freq=2,
            min_doc_count=1,
            min_topG2=0.0,
            list_length=100,
            language="english",
            monograms_forbidden=True,
            max_length=10,
            linguistic_preprocessing=True,
            grammatical_criterion="extended_noun_phrases",
            ranking_principle="C-value",
            use_default_stoplist=False,
            stoplist_output_path="",
        )
        ext_terms = set(extracted["Main form"])
        self.assertIn("article 10 of the european convention on human rights", ext_terms)
        self.assertIn("human rights", ext_terms)
        self.assertIn("jim jordan", ext_terms)
        self.assertIn("rep. jim jordan", ext_terms)
        self.assertNotIn("article 10 of the european convention", ext_terms)

        # 2. Non-overlapping longest-match indexing must NOT double-count 'human rights' inside the full Article 10 title
        curated_terms = pd.DataFrame(
            [
                {
                    "Main form": "article 10 of the european convention on human rights",
                    "Forms": "article 10 of the european convention on human rights (3)",
                },
                {
                    "Main form": "human rights",
                    "Forms": "human rights (3)",
                },
            ]
        )
        occ_no_overlap, sum_no_overlap = build_advanced_document_term_matrix(
            corpus_df=df_docs,
            terms_df=curated_terms,
            textual_fields="text",
            word_boundaries=True,
            case_sensitive=False,
            one_occurrence_per_sentence=False,
            non_overlapping_longest_match=True,
        )
        # Doc 1 has ONLY the full Article 10 phrase (2x) -> 'human rights' should NOT match Doc 1
        doc1_terms = set(occ_no_overlap[occ_no_overlap["lexiscape_id"] == 1]["term"])
        self.assertEqual(doc1_terms, {"article 10 of the european convention on human rights"})

        freq_no_overlap = dict(zip(sum_no_overlap["main form"], sum_no_overlap["frequency"]))
        self.assertEqual(freq_no_overlap["article 10 of the european convention on human rights"], 3)
        self.assertEqual(freq_no_overlap["human rights"], 3)  # 1 in Doc 2 + 2 in Doc 3 (0 from Article 10!)

        # Default one_occurrence_per_sentence=True caps Doc 3's single sentence (2 mentions -> 1)
        _, sum_per_sent = build_advanced_document_term_matrix(
            corpus_df=df_docs,
            terms_df=curated_terms,
            textual_fields="text",
            word_boundaries=True,
            case_sensitive=False,
            one_occurrence_per_sentence=True,
            non_overlapping_longest_match=True,
        )
        freq_per_sent = dict(zip(sum_per_sent["main form"], sum_per_sent["frequency"]))
        self.assertEqual(freq_per_sent["human rights"], 2)  # 1 in Doc 2 + 1 in Doc 3

        # Legacy mode (non_overlapping_longest_match=False) counts substring matches independently (3 + 3 = 6)
        _, sum_overlap = build_advanced_document_term_matrix(
            corpus_df=df_docs,
            terms_df=curated_terms,
            textual_fields="text",
            word_boundaries=True,
            case_sensitive=False,
            one_occurrence_per_sentence=False,
            non_overlapping_longest_match=False,
        )
        freq_overlap = dict(zip(sum_overlap["main form"], sum_overlap["frequency"]))
        self.assertEqual(freq_overlap["human rights"], 6)

    def test_max_g2_and_min_doc_count_filtering(self) -> None:
        from lexiscape.extraction import run_terms_extraction

        # 8 docs: 'generic filler' appears evenly once in every doc (Max_G2 ~ 0),
        # 'digital services act' spikes heavily in docs 0 & 1 (high Max_G2, doc_count=2),
        # 'single doc artifact' appears 4 times in doc 7 only (high Max_G2, doc_count=1).
        docs = [
            {"text": "Generic filler notes. The Digital Services Act passed. The Digital Services Act applies. The Digital Services Act regulates platforms. The Digital Services Act matters. The Digital Services Act helps."},
            {"text": "Generic filler notes. The Digital Services Act requires audits. The Digital Services Act sets rules."},
            {"text": "Generic filler notes. Solar panels and clean energy policies."},
            {"text": "Generic filler notes. Wind turbines and grid storage policies."},
            {"text": "Generic filler notes. Electric vehicles and charging infrastructure."},
            {"text": "Generic filler notes. Public transit and urban planning."},
            {"text": "Generic filler notes. Agricultural subsidies and water conservation."},
            {"text": "Generic filler notes. Marine biodiversity and coastal habitats."},
            {"text": "Generic filler notes. Forest management and wildfire prevention."},
            {"text": "Generic filler notes. Medical diagnostics and hospital funding."},
            {"text": "Generic filler notes. Quantum computing and semiconductor supply."},
            {"text": "Generic filler notes. Single doc artifact appeared. Single doc artifact repeated. Single doc artifact returned. Single doc artifact persisted."},
        ]
        df_docs = pd.DataFrame(docs)

        res_g2 = run_terms_extraction(
            df=df_docs,
            textual_fields="text",
            min_c_value=3.0,
            min_freq=2,
            min_doc_count=1,
            min_topG2=6.63,
            list_length=100,
            language="english",
            monograms_forbidden=True,
            max_length=10,
            linguistic_preprocessing=True,
            grammatical_criterion="extended_noun_phrases",
            ranking_principle="Max_G2",
            use_default_stoplist=False,
            stoplist_output_path="",
        )
        terms_g2 = set(res_g2["Main form"])
        self.assertIn("Max_G2", res_g2.columns)
        self.assertIn("digital services act", terms_g2)
        self.assertIn("single doc artifact", terms_g2)
        # Uniformly spread filler has low Max_G2 and is pruned by min_topG2=6.63
        self.assertNotIn("generic filler", terms_g2)

        # min_doc_count=2 removes single-document artifacts while keeping cross-doc terms
        res_doc2 = run_terms_extraction(
            df=df_docs,
            textual_fields="text",
            min_c_value=3.0,
            min_freq=2,
            min_doc_count=2,
            min_topG2=6.63,
            list_length=100,
            language="english",
            monograms_forbidden=True,
            max_length=10,
            linguistic_preprocessing=True,
            grammatical_criterion="extended_noun_phrases",
            ranking_principle="Max_G2",
            use_default_stoplist=False,
            stoplist_output_path="",
        )
        terms_doc2 = set(res_doc2["Main form"])
        self.assertIn("digital services act", terms_doc2)
        self.assertNotIn("single doc artifact", terms_doc2)

        # Single-document corpus automatically bypasses min_max_g2 without failing
        res_single = run_terms_extraction(
            df=df_docs.iloc[:1],
            textual_fields="text",
            min_c_value=3.0,
            min_freq=2,
            min_doc_count=1,
            min_topG2=6.63,
            list_length=100,
            language="english",
            monograms_forbidden=True,
            max_length=10,
            linguistic_preprocessing=True,
            grammatical_criterion="extended_noun_phrases",
            ranking_principle="C-value",
            use_default_stoplist=False,
            stoplist_output_path="",
        )
        self.assertIn("digital services act", set(res_single["Main form"]))

    def test_english_noun_chunk_determiner_stripping(self) -> None:
        from lexiscape.extraction import run_terms_extraction

        df_docs = pd.DataFrame(
            [
                {"text": "The European Commission enforced the Digital Services Act on large social media platforms."},
                {"text": "The Digital Services Act requires the European Commission to audit their content moderation."},
                {"text": "A social media platform must report how their content moderation affects free speech."},
            ]
        )
        res = run_terms_extraction(
            df=df_docs,
            textual_fields="text",
            min_c_value=1.0,
            min_topG2=0.0,
            list_length=50,
            language="english",
            monograms_forbidden=True,
            max_length=4,
            linguistic_preprocessing=True,
            grammatical_criterion="noun_phrases",
            ranking_principle="Frequency",
            use_default_stoplist=True,
            stoplist_output_path="",
        )
        freq_map = dict(zip(res["Main form"], res["Frequency"]))
        self.assertEqual(freq_map.get("european commission"), 2)
        self.assertEqual(freq_map.get("digital services act"), 2)
        self.assertEqual(freq_map.get("content moderation"), 2)

    def test_lexical_curation_merge_into_brand_new_term(self) -> None:
        from lexiscape.curation.logic import apply_lexical_curation_rules

        df_raw = pd.DataFrame(
            [
                {
                    "Rank": 1,
                    "Main form": "rep. jim jordan",
                    "Frequency": "173",
                    "Keep? (y)": "",
                    "Merge Into (Target)": "jim jordan",
                    "Forms": "rep. jim jordan (173)",
                },
                {
                    "Rank": 2,
                    "Main form": "chair jordan",
                    "Frequency": "64",
                    "Keep? (y)": "",
                    "Merge Into (Target)": "Jim Jordan",
                    "Forms": "chair jordan (64)",
                },
                {
                    "Rank": 3,
                    "Main form": "free speech",
                    "Frequency": "328",
                    "Keep? (y)": "y",
                    "Merge Into (Target)": "",
                    "Forms": "free speech (328)",
                },
                {
                    "Rank": 4,
                    "Main form": "noise item",
                    "Frequency": "5",
                    "Keep? (y)": "",
                    "Merge Into (Target)": "",
                    "Forms": "noise item (5)",
                },
            ]
        )
        curated = apply_lexical_curation_rules(df_raw)
        self.assertEqual(len(curated), 2)
        self.assertEqual(set(curated["Main form"]), {"jim jordan", "free speech"})

        jj_row = curated[curated["Main form"] == "jim jordan"].iloc[0]
        self.assertEqual(int(jj_row["Frequency"]), 237)
        self.assertIn("rep. jim jordan (173)", jj_row["Forms"])
        self.assertIn("chair jordan (64)", jj_row["Forms"])
        self.assertIn("jim jordan", jj_row["Forms"])

    def test_three_tier_clustering_labels_excel_and_network_attributes(self) -> None:
        import numpy as np
        import openpyxl
        from lexiscape.clustering import SINGLETON_LABEL, cluster_terms_three_tier
        from lexiscape.curation.logic import extract_cluster_modularity_table
        from lexiscape.network import generate_standard_network

        # Construct 2 clear macro-topics with tight synonym sub-pairs + 1 isolated singleton
        rng = np.random.default_rng(42)
        v_topic_a = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        v_topic_b = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        v_isolated = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

        texts = [
            "u.s. companies", "american companies", "united states companies",
            "big tech", "tech platforms", "online platforms",
            "hate speech", "hateful speech", "hate speech laws",
            "free speech", "free expression", "political speech",
            "unrelated outlier concept",
        ]
        freqs = [120, 45, 12, 60, 30, 25, 200, 15, 35, 300, 40, 38, 5]
        embeddings = np.vstack([
            v_topic_a + np.array([0.0, 0.02, 0.01, 0.0, 0.0, 0.0]),
            v_topic_a + np.array([0.0, 0.03, 0.01, 0.0, 0.0, 0.0]),
            v_topic_a + np.array([0.0, 0.025, 0.01, 0.0, 0.0, 0.0]),
            v_topic_a + np.array([0.0, 0.15, 0.25, 0.0, 0.0, 0.0]),
            v_topic_a + np.array([0.0, 0.16, 0.24, 0.0, 0.0, 0.0]),
            v_topic_a + np.array([0.0, 0.17, 0.25, 0.0, 0.0, 0.0]),
            v_topic_b + np.array([0.02, 0.0, 0.0, 0.01, 0.0, 0.0]),
            v_topic_b + np.array([0.03, 0.0, 0.0, 0.01, 0.0, 0.0]),
            v_topic_b + np.array([0.025, 0.0, 0.0, 0.02, 0.0, 0.0]),
            v_topic_b + np.array([0.15, 0.0, 0.0, 0.25, 0.0, 0.0]),
            v_topic_b + np.array([0.16, 0.0, 0.0, 0.24, 0.0, 0.0]),
            v_topic_b + np.array([0.17, 0.0, 0.0, 0.25, 0.0, 0.0]),
            v_isolated + rng.normal(0, 0.001, size=6),
        ])

        df_clusters = cluster_terms_three_tier(
            texts=texts,
            freqs=freqs,
            embeddings=embeddings,
            agglom_min_cosine_sim=0.98,
            agglom_linkage="complete",
            umap_n_neighbors=4,
            min_cosine_sim=0.80,
            louvain_resolution=1.0,
            bertopic_umap_neighbors=4,
            bertopic_min_cluster_size=3,
            bertopic_min_samples=2,
            bertopic_reduce_outliers=True,
        )

        self.assertEqual(
            list(df_clusters.columns),
            [
                "Main form",
                "Target Canonical Form (Final Merge)",
                "Frequency",
                "Cluster_L1_Agglom",
                "Cluster_L2_Louvain",
                "Cluster_L3_BERTopic",
            ],
        )

        # Isolated term must be labeled Singleton at L1 and L2
        iso_row = df_clusters[df_clusters["Main form"] == "unrelated outlier concept"].iloc[0]
        self.assertEqual(iso_row["Cluster_L1_Agglom"], SINGLETON_LABEL)
        self.assertEqual(iso_row["Cluster_L2_Louvain"], SINGLETON_LABEL)

        # Tight synonym group should carry combined zero-padded ID + dominant term + size
        us_row = df_clusters[df_clusters["Main form"] == "u.s. companies"].iloc[0]
        am_row = df_clusters[df_clusters["Main form"] == "american companies"].iloc[0]
        self.assertEqual(us_row["Cluster_L1_Agglom"], am_row["Cluster_L1_Agglom"])
        self.assertRegex(us_row["Cluster_L1_Agglom"], r"^\d{2}: u\.s\. companies \(n=3\)$")
        self.assertRegex(us_row["Cluster_L2_Louvain"], r"^\d{2}: ")
        self.assertRegex(us_row["Cluster_L3_BERTopic"], r"^\d{2}: ")

        # Export to local CSV + formatted .xlsx and check neutral Singleton fill
        with TemporaryDirectory() as tmp:
            backend = LocalCsvExcelBackend(projects_root=tmp, export_xlsx=True)
            backend.export_semantic_clusters(df_clusters, project_name="ThreeTierTest")
            xlsx_path = Path(tmp) / "ThreeTierTest" / "LexiScape_ThreeTierTest.xlsx"
            wb = openpyxl.load_workbook(xlsx_path)
            ws = wb["02_Semantic_Clusters"]
            singleton_rows = [
                r for r in range(2, ws.max_row + 1) if ws.cell(row=r, column=4).value == SINGLETON_LABEL
            ]
            self.assertGreaterEqual(len(singleton_rows), 1)
            self.assertEqual(ws.cell(row=singleton_rows[0], column=4).fill.start_color.rgb[-6:], "FFFFFF")

        # Verify all 3 labeled columns propagate into Gephi network nodes
        mod_table = extract_cluster_modularity_table(df_clusters)
        self.assertIn("Cluster_L1_Agglom", mod_table.columns)
        self.assertIn("Cluster_L2_Louvain", mod_table.columns)
        self.assertIn("Cluster_L3_BERTopic", mod_table.columns)

        occ_df = pd.DataFrame([
            {"lexiscape_id": 1, "term": "u.s. companies", "frequency": 2},
            {"lexiscape_id": 1, "term": "big tech", "frequency": 2},
            {"lexiscape_id": 2, "term": "unrelated outlier concept", "frequency": 2},
        ])
        terms_df = pd.DataFrame([
            {"main form": "u.s. companies", "frequency": 120, "distinct number of documents": 10},
            {"main form": "big tech", "frequency": 60, "distinct number of documents": 8},
            {"main form": "unrelated outlier concept", "frequency": 5, "distinct number of documents": 1},
        ])
        nodes_df, _ = generate_standard_network(
            occ_df, terms_df, min_term_freq=1, clusters_mod_df=mod_table, edge_weight_metric="npmi", target_density_pct=100.0
        )
        self.assertIn("Cluster_L1_Agglom", nodes_df.columns)
        self.assertIn("Cluster_L2_Louvain", nodes_df.columns)
        self.assertIn("Cluster_L3_BERTopic", nodes_df.columns)

    def test_metadata_enrichment_and_bipartite_network(self) -> None:
        from lexiscape.network import generate_bipartite_network, merge_corpus_metadata

        with TemporaryDirectory() as tmp:
            meta_csv = Path(tmp) / "metadata.csv"
            meta_csv.write_text(
                "Doc_ID;Actor_Camp;Country\n"
                "d001;US_Gov;USA\n"
                "D002;EU_Regulator;EU\n"
                "D002;DUPLICATE_SHOULD_BE_IGNORED;EU\n",
                encoding="utf-8-sig",
            )
            corpus_df = pd.DataFrame(
                [
                    {"lexiscape_id": 1, "doc_code": "D001", "text": "Free speech policy"},
                    {"lexiscape_id": 2, "doc_code": "D002", "text": "Digital services act"},
                    {"lexiscape_id": 3, "doc_code": "D003", "text": "Unmatched doc"},
                ]
            )
            enriched, added = merge_corpus_metadata(
                corpus_df=corpus_df,
                metadata_file=str(meta_csv),
                corpus_join_col="doc_code",
                metadata_join_col="Doc_ID",
            )
            self.assertEqual(len(enriched), 3)  # Duplicate metadata row must NOT duplicate corpus docs
            self.assertEqual(added, ["actor_camp", "country"])
            self.assertEqual(enriched.loc[0, "actor_camp"], "US_Gov")
            self.assertEqual(enriched.loc[1, "actor_camp"], "EU_Regulator")
            self.assertTrue(pd.isna(enriched.loc[2, "actor_camp"]))

            # Verify re-merging is idempotent
            enriched_again, _ = merge_corpus_metadata(
                corpus_df=enriched,
                metadata_file=str(meta_csv),
                corpus_join_col="doc_code",
                metadata_join_col="Doc_ID",
            )
            self.assertEqual(list(enriched_again.columns), list(enriched.columns))

            # Build bipartite network using doc_code as second partition + extra metadata attributes
            occ_df = pd.DataFrame(
                [
                    {"lexiscape_id": 1, "term": "free speech", "frequency": 2},
                    {"lexiscape_id": 2, "term": "digital services act", "frequency": 3},
                ]
            )
            terms_df = pd.DataFrame(
                [
                    {"main form": "free speech", "frequency": 2, "distinct number of documents": 1},
                    {"main form": "digital services act", "frequency": 3, "distinct number of documents": 1},
                ]
            )
            from lexiscape.network import export_network_to_gexf

            b_nodes, b_edges = generate_bipartite_network(
                occ_df=occ_df,
                terms_df=terms_df,
                corpus_df=enriched,
                primary_col="doc_code",
                label_col="actor_camp",
                min_term_freq=1,
                metadata_attr_cols=["actor_camp", "country"],
                edge_weight_metric="npmi",
                target_density_pct=100.0,
                fa2_iterations=50,
            )
            self.assertIn("D001", set(b_nodes["Id"]))
            self.assertIn("D002", set(b_nodes["Id"]))
            self.assertEqual(len(b_edges), 2)
            # Edges are directed: Document -> Term
            self.assertTrue((b_edges["Type"] == "directed").all())

            # Default NPMI for exclusive co-occurrence is +1.0, and Raw_Frequency preserves occurrence sums (2 and 3)
            edge_map = {
                (r["Source"], r["Target"]): (r["Weight"], r["Raw_Frequency"])
                for _, r in b_edges.iterrows()
            }
            self.assertAlmostEqual(edge_map[("D001", "free speech")][0], 1.0, places=5)
            self.assertEqual(edge_map[("D001", "free speech")][1], 2)
            self.assertAlmostEqual(edge_map[("D002", "digital services act")][0], 1.0, places=5)
            self.assertEqual(edge_map[("D002", "digital services act")][1], 3)

            # Verify raw_frequency, g2, and chi2 metrics work cleanly
            for metric_name in ("raw_frequency", "g2", "chi2"):
                _, m_edges = generate_bipartite_network(
                    occ_df=occ_df,
                    terms_df=terms_df,
                    corpus_df=enriched,
                    primary_col="doc_code",
                    min_term_freq=1,
                    edge_weight_metric=metric_name,
                    target_density_pct=100.0,
                    spatialize=False,
                )
                self.assertEqual(len(m_edges), 2)
                self.assertTrue((m_edges["Weight"] > 0).all())
                if metric_name == "raw_frequency":
                    raw_map = {(r["Source"], r["Target"]): r["Weight"] for _, r in m_edges.iterrows()}
                    self.assertEqual(raw_map[("D001", "free speech")], 2)
                    self.assertEqual(raw_map[("D002", "digital services act")], 3)

            # Verify custom label_col, partition colors, degree sizing, coordinates, and metadata attributes
            nodes_by_id = b_nodes.set_index("Id")
            self.assertEqual(nodes_by_id.loc["D001", "Label"], "US_Gov")
            self.assertEqual(nodes_by_id.loc["D002", "Label"], "EU_Regulator")
            self.assertEqual(nodes_by_id.loc["free speech", "Label"], "free speech")
            self.assertEqual(nodes_by_id.loc["D001", "Color"], "#4F90F3")
            self.assertEqual(nodes_by_id.loc["free speech", "Color"], "#AAAAAA")
            self.assertEqual(int(nodes_by_id.loc["D001", "Degree"]), 1)
            self.assertTrue(pd.notna(nodes_by_id.loc["D001", "x"]))
            self.assertTrue(pd.notna(nodes_by_id.loc["D001", "y"]))
            self.assertEqual(nodes_by_id.loc["D001", "actor_camp"], "US_Gov")
            self.assertEqual(nodes_by_id.loc["D001", "country"], "USA")
            self.assertEqual(nodes_by_id.loc["D002", "actor_camp"], "EU_Regulator")
            self.assertEqual(nodes_by_id.loc["D002", "country"], "EU")
            self.assertTrue(pd.isna(nodes_by_id.loc["free speech", "actor_camp"]))
            self.assertTrue(pd.isna(nodes_by_id.loc["digital services act", "country"]))

            # Verify exported GEXF is directed and contains native labels + viz styling + ipysigma HTML export
            if HAS_NETWORKX:
                from lexiscape.network import export_network_to_html, render_inline_network_html

                gexf_file = Path(tmp) / "test_bipartite.gexf"
                export_network_to_gexf(b_nodes, b_edges, filename=str(gexf_file))
                gexf_xml = gexf_file.read_text(encoding="utf-8")
                self.assertIn('defaultedgetype="directed"', gexf_xml)
                self.assertIn('label="US_Gov"', gexf_xml)
                self.assertIn('<viz:color r="79" g="144" b="243"', gexf_xml)
                self.assertIn('<viz:color r="170" g="170" b="170"', gexf_xml)
                self.assertIn("<viz:size ", gexf_xml)
                self.assertIn("<viz:position ", gexf_xml)

                inline_html = render_inline_network_html(b_nodes, b_edges)
                self.assertIn("<iframe srcdoc=", inline_html.data)
                html_file = Path(tmp) / "test_bipartite.html"
                export_network_to_html(b_nodes, b_edges, filename=str(html_file))
                self.assertTrue(html_file.exists())
                self.assertGreater(html_file.stat().st_size, 1000)

            # Verify target_density_pct auto-prunes to top-NPMI edges and excludes negative NPMI
            occ_dense = pd.DataFrame(
                [
                    {"lexiscape_id": 1, "term": "alpha", "frequency": 10},
                    {"lexiscape_id": 1, "term": "beta", "frequency": 1},
                    {"lexiscape_id": 1, "term": "gamma", "frequency": 1},
                    {"lexiscape_id": 2, "term": "beta", "frequency": 10},
                    {"lexiscape_id": 2, "term": "gamma", "frequency": 5},
                    {"lexiscape_id": 3, "term": "gamma", "frequency": 10},
                    {"lexiscape_id": 3, "term": "alpha", "frequency": 1},
                ]
            )
            terms_dense = pd.DataFrame(
                [
                    {"main form": "alpha", "frequency": 11, "distinct number of documents": 2},
                    {"main form": "beta", "frequency": 11, "distinct number of documents": 2},
                    {"main form": "gamma", "frequency": 16, "distinct number of documents": 3},
                ]
            )
            _, edges_all_pos = generate_bipartite_network(
                occ_df=occ_dense,
                terms_df=terms_dense,
                corpus_df=enriched,
                primary_col="doc_code",
                min_term_freq=1,
                edge_weight_metric="npmi",
                target_density_pct=100.0,
            )
            # Negative-NPMI incidental mentions (e.g. beta/gamma=1 in D001, alpha=1 in D003) are dropped
            self.assertTrue((edges_all_pos["Weight"] > 0).all())
            self.assertLess(len(edges_all_pos), len(occ_dense))

            # Tighter target_density_pct (25% of 3x3 = 2 edges) prunes further to strongest edges
            _, edges_sparse = generate_bipartite_network(
                occ_df=occ_dense,
                terms_df=terms_dense,
                corpus_df=enriched,
                primary_col="doc_code",
                min_term_freq=1,
                edge_weight_metric="npmi",
                target_density_pct=25.0,
            )
            self.assertEqual(len(edges_sparse), 2)
            self.assertGreaterEqual(edges_sparse["Weight"].min(), edges_all_pos["Weight"].min())

            # Verify per-partition independent degree scaling: both partitions span [40.0, 54.0]
            occ_asym = pd.DataFrame(
                [
                    {"lexiscape_id": 1, "term": "alpha", "frequency": 2},
                    {"lexiscape_id": 1, "term": "beta", "frequency": 2},
                    {"lexiscape_id": 1, "term": "gamma", "frequency": 2},
                    {"lexiscape_id": 2, "term": "alpha", "frequency": 2},
                ]
            )
            asym_nodes, _ = generate_bipartite_network(
                occ_df=occ_asym,
                terms_df=terms_dense,
                corpus_df=enriched,
                primary_col="doc_code",
                min_term_freq=1,
                edge_weight_metric="raw_frequency",
                target_density_pct=100.0,
                spatialize=False,
            )
            term_sizes = asym_nodes[asym_nodes["Node_Class"] == "Term"]["Size"]
            doc_sizes = asym_nodes[asym_nodes["Node_Class"] == "Metadata_Category"]["Size"]
            self.assertAlmostEqual(float(term_sizes.min()), 40.0, places=2)
            self.assertAlmostEqual(float(term_sizes.max()), 54.0, places=2)
            self.assertAlmostEqual(float(doc_sizes.min()), 40.0, places=2)
            self.assertAlmostEqual(float(doc_sizes.max()), 54.0, places=2)

            # Also verify grouping by a metadata column directly ('actor_camp')
            b_nodes_cat, b_edges_cat = generate_bipartite_network(
                occ_df=occ_df,
                terms_df=terms_df,
                corpus_df=enriched,
                primary_col="actor_camp",
                min_term_freq=1,
                metadata_attr_cols=["country"],
                edge_weight_metric="npmi",
                target_density_pct=100.0,
            )
            self.assertIn("US_Gov", set(b_nodes_cat["Id"]))
            self.assertIn("EU_Regulator", set(b_nodes_cat["Id"]))
            self.assertEqual(len(b_edges_cat), 2)
            self.assertEqual(b_nodes_cat.set_index("Id").loc["US_Gov", "country"], "USA")

    @unittest.skipUnless(HAS_OPENPYXL, "openpyxl not installed")
    def test_xlsx_formatting_and_mtime_auto_selection(self) -> None:
        import openpyxl

        with TemporaryDirectory() as tmp:
            backend = LocalCsvExcelBackend(projects_root=tmp, export_xlsx=True, source_preference="auto")
            clusters_df = pd.DataFrame(
                [
                    {"Main form": "alpha", "Frequency": 10, "Modularity_L1 (res=0.2)": 0, "Target Canonical Form (Final Merge)": ""},
                    {"Main form": "beta", "Frequency": 5, "Modularity_L1 (res=0.2)": 1, "Target Canonical Form (Final Merge)": ""},
                ]
            )
            backend.export_semantic_clusters(clusters_df, project_name="XlsxTest")
            xlsx_path = Path(tmp) / "XlsxTest" / "LexiScape_XlsxTest.xlsx"
            self.assertTrue(xlsx_path.exists())

            wb = openpyxl.load_workbook(xlsx_path)
            self.assertIn("02_Semantic_Clusters", wb.sheetnames)
            ws = wb["02_Semantic_Clusters"]
            self.assertEqual(ws.freeze_panes, "A2")
            self.assertEqual(ws["A1"].fill.start_color.rgb[-6:], "1C5491")
            # Different modularity groups receive distinct pastel fills (col D = Modularity_L1)
            self.assertNotEqual(ws["D2"].fill.start_color.rgb, ws["D3"].fill.start_color.rgb)

            # Edit inside .xlsx (col B = Target Canonical Form) and verify auto-mode picks up newer .xlsx over .csv
            ws["B3"] = "beta_canonical"
            wb.save(xlsx_path)
            future = time.time() + 2
            os.utime(xlsx_path, (future, future))

            mod_table = backend.load_semantic_clusters_for_network(project_name="XlsxTest")
            self.assertIn("beta_canonical", set(mod_table["join_key"]))

    def test_indexing_and_config_pipeline(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corpus_file = tmp_path / "sample.csv"
            corpus_file.write_text(
                "text;year;group\n"
                "Política pública incentiva energia solar e energia limpa.;2022;G1\n"
                "Políticas públicas aceleram energia solar.;2023;G2\n"
                "Documento sem termos relevantes.;2024;G2\n",
                encoding="utf-8-sig",
            )
            cfg_file = tmp_path / "study.toml"
            cfg_file.write_text(
                f"""
[project]
name = "MiniStudy"
projects_root = "{tmp_path / 'projects'}"

[curation]
csv_delimiter = ";"
export_xlsx = {"true" if HAS_OPENPYXL else "false"}

[parsing]
file_path = "{corpus_file}"

[indexing]
textual_fields = "text"
load_from_curation = true

[network]
network_type = "standard"
export_gexf = true
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_file)
            parsed = run_parse(cfg)
            self.assertEqual(len(parsed), 3)

            # Seed curated 01_Lexical_Curation.csv directly (skipping spaCy model download in unit test)
            curation_df = pd.DataFrame(
                [
                    {
                        "Rank": 1,
                        "Main form": "política pública",
                        "Frequency": 2,
                        "Keep? (y)": "y",
                        "Merge Into (Target)": "",
                        "Forms": "política pública (1)|&|políticas públicas (1)",
                    },
                    {
                        "Rank": 2,
                        "Main form": "energia solar",
                        "Frequency": 2,
                        "Keep? (y)": "y",
                        "Merge Into (Target)": "",
                        "Forms": "energia solar (2)",
                    },
                ]
            )
            curation_df.to_csv(cfg.paths.lexical_curation_csv, sep=";", index=False, encoding="utf-8-sig")

            occ_df, summary_df = run_index(cfg)
            self.assertEqual(len(summary_df), 2)
            self.assertNotIn("__NO_TERM__", set(occ_df["term"]))

            status = project_status(cfg)
            self.assertTrue(status["parsed_corpus"])
            self.assertTrue(status["indexed_corpus"])

            if HAS_NETWORKX:
                nodes_df, edges_df, exported = run_network(cfg)
                self.assertEqual(len(nodes_df), 2)
                self.assertEqual(len(edges_df), 1)
                # Default edge_weight_metric='npmi' gives +1.0 for exclusive co-occurrence, while Raw_Frequency=2
                self.assertAlmostEqual(float(edges_df.iloc[0]["Weight"]), 1.0, places=5)
                self.assertEqual(int(edges_df.iloc[0]["Raw_Frequency"]), 2)
                self.assertTrue(exported["gexf"].exists())

                # Also test bipartite mode (raw_frequency since G1/G2 have identical uniform term counts here)
                cfg.network.network_type = "bipartite"
                cfg.network.primary_col = "group"
                cfg.network.edge_weight_metric = "raw_frequency"
                cfg.network.target_density_pct = 100.0
                b_nodes, b_edges, b_exported = run_network(cfg)
                self.assertIn("Metadata_Category", set(b_nodes["Node_Class"]))
                self.assertTrue(b_exported["gexf"].exists())

    def test_ner_entity_variant_merging_and_corpus_size_heuristic(self) -> None:
        from lexiscape.extraction import (
            _split_oversized_text,
            is_small_corpus_for_ner,
            run_terms_extraction,
        )

        small_df = pd.DataFrame({"lexiscape_id": [1, 2], "text": ["short text", "another short text"]})
        med_small_df = pd.DataFrame({"lexiscape_id": range(1, 58), "text": ["x" * 60_000] * 57})  # ~3.4M chars, 57 docs
        large_count_df = pd.DataFrame({"lexiscape_id": range(1, 601), "text": ["a"] * 600})
        large_chars_df = pd.DataFrame({"lexiscape_id": [1], "text": ["x" * 10_500_000]})
        self.assertTrue(is_small_corpus_for_ner(small_df))
        self.assertTrue(is_small_corpus_for_ner(med_small_df))
        self.assertFalse(is_small_corpus_for_ner(large_count_df))
        self.assertFalse(is_small_corpus_for_ner(large_chars_df))

        # Oversized text chunking never drops content and respects max_chars
        big_text = ("Paragraph one about freedom of expression.\n\n" * 50)
        chunks = _split_oversized_text(big_text, max_chars=400)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c) <= 400 for c in chunks))

        # Verify 'U.S.' and 'United States' merge cleanly when detect_named_entities=True
        # (even with monograms_forbidden=True!), and do NOT merge when detect_named_entities=False
        ner_df = pd.DataFrame(
            [
                {
                    "lexiscape_id": 1,
                    "text": (
                        "The United States enacted new technology rules. "
                        "In the U.S., regulators debated platform accountability. "
                        "The European Union also proposed new digital rules for the E.U. market."
                    ),
                },
                {
                    "lexiscape_id": 2,
                    "text": (
                        "The U.S. government met with officials from the United States Senate. "
                        "Meanwhile, the European Union and E.U. agencies coordinated enforcement."
                    ),
                },
            ]
        )

        res_ner = run_terms_extraction(
            df=ner_df,
            textual_fields="text",
            min_c_value=0.0,
            min_freq=2,
            min_doc_count=1,
            min_topG2=0.0,
            list_length=100,
            language="english",
            monograms_forbidden=True,
            max_length=10,
            linguistic_preprocessing=True,
            grammatical_criterion="extended_noun_phrases",
            ranking_principle="C-value",
            use_default_stoplist=False,
            stoplist_output_path="",
            detect_named_entities=True,
        )
        us_rows = res_ner[res_ner["Main form"] == "united states"]
        self.assertEqual(len(us_rows), 1)
        self.assertIn("u.s.", us_rows.iloc[0]["Forms"].lower())
        self.assertGreaterEqual(int(us_rows.iloc[0]["Frequency"]), 3)

        # Confirm indexing picks up BOTH 'United States' and 'U.S.' under the merged canonical term
        occ_ner, _ = build_advanced_document_term_matrix(
            corpus_df=ner_df,
            terms_df=us_rows,
            textual_fields="text",
            word_boundaries=True,
            case_sensitive=False,
            one_occurrence_per_sentence=True,
            non_overlapping_longest_match=True,
        )
        self.assertEqual(int(occ_ner["frequency"].sum()), 4)

        # With detect_named_entities=False, 'u.s.' is NOT merged into 'united states'
        res_no_ner = run_terms_extraction(
            df=ner_df,
            textual_fields="text",
            min_c_value=0.0,
            min_freq=1,
            min_doc_count=1,
            min_topG2=0.0,
            list_length=100,
            language="english",
            monograms_forbidden=True,
            max_length=10,
            linguistic_preprocessing=True,
            grammatical_criterion="extended_noun_phrases",
            ranking_principle="C-value",
            use_default_stoplist=False,
            stoplist_output_path="",
            detect_named_entities=False,
        )
        us_no_ner = res_no_ner[res_no_ner["Main form"] == "united states"]
        if not us_no_ner.empty:
            self.assertNotIn("u.s.", us_no_ner.iloc[0]["Forms"].lower())

    def test_csv_vs_xlsx_prefers_edited_file_even_if_untouched_file_newer(self) -> None:
        with TemporaryDirectory() as tmp:
            backend = LocalCsvExcelBackend(projects_root=tmp, export_xlsx=True)
            terms = pd.DataFrame(
                [
                    {"Rank": 1, "Main form": "data protection", "Forms": "data protection (10)", "Frequency": 10, "Document_Count": 3, "Max_G2": 12.0, "Score": 8.0},
                    {"Rank": 2, "Main form": "privacy law", "Forms": "privacy law (5)", "Frequency": 5, "Document_Count": 2, "Max_G2": 9.0, "Score": 5.0},
                ]
            )
            backend.export_lexical_curation(terms, project_name="DualTest", export_xlsx=True)
            pdir = Path(tmp) / "DualTest"
            lex_csv = pdir / "01_Lexical_Curation.csv"
            xlsx = pdir / "LexiScape_DualTest.xlsx"

            # User edits ONLY 01_Lexical_Curation.csv (marks 'y'), while .xlsx stays untouched
            # Even if .xlsx is touched afterward so its mtime is newer, CSV MUST be loaded!
            df_csv = pd.read_csv(lex_csv, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
            df_csv["Keep? (y)"] = "y"
            df_csv.to_csv(lex_csv, sep=";", index=False, encoding="utf-8-sig")
            now = time.time()
            os.utime(lex_csv, (now - 10, now - 10))
            os.utime(xlsx, (now + 60, now + 60))

            curated = backend.load_lexical_curation(project_name="DualTest")
            self.assertIsNotNone(curated)
            self.assertEqual(len(curated), 2)

            # Now test Step 4 -> Step 5: user edits ONLY 02_Semantic_Clusters.csv (merges privacy law -> data protection)
            # Even if .xlsx has a newer mtime, CSV semantic merges MUST be loaded!
            clusters = pd.DataFrame(
                [
                    {"Main form": "data protection", "Frequency": 10, "Cluster_L1_Agglom": "00: data protection (n=2)", "Cluster_L2_Louvain": "00: data protection", "Cluster_L3_BERTopic": "00: data protection"},
                    {"Main form": "privacy law", "Frequency": 5, "Cluster_L1_Agglom": "00: data protection (n=2)", "Cluster_L2_Louvain": "00: data protection", "Cluster_L3_BERTopic": "00: data protection"},
                ]
            )
            backend.export_semantic_clusters(clusters, project_name="DualTest", export_xlsx=True)
            cl_csv = pdir / "02_Semantic_Clusters.csv"
            df_cl = pd.read_csv(cl_csv, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
            df_cl.loc[df_cl["Main form"] == "privacy law", "Target Canonical Form (Final Merge)"] = "data protection"
            df_cl.to_csv(cl_csv, sep=";", index=False, encoding="utf-8-sig")
            os.utime(cl_csv, (now - 5, now - 5))
            os.utime(xlsx, (now + 120, now + 120))

            consolidated = backend.load_consolidated_terms(project_name="DualTest")
            self.assertIsNotNone(consolidated)
            self.assertEqual(list(consolidated["Main form"]), ["data protection"])
            self.assertEqual(int(consolidated.iloc[0]["Frequency"]), 15)


if __name__ == "__main__":
    unittest.main()
