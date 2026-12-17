import { readFileSync, statSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  buildTermRecords,
  compareClusterLabels,
  extractSurfaceVariants,
  parseFormsWithCounts,
} from "../curationLogic";
import { buildExcerptsCsv, buildExcerptsMarkdown } from "../exporter";
import { classifyLexiScapeFile, loadProjectFromFiles, sniffDelimiter, type InputFileEntry } from "../fileLoader";
import { CorpusSearchEngine, computeSentenceRanges } from "../matcher";
import { buildNetworkDataset } from "../networkLoader";
import {
  buildShareableBundle,
  isLexiScapeBundle,
  parseGistId,
  unpackBundleToEntries,
} from "../remoteLoader";
import { buildDeepLinkUrl, parseUrlState } from "../urlState";
import type { CorpusDocument } from "../../types/lexiscape";

const SAMPLE_EXPORTS_DIR = path.resolve(__dirname, "../../../../data/LS_exports");

function makeNodeFile(absPath: string, relativePath: string, mtimeOverride?: number): InputFileEntry {
  const buf = readFileSync(absPath);
  const stat = statSync(absPath);
  const blob = new Blob([buf]);
  const fileLike = Object.assign(blob, {
    name: path.basename(absPath),
    lastModified: mtimeOverride ?? stat.mtimeMs,
  }) as unknown as File;
  return { file: fileLike, relativePath };
}

describe("curationLogic", () => {
  it("extracts surface variants identically to LexiScape Python logic", () => {
    const vars = extractSurfaceVariants(
      "u.s. (611)|&|united states (477)|&|united states of america (22)|&|usa (16)",
      "united states"
    );
    expect(vars).toEqual(["united states", "u.s.", "united states of america", "usa"]);
  });

  it("parses forms with counts", () => {
    const parsed = parseFormsWithCounts("eu (1549)|&|european union (157)|&|e.u. (40)", "european union");
    expect(parsed).toEqual([
      { form: "eu", extractedCount: 1549 },
      { form: "european union", extractedCount: 157 },
      { form: "e.u.", extractedCount: 40 },
    ]);
  });

  it("rolls up merged children variants onto target canonical terms without hiding source rows", () => {
    const { terms } = buildTermRecords(
      [
        {
          Rank: "1",
          "Main form": "free speech",
          Frequency: "336",
          "Keep? (y)": "y",
          "Merge Into (Target)": "",
          Forms: "free speech (335)|&|freer speech (1)",
        },
        {
          Rank: "2",
          "Main form": "freedom of speech",
          Frequency: "86",
          "Keep? (y)": "",
          "Merge Into (Target)": "free speech",
          Forms: "freedom of speech (86)",
        },
      ],
      "lexical_curation"
    );

    const fs = terms.find((t) => t.id === "free speech")!;
    expect(fs.keep).toBe(true);
    expect(fs.mergedChildren).toEqual(["freedom of speech"]);
    expect(fs.effectiveVariants).toEqual(["free speech", "freer speech", "freedom of speech"]);
  });

  it("orders cluster labels naturally with Singleton and -1 Outlier last", () => {
    const labels = ["Singleton", "10: Macro", "2: Core", "-1: Outlier", "1: First"];
    labels.sort(compareClusterLabels);
    expect(labels).toEqual(["1: First", "2: Core", "10: Macro", "Singleton", "-1: Outlier"]);
  });
});

describe("CorpusSearchEngine", () => {
  const sampleDocs: CorpusDocument[] = [
    {
      id: "1",
      numericId: 1,
      docCode: "D001",
      title: "Policy Note on Platforms",
      text: "The U.S. government discussed social media platforms and free speech. Rep. Jim Jordan argued that social media companies must protect freedom of speech under the First Amendment.\n\nMeanwhile, the E.U. adopted the Digital Services Act. Política pública matters in the EU.",
      textFields: {},
      metadata: { collection: "Domestic", date: "2024-01-10" },
      wordCount: 42,
    },
    {
      id: "2",
      numericId: 2,
      docCode: "D002",
      title: "European Briefing",
      text: "European Union regulators enforced the Digital Services Act across European platforms. Free speech debates escalated rapidly.",
      textFields: {},
      metadata: { collection: "International", date: "2025-02-14" },
      wordCount: 18,
    },
  ];

  it("matches surface variants with Unicode word boundaries and non-overlapping longest match", () => {
    const engine = new CorpusSearchEngine();
    engine.loadCorpus(sampleDocs, [
      { column: "collection", distinctCount: 2, values: [{ value: "Domestic", docCount: 1 }, { value: "International", docCount: 1 }] },
    ]);

    // Check EU variants do NOT match inside "European"
    const euRes = engine.search({
      targets: [{ id: "european union", label: "european union", variants: ["european union", "eu", "e.u."], groupIndex: 0 }],
      contextMode: "sentence",
      sentenceRadius: 0,
      matchOptions: { wordBoundaries: true, caseSensitive: false, nonOverlappingLongest: true },
      variantFilter: null,
      metadataFilters: {},
      kwicSort: "document",
    });
    expect(euRes.totalHits).toBe(3); // "E.U.", "EU", "European Union" (NOT "European")
    expect(euRes.matchedDocCount).toBe(2);

    // Check Unicode accented variant matching
    const ptRes = engine.search({
      targets: [{ id: "política pública", label: "política pública", variants: ["política pública"], groupIndex: 0 }],
      contextMode: "kwic",
      sentenceRadius: 0,
      matchOptions: { wordBoundaries: true, caseSensitive: false, nonOverlappingLongest: true },
      variantFilter: null,
      metadataFilters: {},
      kwicSort: "document",
    });
    expect(ptRes.totalHits).toBe(1);
    expect(ptRes.hits[0].matchedText).toBe("Política pública");

    // Check non-overlapping longest match ("social media platforms" wins over "social media")
    const smRes = engine.search({
      targets: [
        { id: "social media platforms", label: "social media platforms", variants: ["social media platforms"], groupIndex: 0 },
        { id: "social media", label: "social media", variants: ["social media"], groupIndex: 1 },
      ],
      contextMode: "kwic",
      sentenceRadius: 0,
      matchOptions: { wordBoundaries: true, caseSensitive: false, nonOverlappingLongest: true },
      variantFilter: null,
      metadataFilters: {},
      kwicSort: "document",
    });
    expect(smRes.hits.map((h) => h.termLabel)).toEqual(["social media platforms", "social media"]);
  });

  it("keeps abbreviations like U.S. and Rep. intact during sentence splitting", () => {
    const sents = computeSentenceRanges(sampleDocs[0].text);
    const texts = sents.map(([s, e]) => sampleDocs[0].text.slice(s, e));
    expect(texts[0]).toContain("The U.S. government discussed social media platforms and free speech.");
    expect(texts[1]).toContain("Rep. Jim Jordan argued");
  });

  it("supports co-occurrence search across sentence, paragraph, and document scopes", () => {
    const engine = new CorpusSearchEngine();
    engine.loadCorpus(sampleDocs, []);

    const sentCooc = engine.search({
      targets: [
        { id: "free speech", label: "free speech", variants: ["free speech"], groupIndex: 0 },
        { id: "dsa", label: "digital services act", variants: ["digital services act"], groupIndex: 1 },
      ],
      contextMode: "sentence",
      sentenceRadius: 0,
      matchOptions: { wordBoundaries: true, caseSensitive: false, nonOverlappingLongest: true },
      variantFilter: null,
      metadataFilters: {},
      requireCooccurrence: true,
      cooccurrenceScope: "sentence",
      kwicSort: "document",
    });
    expect(sentCooc.totalHits).toBe(0); // They are in adjacent sentences in D002

    const paraCooc = engine.search({
      targets: [
        { id: "free speech", label: "free speech", variants: ["free speech"], groupIndex: 0 },
        { id: "dsa", label: "digital services act", variants: ["digital services act"], groupIndex: 1 },
      ],
      contextMode: "paragraph",
      sentenceRadius: 0,
      matchOptions: { wordBoundaries: true, caseSensitive: false, nonOverlappingLongest: true },
      variantFilter: null,
      metadataFilters: {},
      requireCooccurrence: true,
      cooccurrenceScope: "paragraph",
      kwicSort: "document",
    });
    expect(paraCooc.totalHits).toBe(1);
    expect(paraCooc.hits[0].docId).toBe("2");
    expect(paraCooc.hits[0].spans.length).toBe(2);
  });

  it("exports clean Markdown and semicolon CSV with UTF-8 BOM", () => {
    const engine = new CorpusSearchEngine();
    engine.loadCorpus(sampleDocs, []);
    const res = engine.search({
      targets: [{ id: "free speech", label: "free speech", variants: ["free speech"], groupIndex: 0 }],
      contextMode: "sentence",
      sentenceRadius: 0,
      matchOptions: { wordBoundaries: true, caseSensitive: false, nonOverlappingLongest: true },
      variantFilter: null,
      metadataFilters: {},
      kwicSort: "document",
    });

    const md = buildExcerptsMarkdown(res.hits, sampleDocs, "free speech");
    expect(md).toContain("**free speech**");
    expect(md).toContain("[D001]");

    const csv = buildExcerptsCsv(res.hits, sampleDocs, ["collection", "date"]);
    expect(csv.startsWith("\ufeff")).toBe(true);
    expect(csv).toContain("doc_code;title;term;matched_variant");
  });
});

describe("End-to-end loading on real data/LS_exports/", () => {
  it("loads CSV, TSV, and XLSX exports and matches real extracted terms accurately", async () => {
    const entries: InputFileEntry[] = [
      makeNodeFile(
        path.join(SAMPLE_EXPORTS_DIR, "checkpoints/data_parsed_corpus_output.csv"),
        "LS_exports/checkpoints/data_parsed_corpus_output.csv"
      ),
      makeNodeFile(
        path.join(SAMPLE_EXPORTS_DIR, "checkpoints/data_extracted_terms_output.tsv"),
        "LS_exports/checkpoints/data_extracted_terms_output.tsv"
      ),
      makeNodeFile(
        path.join(SAMPLE_EXPORTS_DIR, "01_Lexical_Curation.csv"),
        "LS_exports/01_Lexical_Curation.csv",
        1000
      ),
      makeNodeFile(
        path.join(SAMPLE_EXPORTS_DIR, "LexiScape_data.xlsx"),
        "LS_exports/LexiScape_data.xlsx",
        2000 // newer -> should win under "auto"
      ),
    ];

    expect(classifyLexiScapeFile("01_Lexical_Curation.csv")).toBe("lexical_curation_csv");
    expect(classifyLexiScapeFile("LexiScape_data.xlsx")).toBe("curation_xlsx");
    expect(sniffDelimiter("Rank;Main form;Frequency\n1;eu;100")).toBe(";");

    const dsAuto = await loadProjectFromFiles(entries, "auto");
    expect(dsAuto.documents.length).toBe(57);
    expect(dsAuto.terms.length).toBe(1000);
    expect(dsAuto.sourceInfo.lexicalSource).toBe("xlsx");
    expect(dsAuto.sourceInfo.hasBothLexical).toBe(true);
    expect(dsAuto.facetColumns.map((f) => f.column)).toContain("collection");

    const dsCsv = await loadProjectFromFiles(entries, "csv");
    expect(dsCsv.sourceInfo.lexicalSource).toBe("csv");
    expect(dsCsv.terms.length).toBe(1000);

    // Search top extracted term (`united states` with 4 surface variants) across all 57 real docs
    const engine = new CorpusSearchEngine();
    const idxStats = engine.loadCorpus(dsAuto.documents, dsAuto.facetColumns);
    expect(idxStats.docCount).toBe(57);

    const usTerm = dsAuto.terms.find((t) => t.id === "united states")!;
    expect(usTerm.effectiveVariants).toContain("u.s.");
    expect(usTerm.effectiveVariants).toContain("usa");

    const res = engine.search({
      targets: [{ id: usTerm.id, label: usTerm.mainForm, variants: usTerm.effectiveVariants, groupIndex: 0 }],
      contextMode: "kwic",
      sentenceRadius: 1,
      matchOptions: { wordBoundaries: true, caseSensitive: false, nonOverlappingLongest: true },
      variantFilter: null,
      metadataFilters: {},
      kwicSort: "document",
    });

    expect(res.totalHits).toBeGreaterThan(1000);
    expect(res.matchedDocCount).toBeGreaterThanOrEqual(40);
    expect(res.variantStats.length).toBeGreaterThanOrEqual(3);
  });
});

describe("networkLoader & Graph close-reading bridge", () => {
  const docs: CorpusDocument[] = [
    {
      id: "1",
      numericId: 1,
      docCode: "D001",
      title: "US Policy Memo",
      text: "The U.S. government discussed free speech on social media.",
      textFields: {},
      metadata: { collection: "Domestic", date: "2024-01-01" },
      wordCount: 9,
    },
    {
      id: "2",
      numericId: 2,
      docCode: "D002",
      title: "EU Digital Briefing",
      text: "The European Union enforced the Digital Services Act and debated free speech.",
      textFields: {},
      metadata: { collection: "International", date: "2024-06-01" },
      wordCount: 12,
    },
    {
      id: "3",
      numericId: 3,
      docCode: "D003",
      title: "Domestic Follow-up",
      text: "Free speech debates continued in Congress.",
      textFields: {},
      metadata: { collection: "Domestic", date: "2025-01-01" },
      wordCount: 6,
    },
  ];

  it("maps 1-to-1 doc_code bipartite nodes and filters term excerpts to a connected document", () => {
    const net = buildNetworkDataset({
      id: "study_bipartite",
      nodesFileName: "study_gephi_bipartite_nodes.csv",
      edgesFileName: "study_gephi_bipartite_edges.csv",
      nodeRows: [
        { Id: "free speech", Label: "free speech", Node_Class: "Term", Frequency: "3", Document_Count: "3", Degree: "2", Size: "20", Color: "#AAAAAA", x: "10", y: "20" },
        { Id: "D001", Label: "US Policy Memo", Node_Class: "Metadata_Category", Frequency: "", Document_Count: "", Degree: "1", Size: "24", Color: "#4F90F3", x: "-10", y: "5", collection: "Domestic" },
        { Id: "D002", Label: "EU Digital Briefing", Node_Class: "Metadata_Category", Frequency: "", Document_Count: "", Degree: "1", Size: "24", Color: "#4F90F3", x: "30", y: "-15", collection: "International" },
      ],
      edgeRows: [
        { Source: "D001", Target: "free speech", Weight: "0.72", Raw_Frequency: "1", Type: "directed" },
        { Source: "D002", Target: "free speech", Weight: "0.65", Raw_Frequency: "1", Type: "directed" },
      ],
      documents: docs,
      metadataColumns: ["collection", "date"],
    });

    expect(net.kind).toBe("bipartite");
    expect(net.inferredPrimaryCol).toBe("doc_code");
    expect(net.entityDocIndices["D001"]).toEqual([0]);
    expect(net.entityDocIndices["D002"]).toEqual([1]);

    // Filter "free speech" excerpts specifically to D002 via allowedDocIndices
    const engine = new CorpusSearchEngine();
    engine.loadCorpus(docs, []);
    const res = engine.search({
      targets: [{ id: "free speech", label: "free speech", variants: ["free speech"], groupIndex: 0 }],
      contextMode: "sentence",
      sentenceRadius: 0,
      matchOptions: { wordBoundaries: true, caseSensitive: false, nonOverlappingLongest: true },
      variantFilter: null,
      metadataFilters: {},
      allowedDocIndices: net.entityDocIndices["D002"],
      kwicSort: "document",
    });
    expect(res.totalHits).toBe(1);
    expect(res.hits[0].docId).toBe("2");
  });

  it("maps aggregated metadata-partition nodes (including meta:: prefix) to all matching documents", () => {
    const net = buildNetworkDataset({
      id: "study_collection_bipartite",
      nodesFileName: "study_gephi_bipartite_nodes.csv",
      edgesFileName: "study_gephi_bipartite_edges.csv",
      nodeRows: [
        { Id: "free speech", Label: "free speech", Node_Class: "Term", Degree: "2", Size: "20", Color: "#AAAAAA", x: "0", y: "0" },
        { Id: "meta::Domestic", Label: "Domestic", Node_Class: "Metadata_Category", Degree: "1", Size: "30", Color: "#4F90F3", x: "50", y: "0" },
        { Id: "International", Label: "International", Node_Class: "Metadata_Category", Degree: "1", Size: "22", Color: "#4F90F3", x: "-50", y: "0" },
      ],
      edgeRows: [
        { Source: "meta::Domestic", Target: "free speech", Weight: "0.8", Raw_Frequency: "2", Type: "directed" },
        { Source: "International", Target: "free speech", Weight: "0.5", Raw_Frequency: "1", Type: "directed" },
      ],
      documents: docs,
      metadataColumns: ["collection", "date"],
    });

    expect(net.inferredPrimaryCol).toBe("collection");
    expect(net.entityDocIndices["meta::Domestic"]).toEqual([0, 2]);
    expect(net.entityDocIndices["International"]).toEqual([1]);
  });
});

describe("Phase 3: remote Gist/URL helpers, bundles & deep-link URL state", () => {
  it("parses GitHub Gist IDs from raw IDs and full URLs", () => {
    expect(parseGistId("a1b2c3d4e5f60718293a")).toBe("a1b2c3d4e5f60718293a");
    expect(parseGistId("https://gist.github.com/researcher/a1b2c3d4e5f60718293a")).toBe("a1b2c3d4e5f60718293a");
    expect(parseGistId("https://example.org/study.json.gz")).toBeNull();
  });

  it("round-trips a shareable LexiScape bundle back into loadProjectFromFiles", async () => {
    const entries: InputFileEntry[] = [
      makeNodeFile(
        path.join(SAMPLE_EXPORTS_DIR, "checkpoints/data_parsed_corpus_output.csv"),
        "LS_exports/checkpoints/data_parsed_corpus_output.csv"
      ),
      makeNodeFile(
        path.join(SAMPLE_EXPORTS_DIR, "01_Lexical_Curation.csv"),
        "LS_exports/01_Lexical_Curation.csv"
      ),
    ];

    const bundle = await buildShareableBundle(entries, "SampleStudy");
    expect(isLexiScapeBundle(bundle)).toBe(true);
    expect(bundle.files.length).toBe(2);

    const unpacked = unpackBundleToEntries(bundle);
    const reloaded = await loadProjectFromFiles(unpacked, "auto");
    expect(reloaded.documents.length).toBe(57);
    expect(reloaded.terms.length).toBe(1000);
  });

  it("round-trips deep-link URLs for Single Term, Compare Co-occurrence, and Graph modes", () => {
    const graphUrl = buildDeepLinkUrl("https://site.org/close-reader/", {
      gist: "a1b2c3d4e5f6",
      mode: "graph",
      net: "study_bipartite",
      node: "D001",
      edge: "free speech",
      ctx: "sentence",
      rad: 2,
    });
    const parsedGraph = parseUrlState(new URL(graphUrl).search);
    expect(parsedGraph).toEqual({
      gist: "a1b2c3d4e5f6",
      mode: "graph",
      net: "study_bipartite",
      node: "D001",
      edge: "free speech",
      ctx: "sentence",
      rad: 2,
    });

    const coocUrl = buildDeepLinkUrl("https://site.org/close-reader/", {
      url: "https://host.org/bundle.json.gz",
      mode: "compare",
      term: "free speech",
      termB: "hate speech",
      co: true,
      scope: "paragraph",
    });
    const parsedCooc = parseUrlState(new URL(coocUrl).search);
    expect(parsedCooc.url).toBe("https://host.org/bundle.json.gz");
    expect(parsedCooc.mode).toBe("compare");
    expect(parsedCooc.term).toBe("free speech");
    expect(parsedCooc.termB).toBe("hate speech");
    expect(parsedCooc.co).toBe(true);
    expect(parsedCooc.scope).toBe("paragraph");
  });
});
