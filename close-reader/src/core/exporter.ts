import type { CorpusDocument, ExcerptHit } from "../types/lexiscape";

export function formatCitation(doc: CorpusDocument): string {
  const parts: string[] = [];
  if (doc.docCode) parts.push(`[${doc.docCode}]`);
  if (doc.title && doc.title !== doc.docCode) parts.push(doc.title);

  const date = doc.metadata["date"] || doc.metadata["year"] || "";
  const extra = doc.metadata["collection"] || doc.metadata["source class"] || doc.metadata["author"] || "";
  const metaBits = [date, extra].filter(Boolean);
  if (metaBits.length > 0) {
    parts.push(`(${metaBits.join(" · ")})`);
  }
  return parts.join(" ");
}

export function formatExcerptForClipboard(hit: ExcerptHit, doc: CorpusDocument): string {
  const cleanText = hit.excerptText.replace(/\s+/g, " ").trim();
  return `"${cleanText}"\n— ${formatCitation(doc)}`;
}

function escapeCsvCell(val: string): string {
  const s = String(val ?? "");
  if (s.includes(";") || s.includes('"') || s.includes("\n") || s.includes("\r")) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function buildExcerptsMarkdown(
  hits: ExcerptHit[],
  docs: CorpusDocument[],
  heading: string
): string {
  const lines: string[] = [];
  lines.push(`# LexiScape Close Reader — ${heading}`);
  lines.push("");
  lines.push(`- **Exported excerpts**: ${hits.length}`);
  lines.push(`- **Exported at**: ${new Date().toISOString()}`);
  lines.push("");
  lines.push("---");
  lines.push("");

  for (let i = 0; i < hits.length; i++) {
    const hit = hits[i];
    const doc = docs[hit.docIndex];
    const citation = doc ? formatCitation(doc) : `Doc #${hit.docId}`;
    // Bold every highlight span inside the excerpt
    let rendered = "";
    let cursor = 0;
    const sorted = [...hit.spans].sort((a, b) => a.start - b.start);
    for (const sp of sorted) {
      if (sp.start < cursor) continue;
      rendered += hit.excerptText.slice(cursor, sp.start);
      rendered += `**${hit.excerptText.slice(sp.start, sp.end)}**`;
      cursor = sp.end;
    }
    rendered += hit.excerptText.slice(cursor);

    lines.push(`### ${i + 1}. ${citation}`);
    lines.push(`*Term:* \`${hit.termLabel}\` · *Matched form:* \`${hit.matchedVariant}\``);
    lines.push("");
    lines.push(`> ${rendered.replace(/\r?\n/g, "\n> ")}`);
    lines.push("");
  }

  return lines.join("\n");
}

export function buildExcerptsCsv(
  hits: ExcerptHit[],
  docs: CorpusDocument[],
  metadataColumns: string[]
): string {
  const pickMeta = metadataColumns.slice(0, 6);
  const headers = [
    "doc_code",
    "title",
    "term",
    "matched_variant",
    "left_context",
    "match",
    "right_context",
    "excerpt",
    ...pickMeta,
  ];
  const rows: string[] = [headers.map(escapeCsvCell).join(";")];

  for (const hit of hits) {
    const doc = docs[hit.docIndex];
    const base = [
      doc?.docCode || hit.docId,
      doc?.title || "",
      hit.termLabel,
      hit.matchedVariant,
      hit.kwicLeft,
      hit.matchedText,
      hit.kwicRight,
      hit.excerptText.replace(/\s+/g, " ").trim(),
      ...pickMeta.map((c) => doc?.metadata[c] || ""),
    ];
    rows.push(base.map(escapeCsvCell).join(";"));
  }

  // UTF-8 BOM + semicolon delimiter to match LexiScape's Excel-ready CSV convention
  return "\ufeff" + rows.join("\r\n");
}

export function triggerDownload(content: string, filename: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
