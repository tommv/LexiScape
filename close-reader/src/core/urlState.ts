import type { ContextMode, CooccurrenceScope, ReaderMode, TermStage } from "../types/lexiscape";

export interface DeepLinkState {
  gist?: string;
  url?: string;
  mode?: ReaderMode;
  stage?: TermStage;
  term?: string;
  termB?: string;
  clusterCol?: string;
  cluster?: string;
  q?: string;
  ctx?: ContextMode;
  rad?: number;
  variant?: string;
  co?: boolean;
  scope?: CooccurrenceScope;
  net?: string;
  node?: string;
  edge?: string;
}

const VALID_MODES = new Set<ReaderMode>(["single", "compare", "cluster", "graph", "free"]);
const VALID_STAGES = new Set<TermStage>(["extracted", "lexical_curation", "semantic_clusters", "indexed"]);
const VALID_CTX = new Set<ContextMode>(["kwic", "sentence", "paragraph"]);
const VALID_SCOPES = new Set<CooccurrenceScope>(["sentence", "paragraph", "document"]);

/**
 * Parses deep-link query parameters from `window.location.search`.
 */
export function parseUrlState(search: string): DeepLinkState {
  const params = new URLSearchParams(search);
  const out: DeepLinkState = {};

  const gist = params.get("gist")?.trim();
  const url = params.get("url")?.trim();
  if (gist) out.gist = gist;
  if (url) out.url = url;

  const mode = params.get("mode")?.trim() as ReaderMode | undefined;
  if (mode && VALID_MODES.has(mode)) out.mode = mode;

  const stage = params.get("stage")?.trim() as TermStage | undefined;
  if (stage && VALID_STAGES.has(stage)) out.stage = stage;

  const term = params.get("term")?.trim();
  if (term) out.term = term;

  const termB = params.get("termB")?.trim();
  if (termB) out.termB = termB;

  const clusterCol = params.get("clusterCol")?.trim();
  if (clusterCol) out.clusterCol = clusterCol;

  const cluster = params.get("cluster")?.trim();
  if (cluster) out.cluster = cluster;

  const q = params.get("q")?.trim();
  if (q) out.q = q;

  const ctx = params.get("ctx")?.trim() as ContextMode | undefined;
  if (ctx && VALID_CTX.has(ctx)) out.ctx = ctx;

  const radStr = params.get("rad");
  if (radStr !== null && radStr.trim() !== "") {
    const r = Number.parseInt(radStr, 10);
    if (Number.isFinite(r) && r >= 0 && r <= 3) out.rad = r;
  }

  const variant = params.get("variant")?.trim();
  if (variant) out.variant = variant;

  if (params.get("co") === "1" || params.get("co") === "true") {
    out.co = true;
  }

  const scope = params.get("scope")?.trim() as CooccurrenceScope | undefined;
  if (scope && VALID_SCOPES.has(scope)) out.scope = scope;

  const net = params.get("net")?.trim();
  if (net) out.net = net;

  const node = params.get("node")?.trim();
  if (node) out.node = node;

  const edge = params.get("edge")?.trim();
  if (edge) out.edge = edge;

  return out;
}

/**
 * Serializes active Close Reader state into a clean shareable deep-link URL.
 */
export function buildDeepLinkUrl(baseHref: string, state: DeepLinkState): string {
  const base = new URL(baseHref);
  const params = new URLSearchParams();

  if (state.gist) params.set("gist", state.gist);
  else if (state.url) params.set("url", state.url);

  if (state.mode) params.set("mode", state.mode);
  if (state.stage && state.mode !== "free" && state.mode !== "graph") {
    params.set("stage", state.stage);
  }

  if (state.mode === "single" && state.term) {
    params.set("term", state.term);
  } else if (state.mode === "compare") {
    if (state.term) params.set("term", state.term);
    if (state.termB) params.set("termB", state.termB);
    if (state.co) params.set("co", "1");
    if (state.co && state.scope) params.set("scope", state.scope);
  } else if (state.mode === "cluster") {
    if (state.clusterCol) params.set("clusterCol", state.clusterCol);
    if (state.cluster) params.set("cluster", state.cluster);
  } else if (state.mode === "free" && state.q) {
    params.set("q", state.q);
  } else if (state.mode === "graph") {
    if (state.net) params.set("net", state.net);
    if (state.node) params.set("node", state.node);
    if (state.edge) params.set("edge", state.edge);
  }

  if (state.ctx && state.ctx !== "kwic") params.set("ctx", state.ctx);
  if (state.ctx === "sentence" && state.rad !== undefined && state.rad !== 1) {
    params.set("rad", String(state.rad));
  }
  if (state.variant) params.set("variant", state.variant);

  base.search = params.toString();
  return base.toString();
}
