import { CorpusSearchEngine } from "../core/matcher";
import type {
  CorpusDocument,
  DocumentHighlightsRequest,
  DocumentHighlightsResponse,
  FacetColumn,
  SearchRequest,
  SearchResponse,
} from "../types/lexiscape";

type WorkerInbound =
  | { id: number; type: "load"; docs: CorpusDocument[]; facetColumns: FacetColumn[] }
  | { id: number; type: "search"; request: SearchRequest }
  | { id: number; type: "docHighlights"; request: DocumentHighlightsRequest };

type WorkerOutbound =
  | { id: number; ok: true; payload: unknown }
  | { id: number; ok: false; error: string };

const engine = new CorpusSearchEngine();

self.onmessage = (event: MessageEvent<WorkerInbound>) => {
  const msg = event.data;
  try {
    if (msg.type === "load") {
      const stats = engine.loadCorpus(msg.docs, msg.facetColumns);
      const reply: WorkerOutbound = { id: msg.id, ok: true, payload: stats };
      self.postMessage(reply);
    } else if (msg.type === "search") {
      const res: SearchResponse = engine.search(msg.request);
      const reply: WorkerOutbound = { id: msg.id, ok: true, payload: res };
      self.postMessage(reply);
    } else if (msg.type === "docHighlights") {
      const res: DocumentHighlightsResponse = engine.getDocumentHighlights(msg.request);
      const reply: WorkerOutbound = { id: msg.id, ok: true, payload: res };
      self.postMessage(reply);
    }
  } catch (err) {
    const reply: WorkerOutbound = {
      id: msg.id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(reply);
  }
};
