import type {
  CorpusDocument,
  DocumentHighlightsRequest,
  DocumentHighlightsResponse,
  FacetColumn,
  SearchRequest,
  SearchResponse,
} from "../types/lexiscape";

interface PendingCall {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
}

export class SearchWorkerClient {
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<number, PendingCall>();

  constructor() {
    this.worker = new Worker(new URL("./searchWorker.ts", import.meta.url), {
      type: "module",
    });
    this.worker.onmessage = (event: MessageEvent<{ id: number; ok: boolean; payload?: unknown; error?: string }>) => {
      const { id, ok, payload, error } = event.data;
      const call = this.pending.get(id);
      if (!call) return;
      this.pending.delete(id);
      if (ok) {
        call.resolve(payload);
      } else {
        call.reject(new Error(error || "Search worker error"));
      }
    };
    this.worker.onerror = (err) => {
      for (const call of this.pending.values()) {
        call.reject(new Error(err.message || "Search worker crashed"));
      }
      this.pending.clear();
    };
  }

  private call<T>(message: Record<string, unknown>): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
      this.worker.postMessage({ ...message, id });
    });
  }

  public loadCorpus(
    docs: CorpusDocument[],
    facetColumns: FacetColumn[]
  ): Promise<{ docCount: number; vocabSize: number; indexMs: number }> {
    return this.call({ type: "load", docs, facetColumns });
  }

  public search(request: SearchRequest): Promise<SearchResponse> {
    return this.call({ type: "search", request });
  }

  public getDocumentHighlights(request: DocumentHighlightsRequest): Promise<DocumentHighlightsResponse> {
    return this.call({ type: "docHighlights", request });
  }

  public dispose(): void {
    this.worker.terminate();
    this.pending.clear();
  }
}
