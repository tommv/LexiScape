"""Block 2.5 Engine: 3-Tier Semantic Clustering (Agglomerative -> Louvain -> BERTopic).

Computes three complementary semantic clustering levels on the same L2-normalized
multilingual term embeddings, each with combined zero-padded ID + human-readable labels:
  - Level 1 (Fine / Strict Synonyms): Agglomerative Cosine Hierarchy
  - Level 2 (Intermediate / Meso-Clusters): Cosine-KNN + NetworkX Louvain
  - Level 3 (Coarse / Macro-Topics): Tuned BERTopic (UMAP + HDBSCAN)
"""

import hashlib
import os

import numpy as np
import pandas as pd

from lexiscape.curation.logic import sort_clusters_for_curation


SINGLETON_LABEL = "Singleton"
OUTLIER_LABEL = "-1: Outlier"

_EMBEDDING_MODEL_CACHE = {}
_EMBEDDING_MATRIX_CACHE = {}


def _compute_texts_digest(model_name, texts):
    h = hashlib.sha256()
    h.update(str(model_name).encode("utf-8"))
    h.update(b"\0")
    for t in texts:
        h.update(str(t).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _get_or_compute_embeddings(texts, model_name, embeddings_path):
    """
    Returns L2-normalized embeddings for `texts`, reusing:
      1. In-memory cache (instant <1ms on slider tweaks)
      2. Compressed .npz disk cache inside `embeddings_path` (~5ms across restarts)
      3. Cached SentenceTransformer model (never reloads 2.2GB weights twice in one session)
    """
    digest = _compute_texts_digest(model_name, texts)
    mem_key = (model_name, digest)
    if mem_key in _EMBEDDING_MATRIX_CACHE:
        print(f"⚡ Reusing cached embeddings for {len(texts)} terms (instant re-clustering).", flush=True)
        return _EMBEDDING_MATRIX_CACHE[mem_key]

    cache_file = os.path.join(str(embeddings_path), f"emb_{digest[:16]}.npz")
    if os.path.exists(cache_file):
        try:
            data = np.load(cache_file)
            X_cached = np.asarray(data["embeddings"], dtype=np.float32)
            if X_cached.shape[0] == len(texts):
                _EMBEDDING_MATRIX_CACHE[mem_key] = X_cached
                print(f"⚡ Loaded cached embeddings from '{cache_file}' ({len(texts)} terms).", flush=True)
                return X_cached
        except Exception:
            pass

    if model_name in _EMBEDDING_MODEL_CACHE:
        embedding_model = _EMBEDDING_MODEL_CACHE[model_name]
        print(f"⚡ Reusing loaded embedding model '{model_name}'...", flush=True)
    else:
        import torch
        from sentence_transformers import SentenceTransformer

        has_cuda = bool(torch.cuda.is_available())
        has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        use_cpu = not (has_cuda or has_mps)

        print(f"🧠 Loading embedding model '{model_name}' (cached for subsequent slider runs)...", flush=True)
        if use_cpu:
            # Load in float32 on CPU: avoids slow emulated float16 matmuls and eliminates the float16-on-CPU warning
            try:
                embedding_model = SentenceTransformer(model_name, model_kwargs={"dtype": torch.float32})
            except TypeError:
                try:
                    embedding_model = SentenceTransformer(model_name, model_kwargs={"torch_dtype": torch.float32})
                except TypeError:
                    embedding_model = SentenceTransformer(model_name)
        else:
            embedding_model = SentenceTransformer(model_name)
        _EMBEDDING_MODEL_CACHE[model_name] = embedding_model

    if "e5" in model_name.lower() and "instruct" in model_name.lower():
        texts_to_encode = [
            f"Instruct: Identify semantically equivalent terms and domain synonyms\nQuery: {t}"
            for t in texts
        ]
    else:
        texts_to_encode = list(texts)

    device_str = str(getattr(embedding_model, "device", "cpu"))
    is_gpu = any(tag in device_str.lower() for tag in ("cuda", "mps"))
    if is_gpu:
        print(f"📦 Encoding {len(texts)} terms on GPU ({device_str})...", flush=True)
        X = np.asarray(
            embedding_model.encode(
                texts_to_encode,
                normalize_embeddings=True,
                batch_size=64,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
    else:
        colab_tip = (
            " (Tip: in Colab, Runtime → Change runtime type → T4 GPU makes this ~20× faster; "
            "results are cached so slider tweaks take <1s.)"
            if globals().get("LEXISCAPE_RUNTIME") == "colab"
            else " (cached after first run so slider tweaks take <1s.)"
        )
        print(f"📦 Encoding {len(texts)} terms on CPU{colab_tip}", flush=True)
        # Sort by character length so mini-batches minimize transformer padding waste on CPU,
        # and encode in small cache-friendly chunks with live flushed progress output.
        n_total = len(texts_to_encode)
        order = sorted(range(n_total), key=lambda i: len(texts_to_encode[i]))
        sorted_texts = [texts_to_encode[i] for i in order]
        chunk_size = 32
        encoded_parts = []
        for start in range(0, n_total, chunk_size):
            end = min(n_total, start + chunk_size)
            part = embedding_model.encode(
                sorted_texts[start:end],
                normalize_embeddings=True,
                batch_size=16,
                show_progress_bar=False,
            )
            encoded_parts.append(np.asarray(part, dtype=np.float32))
            if n_total > chunk_size and (end == n_total or (end % 64 == 0)):
                print(f"   ↳ Encoded {end}/{n_total} terms...", flush=True)
        X_sorted = np.vstack(encoded_parts) if encoded_parts else np.empty((0, 0), dtype=np.float32)
        X = np.empty_like(X_sorted)
        for sorted_pos, orig_idx in enumerate(order):
            X[orig_idx] = X_sorted[sorted_pos]

    _EMBEDDING_MATRIX_CACHE[mem_key] = X
    try:
        os.makedirs(str(embeddings_path), exist_ok=True)
        np.savez_compressed(cache_file, embeddings=X)
    except Exception:
        pass
    return X


def _l2_normalize_rows(X):
    """Safely L2-normalizes a 2D embedding matrix row-wise."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return X / norms


def _label_synonym_cluster(member_indices, texts, freqs, X_norm, cluster_id):
    """
    Level 1 labeler: dominant observed term by Frequency (tie-broken by centroid proximity),
    formatted as '00: dominant term (n=3)'.
    """
    centroid = X_norm[member_indices].mean(axis=0)
    c_norm = np.linalg.norm(centroid)
    if c_norm > 1e-12:
        centroid = centroid / c_norm

    def rank_key(idx):
        sim = float(np.dot(X_norm[idx], centroid))
        return (float(freqs[idx]), sim, -idx)

    best_idx = max(member_indices, key=rank_key)
    return f"{cluster_id:02d}: {texts[best_idx]} (n={len(member_indices)})"


def _label_diverse_cluster(
    member_indices,
    texts,
    freqs,
    X_norm,
    cluster_id,
    max_terms=3,
    mmr_lambda=0.65,
):
    """
    Level 2 & Level 3 labeler: selects up to `max_terms` salient & diverse phrases
    using centroid cosine centrality * log(1 + Frequency) with Maximal Marginal Relevance (MMR),
    formatted as '00: term a | term b | term c'.
    """
    centroid = X_norm[member_indices].mean(axis=0)
    c_norm = np.linalg.norm(centroid)
    if c_norm > 1e-12:
        centroid = centroid / c_norm

    # Base relevance score combines semantic centrality and log-scaled corpus frequency
    raw_scores = {}
    for idx in member_indices:
        cos_sim = max(0.0, float(np.dot(X_norm[idx], centroid)))
        prominence = float(np.log1p(max(1.0, float(freqs[idx]))))
        raw_scores[idx] = cos_sim * prominence

    max_score = max(raw_scores.values()) if raw_scores else 1.0
    max_score = max_score if max_score > 1e-12 else 1.0
    rel = {idx: score / max_score for idx, score in raw_scores.items()}

    selected = []
    selected_lower = set()
    remaining = list(member_indices)

    while remaining and len(selected) < max_terms:
        if not selected:
            best_idx = max(remaining, key=lambda idx: (rel[idx], float(freqs[idx]), -idx))
        else:
            sel_mat = X_norm[selected]

            def mmr_score(idx):
                max_sim = float(np.max(sel_mat @ X_norm[idx]))
                return (mmr_lambda * rel[idx] - (1.0 - mmr_lambda) * max_sim, rel[idx], -idx)

            best_idx = max(remaining, key=mmr_score)

        remaining.remove(best_idx)
        term_str = str(texts[best_idx]).strip()
        if term_str.lower() not in selected_lower:
            selected.append(best_idx)
            selected_lower.add(term_str.lower())

    label_body = " | ".join(str(texts[i]).strip() for i in selected)
    return f"{cluster_id:02d}: {label_body}"


def _build_l1_agglomerative_labels(texts, freqs, X_norm, min_cosine_sim=0.92, linkage="complete"):
    """Level 1 (Fine): Agglomerative Hierarchical Clustering on exact cosine distance."""
    n = len(texts)
    if n <= 1:
        return [SINGLETON_LABEL] * n, 0

    from sklearn.cluster import AgglomerativeClustering

    dist_threshold = max(0.0, min(1.0, 1.0 - float(min_cosine_sim)))
    model = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage=linkage,
        distance_threshold=dist_threshold,
    )
    raw_labels = model.fit_predict(X_norm)

    groups = {}
    for idx, grp in enumerate(raw_labels):
        groups.setdefault(int(grp), []).append(idx)

    multi_groups = [members for members in groups.values() if len(members) >= 2]
    multi_groups.sort(key=lambda m: (-len(m), -sum(freqs[i] for i in m), min(m)))

    labels = [SINGLETON_LABEL] * n
    for cid, members in enumerate(multi_groups):
        lbl = _label_synonym_cluster(members, texts, freqs, X_norm, cid)
        for idx in members:
            labels[idx] = lbl

    return labels, len(multi_groups)


def _build_l2_louvain_labels(
    texts,
    freqs,
    X_norm,
    umap_n_neighbors=5,
    min_cosine_sim=0.85,
    resolution=1.0,
    max_label_terms=3,
):
    """Level 2 (Intermediate): Cosine-KNN graph + NetworkX Louvain communities."""
    import networkx as nx
    from sklearn.neighbors import NearestNeighbors

    n = len(texts)
    if n <= 1:
        return [SINGLETON_LABEL] * n, 0, 0

    actual_neighbors = min(int(umap_n_neighbors), n - 1)
    nn = NearestNeighbors(n_neighbors=actual_neighbors + 1, metric="cosine")
    nn.fit(X_norm)
    distances, indices = nn.kneighbors(X_norm)

    G = nx.Graph()
    for i in range(n):
        G.add_node(i, term=texts[i])

    for i in range(len(indices)):
        for j in range(len(indices[i])):
            neighbor_index = int(indices[i][j])
            distance = float(distances[i][j])
            if neighbor_index != i:
                similarity = 1.0 - distance
                if similarity >= float(min_cosine_sim):
                    weight = 1.0 / distance if distance > 1e-6 else 9999.0
                    G.add_edge(i, neighbor_index, weight=weight, similarity=round(similarity, 4))

    isolated_count = sum(1 for node in G.nodes() if G.degree(node) == 0)
    print(
        f"📈 L2 Semantic Graph Stats -> Nodes: {G.number_of_nodes()} | "
        f"Edges: {G.number_of_edges()} | Isolated terms: {isolated_count}"
    )
    if G.number_of_edges() == 0:
        print(
            "⚠️ WARNING: No L2 edges met the Min Cosine Sim threshold. "
            "Consider lowering 'Min Cosine Sim' (e.g., 0.78–0.82) or increasing 'UMAP Neighbors'."
        )

    communities = nx.community.louvain_communities(
        G,
        weight="weight",
        resolution=max(0.05, float(resolution)),
        seed=42,
    )
    multi_comms = [sorted(list(c)) for c in communities if len(c) >= 2]
    multi_comms.sort(key=lambda m: (-len(m), -sum(freqs[i] for i in m), min(m)))

    labels = [SINGLETON_LABEL] * n
    for cid, members in enumerate(multi_comms):
        lbl = _label_diverse_cluster(
            members, texts, freqs, X_norm, cid, max_terms=max_label_terms
        )
        for idx in members:
            labels[idx] = lbl

    return labels, len(multi_comms), G.number_of_edges()


def _build_l3_bertopic_labels(
    texts,
    freqs,
    X_norm,
    umap_neighbors=12,
    min_cluster_size=10,
    min_samples=2,
    nr_topics=None,
    reduce_outliers=True,
    max_label_terms=3,
):
    """Level 3 (Coarse): Tuned BERTopic (UMAP + HDBSCAN) on curated noun-phrase embeddings."""
    n = len(texts)
    if n < 4:
        if n >= 2:
            lbl = _label_diverse_cluster(list(range(n)), texts, freqs, X_norm, 0, max_terms=max_label_terms)
            return [lbl] * n, 1, 0
        return [SINGLETON_LABEL] * n, 0, 0

    import umap
    from bertopic import BERTopic
    from sklearn.cluster import HDBSCAN

    actual_neighbors = max(2, min(int(umap_neighbors), n - 1))
    actual_components = max(2, min(5, n - 2))
    actual_min_cluster = max(2, min(int(min_cluster_size), max(2, n // 2)))
    actual_min_samples = max(1, min(int(min_samples), actual_min_cluster))

    umap_model = umap.UMAP(
        n_neighbors=actual_neighbors,
        n_components=actual_components,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=actual_min_cluster,
        min_samples=actual_min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
    )

    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        nr_topics=nr_topics,
        calculate_probabilities=False,
        verbose=False,
    )
    topics, _ = topic_model.fit_transform(texts, embeddings=X_norm)
    topics = [int(t) for t in topics]

    raw_outliers = sum(1 for t in topics if t == -1)
    valid_topic_ids = sorted({t for t in topics if t != -1})

    # Reassign -1 outliers to nearest macro-topic centroid in exact cosine embedding space
    if reduce_outliers and raw_outliers > 0 and len(valid_topic_ids) >= 1:
        centroids = {}
        for tid in valid_topic_ids:
            idxs = [i for i, t in enumerate(topics) if t == tid]
            c = X_norm[idxs].mean(axis=0)
            cn = np.linalg.norm(c)
            centroids[tid] = c / cn if cn > 1e-12 else c

        for i, t in enumerate(topics):
            if t == -1:
                best_tid = max(valid_topic_ids, key=lambda tid: float(np.dot(X_norm[i], centroids[tid])))
                topics[i] = best_tid

    groups = {}
    for idx, tid in enumerate(topics):
        if tid != -1:
            groups.setdefault(tid, []).append(idx)

    multi_groups = [members for members in groups.values() if len(members) >= 2]
    multi_groups.sort(key=lambda m: (-len(m), -sum(freqs[i] for i in m), min(m)))

    labels = [SINGLETON_LABEL if tid != -1 else OUTLIER_LABEL for tid in topics]
    for cid, members in enumerate(multi_groups):
        lbl = _label_diverse_cluster(
            members, texts, freqs, X_norm, cid, max_terms=max_label_terms
        )
        for idx in members:
            labels[idx] = lbl

    remaining_outliers = sum(1 for lbl in labels if lbl == OUTLIER_LABEL)
    return labels, len(multi_groups), remaining_outliers


def cluster_terms_three_tier(
    texts,
    freqs,
    embeddings,
    agglom_min_cosine_sim=0.95,
    agglom_linkage="complete",
    umap_n_neighbors=4,
    min_cosine_sim=0.93,
    louvain_resolution=3.5,
    bertopic_umap_neighbors=12,
    bertopic_min_cluster_size=5,
    bertopic_min_samples=2,
    bertopic_nr_topics=None,
    bertopic_reduce_outliers=True,
    max_label_terms=3,
):
    """
    Runs the complete 3-tier clustering pipeline (Agglomerative -> Louvain -> BERTopic)
    on precomputed embeddings and returns a labeled DataFrame.
    """
    X_norm = _l2_normalize_rows(embeddings)
    clean_freqs = [int(float(f)) if pd.notna(f) else 1 for f in freqs]

    print(
        f"🔬 Level 1 (Fine — Agglomerative Cosine): min_sim={agglom_min_cosine_sim}, linkage='{agglom_linkage}'..."
    )
    l1_labels, l1_count = _build_l1_agglomerative_labels(
        texts,
        clean_freqs,
        X_norm,
        min_cosine_sim=agglom_min_cosine_sim,
        linkage=agglom_linkage,
    )
    l1_singletons = sum(1 for lbl in l1_labels if lbl == SINGLETON_LABEL)
    print(f"   ↳ L1 Synonym Groups: {l1_count} | Singletons: {l1_singletons}")

    print(
        f"📊 Level 2 (Intermediate — Cosine-KNN Louvain): neighbors={umap_n_neighbors}, "
        f"min_sim={min_cosine_sim}, res={louvain_resolution}..."
    )
    l2_labels, l2_count, _ = _build_l2_louvain_labels(
        texts,
        clean_freqs,
        X_norm,
        umap_n_neighbors=umap_n_neighbors,
        min_cosine_sim=min_cosine_sim,
        resolution=louvain_resolution,
        max_label_terms=max_label_terms,
    )
    l2_singletons = sum(1 for lbl in l2_labels if lbl == SINGLETON_LABEL)
    print(f"   ↳ L2 Meso-Clusters: {l2_count} | Singletons: {l2_singletons}")

    print(
        f"🌐 Level 3 (Coarse — Tuned BERTopic): umap_neighbors={bertopic_umap_neighbors}, "
        f"min_cluster_size={bertopic_min_cluster_size}, reduce_outliers={bertopic_reduce_outliers}..."
    )
    l3_labels, l3_count, l3_outliers = _build_l3_bertopic_labels(
        texts,
        clean_freqs,
        X_norm,
        umap_neighbors=bertopic_umap_neighbors,
        min_cluster_size=bertopic_min_cluster_size,
        min_samples=bertopic_min_samples,
        nr_topics=bertopic_nr_topics,
        reduce_outliers=bertopic_reduce_outliers,
        max_label_terms=max_label_terms,
    )
    print(f"   ↳ L3 Macro-Topics: {l3_count} | Outliers: {l3_outliers}")

    df_clusters = pd.DataFrame(
        {
            "Main form": texts,
            "Target Canonical Form (Final Merge)": [""] * len(texts),
            "Frequency": clean_freqs,
            "Cluster_L1_Agglom": l1_labels,
            "Cluster_L2_Louvain": l2_labels,
            "Cluster_L3_BERTopic": l3_labels,
        }
    )
    return sort_clusters_for_curation(df_clusters)


def run_multilevel_clustering(
    df,
    text_column="Main form",
    model_name="intfloat/multilingual-e5-large-instruct",
    agglom_min_cosine_sim=0.95,
    agglom_linkage="complete",
    umap_n_neighbors=4,
    min_cosine_sim=0.93,
    louvain_resolution=3.5,
    bertopic_umap_neighbors=12,
    bertopic_min_cluster_size=5,
    bertopic_min_samples=2,
    bertopic_nr_topics=None,
    bertopic_reduce_outliers=True,
    max_label_terms=3,
    embeddings_path="embeddings_cluster",
    checkpoint_paths=None,
):
    """
    Encodes curated noun phrases with a cached multilingual SentenceTransformer, caches
    L2-normalized embeddings in memory + compressed .npz on disk (so slider re-runs take <1s),
    and runs the 3-tier semantic clustering pipeline:
      1. Cluster_L1_Agglom   (Fine / Synonyms)
      2. Cluster_L2_Louvain  (Intermediate / Meso-Clusters)
      3. Cluster_L3_BERTopic (Coarse / Macro-Topics)
    """
    texts = df[text_column].astype(str).tolist()
    X = _get_or_compute_embeddings(texts, model_name=model_name, embeddings_path=embeddings_path)
    freqs = df["Frequency"].tolist() if "Frequency" in df.columns else [1] * len(texts)

    df_clusters = cluster_terms_three_tier(
        texts=texts,
        freqs=freqs,
        embeddings=X,
        agglom_min_cosine_sim=agglom_min_cosine_sim,
        agglom_linkage=agglom_linkage,
        umap_n_neighbors=umap_n_neighbors,
        min_cosine_sim=min_cosine_sim,
        louvain_resolution=louvain_resolution,
        bertopic_umap_neighbors=bertopic_umap_neighbors,
        bertopic_min_cluster_size=bertopic_min_cluster_size,
        bertopic_min_samples=bertopic_min_samples,
        bertopic_nr_topics=bertopic_nr_topics,
        bertopic_reduce_outliers=bertopic_reduce_outliers,
        max_label_terms=max_label_terms,
    )

    # Save checkpoints
    if checkpoint_paths is not None:
        for cp in checkpoint_paths:
            parent = os.path.dirname(str(cp))
            if parent:
                os.makedirs(parent, exist_ok=True)
            df_clusters.to_csv(cp, sep="\t", index=False)
            print(f"💾 Semantic clusters checkpoint saved: '{cp}'")
    else:
        current_project_name = globals().get("lexiscape_project_name", "")
        if current_project_name:
            project_cluster_file = f"{current_project_name}_semantic_clusters_checkpoint.tsv"
            df_clusters.to_csv(project_cluster_file, sep="\t", index=False)
            print(f"💾 Project semantic clusters checkpoint saved: '{project_cluster_file}'")

        df_clusters.to_csv("semantic_clusters_checkpoint.tsv", sep="\t", index=False)
        print("💾 Local semantic clusters checkpoint saved: 'semantic_clusters_checkpoint.tsv'")

    print("✅ 3-tier semantic clustering engine ready.")
    return df_clusters
