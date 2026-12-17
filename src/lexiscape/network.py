"""Step 6 Engine: Co-occurrence, Socio-Semantic Bipartite, ForceAtlas2 layout, GEXF & HTML viewer."""

import html as _html_stdlib
import json
import math
import os
import subprocess
import warnings
from itertools import combinations

import numpy as np
import pandas as pd

from lexiscape.metadata import (
    _normalize_join_series,
    _read_metadata_table,
    merge_corpus_metadata,
)

warnings.filterwarnings("ignore")

TERM_NODE_COLOR = "#AAAAAA"
DOCUMENT_NODE_COLOR = "#4F90F3"


def _resolve_clusters_mod_df(clusters_mod_df, project_name, spreadsheet_title=None):
    """Returns preloaded modularity DataFrame or falls back to active runtime loader."""
    if clusters_mod_df is not None:
        return clusters_mod_df
    loader = globals().get("load_semantic_clusters_for_network")
    if callable(loader):
        return loader(project_name)
    legacy_loader = globals().get("fetch_semantic_clusters_for_network")
    if callable(legacy_loader):
        title = spreadsheet_title or f"LexiScape_{project_name}"
        return legacy_loader(title)
    return None


VALID_EDGE_WEIGHT_METRICS = ("npmi", "g2", "chi2", "raw_frequency")


def _normalize_weight_metric(edge_weight_metric):
    metric = str(edge_weight_metric or "npmi").strip().lower()
    aliases = {
        "npmi": "npmi",
        "pnpmi": "npmi",
        "positive npmi": "npmi",
        "npmi (positive)": "npmi",
        "g2": "g2",
        "dunning g2": "g2",
        "dunning g2 (positive)": "g2",
        "chi2": "chi2",
        "chi-squared": "chi2",
        "chi2 (cortext)": "chi2",
        "raw": "raw_frequency",
        "frequency": "raw_frequency",
        "raw_frequency": "raw_frequency",
        "raw frequency": "raw_frequency",
    }
    resolved = aliases.get(metric)
    if resolved is None:
        raise ValueError(
            f"Unsupported edge_weight_metric '{edge_weight_metric}'. Choose from: {list(VALID_EDGE_WEIGHT_METRICS)}"
        )
    return resolved


def _compute_association_weights(counts, marg_a, marg_b, total_n, metric="npmi"):
    """
    Computes normalized edge association weights on a 2x2 contingency table:
      - 'npmi': Normalized Pointwise Mutual Information in [-1, +1] (positive = over-represented)
      - 'g2':   Signed Dunning Log-Likelihood G2 (positive = over-represented)
      - 'chi2': Signed Pearson Chi-squared (Cortext-style; positive = over-represented)
      - 'raw_frequency': Unnormalized occurrence / co-occurrence counts
    """
    metric = _normalize_weight_metric(metric)
    o11 = np.asarray(counts, dtype=float)
    if len(o11) == 0:
        return np.array([], dtype=float)

    if metric == "raw_frequency":
        return o11.copy()

    n = float(total_n)
    if n <= 0:
        return np.zeros_like(o11, dtype=float)

    ma = np.asarray(marg_a, dtype=float)
    mb = np.asarray(marg_b, dtype=float)
    e11 = (ma * mb) / n

    if metric == "npmi":
        p_ab = o11 / n
        ratio = np.divide(o11, e11, out=np.ones_like(o11), where=(o11 > 0) & (e11 > 0))
        pmi = np.log2(ratio)
        denom = np.zeros_like(p_ab)
        valid_p = (p_ab > 0) & (p_ab < 1.0)
        denom[valid_p] = -np.log2(p_ab[valid_p])
        npmi = np.divide(pmi, denom, out=np.zeros_like(pmi), where=valid_p)
        return np.clip(npmi, -1.0, 1.0)

    o12 = np.maximum(0.0, ma - o11)
    o21 = np.maximum(0.0, mb - o11)
    o22 = np.maximum(0.0, n - ma - mb + o11)
    sign = np.where(o11 >= e11, 1.0, -1.0)

    if metric == "chi2":
        denom = ma * np.maximum(0.0, n - ma) * mb * np.maximum(0.0, n - mb)
        num = n * np.square(o11 * o22 - o12 * o21)
        chi2 = np.divide(num, denom, out=np.zeros_like(num), where=denom > 0)
        return sign * chi2

    # metric == "g2"
    e12 = (ma * np.maximum(0.0, n - mb)) / n
    e21 = (np.maximum(0.0, n - ma) * mb) / n
    e22 = (np.maximum(0.0, n - ma) * np.maximum(0.0, n - mb)) / n

    def _term(obs, exp):
        mask = (obs > 0) & (exp > 0)
        ratio = np.divide(obs, exp, out=np.ones_like(obs), where=mask)
        return np.where(mask, obs * np.log(ratio), 0.0)

    g2 = 2.0 * (_term(o11, e11) + _term(o12, e12) + _term(o21, e21) + _term(o22, e22))
    return sign * g2


def _apply_density_or_weight_filter(
    edges_df,
    weight_col,
    metric,
    max_possible_edges,
    n_terms_pool,
    n_part2_pool=0,
    target_density_pct=5.0,
    min_edge_weight=0.0,
    is_bipartite=True,
):
    """
    Filters candidate edges either by a target density percentage (auto-deriving min_edge_weight)
    or by an explicit min_edge_weight cutoff when target_density_pct is None / <= 0 / >= 100.
    For normalized metrics (npmi, g2, chi2), only strictly positive associations (Weight > 0) are eligible.
    """
    if edges_df.empty:
        return edges_df, 0.0

    is_normalized = metric != "raw_frequency"
    if is_normalized:
        eligible = edges_df[edges_df[weight_col] > 0.0].copy()
    else:
        eligible = edges_df[edges_df[weight_col] > 0].copy()

    n_positive = len(eligible)
    if n_positive == 0:
        print(f"⚠️ No positively associated edges found under metric '{metric}'.")
        return eligible, 0.0

    use_density = (
        target_density_pct is not None
        and float(target_density_pct) > 0.0
        and float(target_density_pct) < 100.0
        and max_possible_edges > 0
    )

    if use_density:
        pct = float(target_density_pct)
        target_edges = max(1, int(round((pct / 100.0) * max_possible_edges)))
        eligible_sorted = eligible.sort_values(weight_col, ascending=False).reset_index(drop=True)
        if n_positive <= target_edges:
            kept = eligible_sorted
            auto_thr = float(kept[weight_col].min())
            capped_note = " (kept all positive edges; graph max density reached)"
        else:
            auto_thr = float(eligible_sorted.iloc[target_edges - 1][weight_col])
            kept = eligible_sorted[eligible_sorted[weight_col] >= auto_thr].copy()
            capped_note = ""
        achieved_pct = (100.0 * len(kept) / max_possible_edges) if max_possible_edges > 0 else 0.0
        if is_bipartite and n_part2_pool > 0:
            avg_terms = len(kept) / n_part2_pool
            unit_desc = f"~{avg_terms:.1f} terms/node2"
        elif (not is_bipartite) and n_terms_pool > 0:
            avg_terms = (2.0 * len(kept)) / n_terms_pool
            unit_desc = f"~{avg_terms:.1f} terms/term"
        else:
            unit_desc = ""
        print(
            f"📐 Weight metric: {metric.upper()} | Target density: {pct:.1f}% → auto min_edge_weight = {auto_thr:.4f} | "
            f"Kept {len(kept)}/{n_positive} positive edges ({unit_desc}; achieved density = {achieved_pct:.2f}%){capped_note}"
        )
        return kept, auto_thr

    # Explicit min_edge_weight mode (or keep all positive edges when target_density_pct >= 100 / None)
    eff_thr = float(min_edge_weight) if min_edge_weight is not None else 0.0
    if is_normalized and eff_thr <= 0.0:
        kept = eligible.copy()
        thr_label = "> 0.0000"
    else:
        kept = eligible[eligible[weight_col] >= eff_thr].copy()
        thr_label = f">= {eff_thr:.4f}" if is_normalized else f">= {int(eff_thr)}"
    achieved_pct = (100.0 * len(kept) / max_possible_edges) if max_possible_edges > 0 else 0.0
    print(
        f"📐 Weight metric: {metric.upper()} | Threshold: {thr_label} | "
        f"Kept {len(kept)}/{n_positive} positive edges (density = {achieved_pct:.2f}%)"
    )
    return kept, eff_thr


def generate_standard_network(
    occ_df,
    terms_df,
    min_term_freq=2,
    min_edge_weight=0.0,
    spreadsheet_title="LexiScape_Project",
    clusters_mod_df=None,
    project_name="project",
    edge_weight_metric="npmi",
    target_density_pct=5.0,
    total_docs=None,
    spatialize=True,
    fa2_iterations=4000,
    fa2_scaling_ratio=2.0,
    term_color=TERM_NODE_COLOR,
):
    """
    Computes standard term-term co-occurrence network and Gephi-ready tables,
    injecting semantic modularity attributes if available.
      - Supports normalized edge weights ('npmi' default, 'g2', 'chi2') or 'raw_frequency'.
      - When target_density_pct is in (0, 100), automatically derives min_edge_weight so each
        term connects on average to ~target_density_pct% of the other terms.
    """
    metric = _normalize_weight_metric(edge_weight_metric)
    valid_terms = set(terms_df[terms_df["frequency"] >= min_term_freq]["main form"].values)
    filtered_occ = occ_df[occ_df["term"].isin(valid_terms)]

    n_docs_obs = filtered_occ["lexiscape_id"].nunique() if not filtered_occ.empty else 0
    n_docs = int(max(int(total_docs or 0), n_docs_obs))

    # Fast sparse binary matrix co-occurrence (M.T @ M in C/BLAS) instead of O(docs * k^2) Python tuples
    cand_rows = []
    if not filtered_occ.empty:
        pairs_df = filtered_occ[["lexiscape_id", "term"]].drop_duplicates()
        term_doc_counts = pairs_df.groupby("term")["lexiscape_id"].count().to_dict()
        try:
            from scipy import sparse as _sp

            doc_codes, _ = pd.factorize(pairs_df["lexiscape_id"], sort=False)
            term_codes, unique_terms = pd.factorize(pairs_df["term"], sort=True)
            n_u_docs = int(doc_codes.max()) + 1 if len(doc_codes) else 0
            n_u_terms = len(unique_terms)
            if n_u_terms > 1 and n_u_docs > 0:
                mat = _sp.csr_matrix(
                    (np.ones(len(doc_codes), dtype=np.int32), (doc_codes, term_codes)),
                    shape=(n_u_docs, n_u_terms),
                )
                cooc = _sp.triu(mat.T @ mat, k=1).tocoo()
                term_marg_arr = np.array([int(term_doc_counts.get(t, 0)) for t in unique_terms], dtype=np.int64)
                if cooc.nnz > 0:
                    cand_df = pd.DataFrame(
                        {
                            "Source": unique_terms[cooc.row],
                            "Target": unique_terms[cooc.col],
                            "Raw_Frequency": cooc.data.astype(int),
                            "marg_a": term_marg_arr[cooc.row],
                            "marg_b": term_marg_arr[cooc.col],
                        }
                    )
                else:
                    cand_df = pd.DataFrame()
            else:
                cand_df = pd.DataFrame()
        except Exception:
            doc_groups = pairs_df.groupby("lexiscape_id")["term"].apply(list).to_dict()
            edge_counts = {}
            for terms in doc_groups.values():
                unique_doc_terms = sorted(set(terms))
                if len(unique_doc_terms) > 1:
                    for term1, term2 in combinations(unique_doc_terms, 2):
                        pair = (term1, term2)
                        edge_counts[pair] = edge_counts.get(pair, 0) + 1
            for (source, target), raw_cnt in edge_counts.items():
                cand_rows.append(
                    {
                        "Source": source,
                        "Target": target,
                        "Raw_Frequency": int(raw_cnt),
                        "marg_a": int(term_doc_counts.get(source, raw_cnt)),
                        "marg_b": int(term_doc_counts.get(target, raw_cnt)),
                    }
                )
            cand_df = pd.DataFrame(cand_rows)
    else:
        cand_df = pd.DataFrame()

    if not cand_df.empty:
        weights = _compute_association_weights(
            counts=cand_df["Raw_Frequency"].values,
            marg_a=cand_df["marg_a"].values,
            marg_b=cand_df["marg_b"].values,
            total_n=n_docs,
            metric=metric,
        )
        cand_df["Weight"] = weights
        n_terms_pool = len(valid_terms)
        max_possible = (n_terms_pool * (n_terms_pool - 1)) // 2
        kept_df, _ = _apply_density_or_weight_filter(
            edges_df=cand_df,
            weight_col="Weight",
            metric=metric,
            max_possible_edges=max_possible,
            n_terms_pool=n_terms_pool,
            n_part2_pool=0,
            target_density_pct=target_density_pct,
            min_edge_weight=min_edge_weight,
            is_bipartite=False,
        )
        if not kept_df.empty:
            if metric == "raw_frequency":
                kept_df["Weight"] = kept_df["Raw_Frequency"].astype(int)
            else:
                kept_df["Weight"] = kept_df["Weight"].round(6)
            kept_df["Type"] = "undirected"
            edges_df = kept_df[["Source", "Target", "Weight", "Raw_Frequency", "Type"]].reset_index(drop=True)
        else:
            edges_df = pd.DataFrame(columns=["Source", "Target", "Weight", "Raw_Frequency", "Type"])
    else:
        edges_df = pd.DataFrame(columns=["Source", "Target", "Weight", "Raw_Frequency", "Type"])

    resolved_clusters = _resolve_clusters_mod_df(
        clusters_mod_df, project_name=project_name, spreadsheet_title=spreadsheet_title
    )

    nodes_data = []
    active_terms = set(edges_df["Source"]).union(set(edges_df["Target"])) if not edges_df.empty else set()

    for term, freq_val, doc_cnt_val in zip(
        terms_df["main form"], terms_df["frequency"], terms_df["distinct number of documents"]
    ):
        if term in valid_terms and (term in active_terms or len(valid_terms) == 0):
            nodes_data.append(
                {
                    "Id": term,
                    "Label": term,
                    "Type": "Term",
                    "Frequency": freq_val,
                    "Document_Count": doc_cnt_val,
                }
            )

    nodes_df = pd.DataFrame(nodes_data)
    if nodes_df.empty:
        nodes_df = pd.DataFrame(columns=["Id", "Label", "Type", "Frequency", "Document_Count"])
    elif resolved_clusters is not None:
        nodes_df["join_key"] = nodes_df["Id"].astype(str).str.strip().str.lower()
        nodes_df = pd.merge(nodes_df, resolved_clusters, on="join_key", how="left")
        nodes_df = nodes_df.drop(columns=["join_key"], errors="ignore")
        print("✨ 3-tier semantic cluster attributes injected into term nodes.")

    nodes_df = spatialize_and_style_network(
        nodes_df,
        edges_df,
        directed=False,
        term_color=term_color,
        document_color=DOCUMENT_NODE_COLOR,
        fa2_iterations=fa2_iterations,
        scaling_ratio=fa2_scaling_ratio,
        run_layout=spatialize,
    )
    return nodes_df, edges_df


def _hex_to_rgba(hex_color):
    s = str(hex_color or "#999999").strip().lstrip("#")
    if len(s) != 6:
        return {"r": 153, "g": 153, "b": 153, "a": 1.0}
    return {
        "r": int(s[0:2], 16),
        "g": int(s[2:4], 16),
        "b": int(s[4:6], 16),
        "a": 1.0,
    }


def _resolve_node_modules_env():
    env = os.environ.copy()
    candidates = []
    cur = os.path.abspath(os.getcwd())
    for _ in range(4):
        candidates.append(os.path.join(cur, "node_modules"))
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    try:
        pkg_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
        candidates.append(os.path.join(pkg_root, "node_modules"))
    except NameError:
        # __file__ is undefined when executed inside a compiled Jupyter/Colab cell
        pass
    existing = env.get("NODE_PATH", "")
    if existing:
        candidates.extend(existing.split(os.pathsep))
    candidates.append(os.path.join(os.path.expanduser("~"), ".lexiscape", "node_modules"))
    valid = []
    for p in candidates:
        if p and os.path.isdir(p) and p not in valid:
            valid.append(p)
    if valid:
        env["NODE_PATH"] = os.pathsep.join(valid)
    return env


def _run_graphology_forceatlas2(
    nodes_df,
    edges_df,
    directed=True,
    iterations=4000,
    lin_log_mode=True,
    gravity=0.0,
    scaling_ratio=2.0,
    prevent_overlap_iterations=300,
    target_canvas_span=3000.0,
):
    """
    Runs Graphology's ForceAtlas2 (LinLog mode, gravity=0, scalingRatio=2.0) via Node.js,
    followed by a Prevent Overlap pass (adjustSizes=true) using each node's actual size.
    Edge weights are mean-normalized internally (mean=1.0) during layout so Graphology's
    weighted-degree node mass matches Gephi's unweighted-degree mass scale even when NPMI
    weights are < 1.0, while preserving all relative edge-weight ratios.
    Returns a dict mapping node_id -> (x, y).
    """
    node_ids = [str(nid) for nid in nodes_df["Id"].tolist()]
    if not node_ids:
        return {}

    has_size = "Size" in nodes_df.columns
    size_list = (
        [float(s) if pd.notna(s) else 10.0 for s in nodes_df["Size"].tolist()]
        if has_size
        else [10.0] * len(node_ids)
    )

    # Deterministic wide golden-angle spiral initialization (~[-500, +500], matching Gephi)
    golden_angle = 2.399963229728653
    init_nodes = []
    for idx, (nid, sz) in enumerate(zip(node_ids, size_list)):
        r = 25.0 * math.sqrt(idx + 1)
        theta = idx * golden_angle
        init_nodes.append(
            {"id": nid, "x": r * math.cos(theta), "y": r * math.sin(theta), "size": float(sz)}
        )

    edge_list = []
    if not edges_df.empty:
        raw_weights = [
            max(float(w) if pd.notna(w) else 1.0, 1e-6)
            for w in edges_df["Weight"].tolist()
        ]
        mean_w = sum(raw_weights) / len(raw_weights) if raw_weights else 1.0
        norm_factor = mean_w if mean_w > 0 else 1.0
        for (_, row), rw in zip(edges_df.iterrows(), raw_weights):
            edge_list.append(
                {
                    "source": str(row["Source"]),
                    "target": str(row["Target"]),
                    "weight": max(rw / norm_factor, 1e-6),
                }
            )

    payload = {
        "directed": bool(directed),
        "iterations": int(iterations),
        "linLogMode": bool(lin_log_mode),
        "gravity": float(gravity),
        "scalingRatio": float(scaling_ratio),
        "preventOverlapIterations": int(prevent_overlap_iterations),
        "targetCanvasSpan": float(target_canvas_span),
        "nodes": init_nodes,
        "edges": edge_list,
    }

    js_script = r"""
const fs = require('fs');
const Graph = require('graphology');
const forceAtlas2 = require('graphology-layout-forceatlas2');

const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const graph = new Graph({ type: input.directed ? 'directed' : 'undirected', multi: false });

for (const n of input.nodes) {
  graph.addNode(n.id, { x: n.x, y: n.y, size: n.size });
}
for (const e of input.edges) {
  if (graph.hasNode(e.source) && graph.hasNode(e.target) && e.source !== e.target) {
    if (!graph.hasEdge(e.source, e.target)) {
      graph.addEdge(e.source, e.target, { weight: e.weight });
    }
  }
}

const baseSettings = {
  linLogMode: Boolean(input.linLogMode),
  outboundAttractionDistribution: false,
  adjustSizes: false,
  edgeWeightInfluence: 1,
  scalingRatio: Number(input.scalingRatio),
  strongGravityMode: false,
  gravity: Number(input.gravity),
  slowDown: 1,
  barnesHutOptimize: graph.order >= 1000,
  barnesHutTheta: 0.5,
};

// Pass 1: Pure ForceAtlas2 LinLog unfolding (zero adjustSizes distortion)
forceAtlas2.assign(graph, {
  iterations: Number(input.iterations) || 4000,
  settings: baseSettings,
  getEdgeWeight: 'weight',
});

// Normalize (x, y) uniformly to a canonical Gephi canvas span centered at (0, 0)
const ids = graph.nodes();
const n = ids.length;
const px = new Float64Array(n);
const py = new Float64Array(n);
const rr = new Float64Array(n);

let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
for (let i = 0; i < n; i++) {
  const a = graph.getNodeAttributes(ids[i]);
  px[i] = Number.isFinite(a.x) ? a.x : 0;
  py[i] = Number.isFinite(a.y) ? a.y : 0;
  rr[i] = Number.isFinite(a.size) ? a.size : 40;
  if (px[i] < minX) minX = px[i];
  if (px[i] > maxX) maxX = px[i];
  if (py[i] < minY) minY = py[i];
  if (py[i] > maxY) maxY = py[i];
}

const targetSpan = Number(input.targetCanvasSpan) || 3000;
const rawSpan = Math.max(maxX - minX, maxY - minY);
if (n > 1 && rawSpan > 1e-6 && targetSpan > 0) {
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const scale = targetSpan / rawSpan;
  for (let i = 0; i < n; i++) {
    px[i] = (px[i] - cx) * scale;
    py[i] = (py[i] - cy) * scale;
  }
}

// Pass 2: Spatial-grid Noverlap collision pass — O(N) per iteration (scales smoothly to 10,000+ nodes)
const poIters = Number(input.preventOverlapIterations) || 0;
const margin = 5.0;
if (poIters > 0 && n > 1) {
  let maxR = 1.0;
  for (let i = 0; i < n; i++) {
    if (rr[i] > maxR) maxR = rr[i];
  }
  const cellSize = Math.max(10.0, 2.0 * maxR + margin);
  const invCell = 1.0 / cellSize;
  const dx = new Float64Array(n);
  const dy = new Float64Array(n);
  for (let it = 0; it < poIters; it++) {
    let moved = false;
    dx.fill(0);
    dy.fill(0);
    const grid = new Map();
    for (let i = 0; i < n; i++) {
      const cx = Math.floor(px[i] * invCell);
      const cy = Math.floor(py[i] * invCell);
      const key = cx + ',' + cy;
      let bucket = grid.get(key);
      if (!bucket) { bucket = []; grid.set(key, bucket); }
      bucket.push(i);
    }
    for (let i = 0; i < n; i++) {
      const xi = px[i], yi = py[i], ri = rr[i];
      const cx = Math.floor(xi * invCell);
      const cy = Math.floor(yi * invCell);
      for (let ox = -1; ox <= 1; ox++) {
        for (let oy = -1; oy <= 1; oy++) {
          const bucket = grid.get((cx + ox) + ',' + (cy + oy));
          if (!bucket) continue;
          for (let k = 0; k < bucket.length; k++) {
            const j = bucket[k];
            if (j <= i) continue;
            let vx = xi - px[j];
            let vy = yi - py[j];
            const minD = ri + rr[j] + margin;
            const d2 = vx * vx + vy * vy;
            if (d2 < minD * minD) {
              moved = true;
              let dist = Math.sqrt(d2);
              if (dist < 1e-6) { vx = 1; vy = 0; dist = 1; }
              const push = 0.5 * (minD - dist);
              const ux = vx / dist, uy = vy / dist;
              dx[i] += ux * push;
              dy[i] += uy * push;
              dx[j] -= ux * push;
              dy[j] -= uy * push;
            }
          }
        }
      }
    }
    if (!moved) break;
    for (let i = 0; i < n; i++) {
      px[i] += dx[i];
      py[i] += dy[i];
    }
  }
}

const positions = {};
for (let i = 0; i < n; i++) {
  positions[ids[i]] = { x: px[i], y: py[i] };
}
process.stdout.write(JSON.stringify(positions));
"""

    proc = subprocess.run(
        ["node", "-e", js_script],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env=_resolve_node_modules_env(),
        check=False,
    )
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Graphology ForceAtlas2 failed (exit {proc.returncode}): {err_msg}")

    raw_pos = json.loads(proc.stdout)
    coords = {}
    for nid, p in raw_pos.items():
        x_val = float(p.get("x", 0.0))
        y_val = float(p.get("y", 0.0))
        coords[nid] = (
            x_val if math.isfinite(x_val) else 0.0,
            y_val if math.isfinite(y_val) else 0.0,
        )
    return coords


def spatialize_and_style_network(
    nodes_df,
    edges_df,
    directed=True,
    term_color=TERM_NODE_COLOR,
    document_color=DOCUMENT_NODE_COLOR,
    min_node_size=40.0,
    max_node_size=54.0,
    fa2_iterations=4000,
    lin_log_mode=True,
    gravity=0.0,
    scaling_ratio=2.0,
    prevent_overlap_iterations=300,
    run_layout=True,
):
    """
    Applies visual styling and spatialization to nodes_df:
      - Degree: total incident edges per node.
      - Size: linear rescaling of Degree into [min_node_size, max_node_size], computed
        independently per partition (Node_Class) so both partitions share the exact same
        min/max visual scale even when their degree distributions differ.
      - Color: partition hex color (terms = #AAAAAA, documents/second partition = #4F90F3).
      - x, y: ForceAtlas2 layout via Graphology (LinLog mode, gravity = 0, scalingRatio = 1.0).
    """
    if nodes_df.empty:
        out = nodes_df.copy()
        for col in ("Degree", "Size", "Color", "x", "y"):
            if col not in out.columns:
                out[col] = pd.Series(dtype="float64" if col in ("Size", "x", "y") else "object")
        return out

    out = nodes_df.copy()

    # 1. Degree & per-partition degree-based node sizing
    deg_counts = {}
    if not edges_df.empty:
        for s in edges_df["Source"].astype(str):
            deg_counts[s] = deg_counts.get(s, 0) + 1
        for t in edges_df["Target"].astype(str):
            deg_counts[t] = deg_counts.get(t, 0) + 1

    degrees = [int(deg_counts.get(str(nid), 0)) for nid in out["Id"]]
    out["Degree"] = degrees

    def _scale_group_degrees(deg_values):
        min_d = min(deg_values)
        max_d = max(deg_values)
        if max_d > min_d:
            return [
                round(min_node_size + ((d - min_d) / (max_d - min_d)) * (max_node_size - min_node_size), 2)
                for d in deg_values
            ]
        return [round(float(min_node_size), 2) for _ in deg_values]

    if "Node_Class" in out.columns:
        sizes_arr = np.full(len(out), round(float(min_node_size), 2), dtype=float)
        node_classes = out["Node_Class"].astype(str).tolist()
        for cls_name in dict.fromkeys(node_classes):
            idxs = [i for i, c in enumerate(node_classes) if c == cls_name]
            cls_degs = [degrees[i] for i in idxs]
            cls_sizes = _scale_group_degrees(cls_degs)
            for idx, sz in zip(idxs, cls_sizes):
                sizes_arr[idx] = sz
        out["Size"] = [round(float(x), 2) for x in sizes_arr]
    else:
        out["Size"] = _scale_group_degrees(degrees)

    # 2. Partition-based node colors
    if "Node_Class" in out.columns:
        out["Color"] = [
            document_color if str(nc) == "Metadata_Category" else term_color
            for nc in out["Node_Class"]
        ]
    else:
        out["Color"] = term_color

    # 3. Graphology ForceAtlas2 spatialization (LinLog mode, gravity = 0) + Prevent Overlap
    if run_layout:
        try:
            coords = _run_graphology_forceatlas2(
                out,
                edges_df,
                directed=directed,
                iterations=fa2_iterations,
                lin_log_mode=lin_log_mode,
                gravity=gravity,
                scaling_ratio=scaling_ratio,
                prevent_overlap_iterations=prevent_overlap_iterations,
            )
            out["x"] = [round(coords.get(str(nid), (0.0, 0.0))[0], 4) for nid in out["Id"]]
            out["y"] = [round(coords.get(str(nid), (0.0, 0.0))[1], 4) for nid in out["Id"]]
            print(
                f"🧭 Spatialized with Graphology ForceAtlas2 "
                f"(linLogMode={lin_log_mode}, gravity={gravity}, scalingRatio={scaling_ratio}, "
                f"iterations={fa2_iterations} + preventOverlap={prevent_overlap_iterations})."
            )
        except Exception as exc:
            print(
                f"⚠️ Graphology ForceAtlas2 unavailable ({exc}). "
                "Install with: npm install graphology graphology-layout-forceatlas2. "
                "Falling back to NetworkX spring layout."
            )
            import networkx as nx

            G_tmp = nx.DiGraph() if directed else nx.Graph()
            for nid in out["Id"].astype(str):
                G_tmp.add_node(nid)
            if not edges_df.empty:
                for _, erow in edges_df.iterrows():
                    w = float(erow["Weight"]) if pd.notna(erow.get("Weight")) else 1.0
                    G_tmp.add_edge(str(erow["Source"]), str(erow["Target"]), weight=max(w, 1e-6))
            pos = nx.spring_layout(G_tmp, weight="weight", seed=42, scale=500.0)
            out["x"] = [round(float(pos[str(nid)][0]), 4) for nid in out["Id"]]
            out["y"] = [round(float(pos[str(nid)][1]), 4) for nid in out["Id"]]

    return out


def generate_bipartite_network(
    occ_df,
    terms_df,
    corpus_df,
    primary_col,
    min_term_freq=2,
    min_edge_weight=0.0,
    spreadsheet_title="LexiScape_Project",
    clusters_mod_df=None,
    project_name="project",
    metadata_attr_cols=None,
    edge_weight_metric="npmi",
    target_density_pct=5.0,
    label_col=None,
    spatialize=True,
    fa2_iterations=4000,
    fa2_scaling_ratio=2.0,
    term_color=TERM_NODE_COLOR,
    document_color=DOCUMENT_NODE_COLOR,
):
    """
    Computes a directed Bipartite Document/Metadata -> Term network linking the selected
    primary metadata attribute column directly to curated terms:
      - Directed edges run from second-partition nodes (documents/categories) -> Term nodes.
      - Edge Weight defaults to Positive NPMI ('npmi') over the Term x Second-Partition
        occurrence contingency table, with optional 'g2', 'chi2', or 'raw_frequency'.
      - Every edge preserves Raw_Frequency (sum of indexed occurrences) alongside Weight.
      - When target_density_pct is in (0, 100), automatically derives min_edge_weight so each
        second-partition node connects on average to ~target_density_pct% of curated terms.
      - Optional `label_col` chooses which metadata column supplies the display Label for
        second-partition nodes (defaults to `primary_col` when omitted).
      - Optional `metadata_attr_cols` from `corpus_df` are attached strictly on second-partition nodes.
      - Nodes are colored by partition (Term=#CED8F8, Document=#4F90F3), sized by degree,
        and spatialized via Graphology ForceAtlas2 (LinLog mode, gravity=0).
    """
    metric = _normalize_weight_metric(edge_weight_metric)
    valid_terms = set(terms_df[terms_df["frequency"] >= min_term_freq]["main form"].values)
    filtered_occ = occ_df[occ_df["term"].isin(valid_terms)]

    if primary_col not in corpus_df.columns:
        raise ValueError(f"Primary column '{primary_col}' not found in corpus dataset: {list(corpus_df.columns)}")

    def _vectorize_metadata_key(series):
        out = series.where(series.notna(), "Unspecified").astype(str).str.strip()
        return out.where(out != "", "Unspecified")

    # Join only the key column (never duplicate full document 'text' across every occurrence row)
    corpus_key_df = pd.DataFrame(
        {
            "lexiscape_id": corpus_df["lexiscape_id"],
            "metadata_node": _vectorize_metadata_key(corpus_df[primary_col]),
        }
    )
    merged_df = pd.merge(
        filtered_occ[["lexiscape_id", "term", "frequency"]],
        corpus_key_df,
        on="lexiscape_id",
        how="inner",
    )
    merged_df["frequency"] = pd.to_numeric(merged_df["frequency"], errors="coerce").fillna(1)

    bipartite_edges = (
        merged_df.groupby(["term", "metadata_node"], as_index=False)["frequency"]
        .sum()
        .rename(columns={"frequency": "Raw_Frequency"})
    )
    bipartite_edges["Raw_Frequency"] = bipartite_edges["Raw_Frequency"].astype(int)

    if not bipartite_edges.empty:
        total_n = int(bipartite_edges["Raw_Frequency"].sum())
        term_totals = bipartite_edges.groupby("term")["Raw_Frequency"].sum()
        meta_totals = bipartite_edges.groupby("metadata_node")["Raw_Frequency"].sum()
        bipartite_edges["Weight"] = _compute_association_weights(
            counts=bipartite_edges["Raw_Frequency"].values,
            marg_a=bipartite_edges["term"].map(term_totals).values,
            marg_b=bipartite_edges["metadata_node"].map(meta_totals).values,
            total_n=total_n,
            metric=metric,
        )
        n_terms_pool = len(valid_terms)
        n_part2_pool = int(bipartite_edges["metadata_node"].nunique())
        max_possible = n_terms_pool * n_part2_pool
        bipartite_edges, _ = _apply_density_or_weight_filter(
            edges_df=bipartite_edges,
            weight_col="Weight",
            metric=metric,
            max_possible_edges=max_possible,
            n_terms_pool=n_terms_pool,
            n_part2_pool=n_part2_pool,
            target_density_pct=target_density_pct,
            min_edge_weight=min_edge_weight,
            is_bipartite=True,
        )

    # Guard against exact string collisions between a Term ID and a Metadata Category ID
    active_term_set = set(bipartite_edges["term"]) if not bipartite_edges.empty else set()
    active_term_lower = {t.strip().lower() for t in active_term_set}

    def resolve_meta_id(meta_label):
        return f"meta::{meta_label}" if meta_label.strip().lower() in active_term_lower else meta_label

    # Directed edges: Document / Second Partition -> Term
    edges_data = []
    meta_id_to_key = {}
    if not bipartite_edges.empty:
        meta_keys_col = bipartite_edges["metadata_node"].tolist()
        terms_col = bipartite_edges["term"].tolist()
        raw_freq_col = bipartite_edges["Raw_Frequency"].tolist()
        weight_col = bipartite_edges["Weight"].tolist()
        is_raw = metric == "raw_frequency"
        for meta_key, term_val, rf_val, wt_val in zip(meta_keys_col, terms_col, raw_freq_col, weight_col):
            meta_id = resolve_meta_id(meta_key)
            meta_id_to_key[meta_id] = meta_key
            w_val = int(rf_val) if is_raw else round(float(wt_val), 6)
            edges_data.append(
                {
                    "Source": meta_id,
                    "Target": term_val,
                    "Weight": w_val,
                    "Raw_Frequency": int(rf_val),
                    "Type": "directed",
                }
            )

    edges_df = pd.DataFrame(edges_data)
    if edges_df.empty:
        edges_df = pd.DataFrame(columns=["Source", "Target", "Weight", "Raw_Frequency", "Type"])

    # Resolve optional custom label_col and metadata_attr_cols from corpus_df
    corpus_col_map = {str(c).strip().lower(): c for c in corpus_df.columns}
    resolved_label_col = None
    if label_col and str(label_col).strip():
        resolved_label_col = corpus_col_map.get(str(label_col).strip().lower())

    reserved_node_cols = {
        "Id", "Label", "Node_Class", "Frequency", "Document_Count",
        "Degree", "Size", "Color", "x", "y", "text",
    }
    selected_attr_cols = []
    if metadata_attr_cols:
        for raw_col in metadata_attr_cols:
            norm_c = str(raw_col).strip().lower()
            actual_c = corpus_col_map.get(norm_c)
            if actual_c and actual_c != primary_col and actual_c not in reserved_node_cols and actual_c not in selected_attr_cols:
                selected_attr_cols.append(actual_c)

    meta_attr_lookup = {}
    meta_display_label_lookup = {}
    lookup_cols = list(selected_attr_cols)
    if resolved_label_col and resolved_label_col != primary_col and resolved_label_col not in lookup_cols:
        lookup_cols.append(resolved_label_col)

    if lookup_cols and meta_id_to_key:
        corpus_sub = corpus_df[lookup_cols].copy()
        corpus_sub["__meta_key__"] = _vectorize_metadata_key(corpus_df[primary_col])
        for meta_key, grp in corpus_sub.groupby("__meta_key__", sort=False):
            attrs = {}
            for acol in lookup_cols:
                vals = [v for v in grp[acol].dropna().tolist() if str(v).strip() != ""]
                if not vals:
                    attrs[acol] = np.nan
                else:
                    uniq = list(dict.fromkeys(vals))
                    attrs[acol] = uniq[0] if len(uniq) == 1 else " | ".join(str(x) for x in uniq)
            meta_attr_lookup[meta_key] = attrs
            if resolved_label_col and resolved_label_col != primary_col:
                lbl_val = attrs.get(resolved_label_col, np.nan)
                if pd.notna(lbl_val) and str(lbl_val).strip():
                    meta_display_label_lookup[meta_key] = str(lbl_val).strip()

    resolved_clusters = _resolve_clusters_mod_df(
        clusters_mod_df, project_name=project_name, spreadsheet_title=spreadsheet_title
    )

    nodes_data = []
    for term, freq_val, doc_cnt_val in zip(
        terms_df["main form"], terms_df["frequency"], terms_df["distinct number of documents"]
    ):
        if term in active_term_set:
            node_rec = {
                "Id": term,
                "Label": term,
                "Node_Class": "Term",
                "Frequency": freq_val,
                "Document_Count": doc_cnt_val,
            }
            for acol in selected_attr_cols:
                node_rec[acol] = np.nan
            nodes_data.append(node_rec)

    for meta_id, meta_key in meta_id_to_key.items():
        display_label = meta_display_label_lookup.get(meta_key, meta_key)
        node_rec = {
            "Id": meta_id,
            "Label": display_label,
            "Node_Class": "Metadata_Category",
            "Frequency": np.nan,
            "Document_Count": np.nan,
        }
        attrs = meta_attr_lookup.get(meta_key, {})
        for acol in selected_attr_cols:
            node_rec[acol] = attrs.get(acol, np.nan)
        nodes_data.append(node_rec)

    nodes_df = pd.DataFrame(nodes_data)
    if nodes_df.empty:
        nodes_df = pd.DataFrame(columns=["Id", "Label", "Node_Class", "Frequency", "Document_Count"] + selected_attr_cols)
    elif resolved_clusters is not None:
        nodes_df["join_key"] = nodes_df["Id"].astype(str).str.strip().str.lower()
        merged_nodes = pd.merge(nodes_df, resolved_clusters, on="join_key", how="left")
        mod_cols = [c for c in resolved_clusters.columns if c != "join_key"]
        is_meta = merged_nodes["Node_Class"] == "Metadata_Category"
        for col in mod_cols:
            merged_nodes.loc[is_meta, col] = np.nan
        merged_nodes = merged_nodes.drop(columns=["join_key"], errors="ignore")
        nodes_df = merged_nodes
        print("✨ 3-tier semantic cluster attributes injected into bipartite term nodes.")

    if resolved_label_col and resolved_label_col != primary_col:
        print(f"🏷️ Second-partition node Labels sourced from column: '{resolved_label_col}'")
    if selected_attr_cols:
        print(f"🏷️ Attached {len(selected_attr_cols)} metadata attribute(s) to second-partition nodes: {selected_attr_cols}")

    nodes_df = spatialize_and_style_network(
        nodes_df,
        edges_df,
        directed=True,
        term_color=term_color,
        document_color=document_color,
        fa2_iterations=fa2_iterations,
        scaling_ratio=fa2_scaling_ratio,
        run_layout=spatialize,
    )
    return nodes_df, edges_df


def build_networkx_graph(nodes_df, edges_df, directed=None, include_gexf_viz=True):
    """
    Builds a NetworkX Graph/DiGraph from LexiScape nodes_df and edges_df with native
    labels, edge weights, clean non-null attributes, and optional GEXF <viz> dicts.
    """
    import networkx as nx

    if directed is None:
        if not edges_df.empty and "Type" in edges_df.columns:
            directed = bool(edges_df["Type"].astype(str).str.lower().eq("directed").any())
        else:
            directed = False

    G = nx.DiGraph() if directed else nx.Graph()
    viz_skip_keys = {"Id", "Label", "x", "y", "Size", "Color"}

    for row_dict in nodes_df.to_dict(orient="records"):
        node_id = str(row_dict["Id"])
        attributes = {k: v for k, v in row_dict.items() if k not in viz_skip_keys and pd.notna(v)}

        if pd.notna(row_dict.get("Label")):
            attributes["label"] = str(row_dict["Label"])
        if pd.notna(row_dict.get("Color")):
            attributes["Color"] = str(row_dict["Color"])
        if not include_gexf_viz:
            if pd.notna(row_dict.get("Size")):
                attributes["size"] = float(row_dict["Size"])
            if pd.notna(row_dict.get("Color")):
                attributes["color"] = str(row_dict["Color"])
        else:
            viz = {}
            if pd.notna(row_dict.get("Color")):
                viz["color"] = _hex_to_rgba(row_dict["Color"])
            if pd.notna(row_dict.get("Size")):
                viz["size"] = float(row_dict["Size"])
            if pd.notna(row_dict.get("x")) and pd.notna(row_dict.get("y")):
                viz["position"] = {"x": float(row_dict["x"]), "y": float(row_dict["y"]), "z": 0.0}
            if viz:
                attributes["viz"] = viz

        G.add_node(node_id, **attributes)

    for row_dict in edges_df.to_dict(orient="records"):
        source = str(row_dict["Source"])
        target = str(row_dict["Target"])
        attributes = {
            k: v
            for k, v in row_dict.items()
            if k not in ("Source", "Target", "Weight", "Type") and pd.notna(v)
        }
        if pd.notna(row_dict.get("Weight")):
            attributes["weight"] = float(row_dict["Weight"])
        G.add_edge(source, target, **attributes)

    return G


def export_network_to_gexf(nodes_df, edges_df, filename="network_export.gexf", directed=None):
    """
    Converts nodes and edges DataFrames into a single .gexf file compatible with Gephi & Gephi Lite.
    Writes native GEXF directionality, node labels, edge weights, and <viz:color>, <viz:size>,
    and <viz:position> elements when present. Omits null/NaN attributes to prevent type conflicts.
    """
    import networkx as nx

    parent = os.path.dirname(str(filename))
    if parent:
        os.makedirs(parent, exist_ok=True)

    G = build_networkx_graph(nodes_df, edges_df, directed=directed, include_gexf_viz=True)
    nx.write_gexf(G, filename)
    return filename


def build_network_viewer_html(
    nodes_df,
    edges_df,
    title="LexiScape Network",
    directed=None,
):
    """
    Builds a 100% self-contained, zero-CDN interactive HTML5 Canvas network viewer string
    that works identically in standalone browsers, JupyterLab iframes, and Google Colab iframes.
    Features pan/zoom, clean arrowless edges, smart label density & label size sliders,
    gentle 1-second spatial-grid Label Adjust, Node Size & Edge Opacity sliders, hover neighbor
    highlighting, live search, click-to-inspect metadata & links, categorical Color-By switching,
    and one-click PNG (2x) and SVG vector exports.
    """
    if directed is None:
        if not edges_df.empty and "Type" in edges_df.columns:
            directed = bool(edges_df["Type"].astype(str).str.lower().eq("directed").any())
        else:
            directed = False

    skip_meta = {"Id", "Label", "x", "y", "Size", "Color"}
    nodes_payload = []
    cat_candidates = []
    for col in nodes_df.columns:
        if col in ("Id", "Label", "x", "y", "Size", "Color", "Frequency", "Document_Count", "Degree"):
            continue
        non_null = nodes_df[col].dropna()
        if not non_null.empty and 1 < non_null.nunique() <= 30:
            cat_candidates.append(col)

    for rd in nodes_df.to_dict(orient="records"):
        attrs = {}
        for k, v in rd.items():
            if k in skip_meta or pd.isna(v):
                continue
            attrs[str(k)] = v.item() if hasattr(v, "item") else v
        nodes_payload.append(
            {
                "id": str(rd["Id"]),
                "label": str(rd["Label"]) if pd.notna(rd.get("Label")) else str(rd["Id"]),
                "x": round(float(rd["x"]), 2) if pd.notna(rd.get("x")) else 0.0,
                "y": round(float(rd["y"]), 2) if pd.notna(rd.get("y")) else 0.0,
                "size": round(float(rd["Size"]), 2) if pd.notna(rd.get("Size")) else 10.0,
                "color": str(rd["Color"]) if pd.notna(rd.get("Color")) else TERM_NODE_COLOR,
                "node_class": str(rd["Node_Class"]) if pd.notna(rd.get("Node_Class")) else "Term",
                "degree": int(rd["Degree"]) if pd.notna(rd.get("Degree")) else 0,
                "attrs": attrs,
            }
        )

    edges_payload = []
    for rd in edges_df.to_dict(orient="records"):
        edges_payload.append(
            {
                "source": str(rd["Source"]),
                "target": str(rd["Target"]),
                "weight": round(float(rd["Weight"]), 4) if pd.notna(rd.get("Weight")) else 1.0,
                "raw_freq": int(rd["Raw_Frequency"]) if pd.notna(rd.get("Raw_Frequency")) else 1,
            }
        )

    graph_json = json.dumps(
        {
            "title": str(title),
            "directed": bool(directed),
            "nodes": nodes_payload,
            "edges": edges_payload,
            "colorByCols": cat_candidates,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LexiScape Interactive Network Viewer</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #fafbfc; color: #1f2937; overflow: hidden; height: 100vh; width: 100vw; }}
  #canvas {{ display: block; width: 100vw; height: 100vh; cursor: grab; }}
  #canvas.dragging {{ cursor: grabbing; }}
  .toolbar {{ position: fixed; top: 10px; left: 10px; z-index: 10; display: flex; flex-wrap: wrap; gap: 7px 10px; align-items: center; background: rgba(255,255,255,0.95); border: 1px solid #e5e7eb; border-radius: 10px; padding: 8px 12px; box-shadow: 0 4px 16px rgba(0,0,0,0.08); backdrop-filter: blur(6px); max-width: calc(100vw - 20px); }}
  .toolbar input[type="text"], .toolbar select {{ border: 1px solid #d1d5db; border-radius: 6px; padding: 4px 8px; font-size: 12.5px; background: #fff; color: #111827; }}
  .toolbar input[type="text"] {{ width: 185px; }}
  .toolbar button {{ border: 1px solid #d1d5db; background: #fff; border-radius: 6px; padding: 4px 9px; font-size: 12px; cursor: pointer; color: #111827; font-weight: 500; transition: background 0.12s, border-color 0.12s; }}
  .toolbar button:hover {{ background: #f3f4f6; border-color: #9ca3af; }}
  .toolbar button.active {{ background: #dbeafe; border-color: #3b82f6; color: #1d4ed8; }}
  .toolbar .tb-sep {{ width: 1px; height: 18px; background: #e5e7eb; }}
  .ctrl-group {{ display: inline-flex; align-items: center; gap: 5px; font-size: 12px; color: #374151; user-select: none; }}
  .ctrl-group input[type="range"] {{ width: 76px; accent-color: #3b82f6; cursor: pointer; }}
  .ctrl-val {{ font-variant-numeric: tabular-nums; color: #6b7280; min-width: 30px; font-size: 11px; }}
  .stats {{ font-size: 11.5px; color: #6b7280; padding-left: 2px; }}
  #legend {{ position: fixed; bottom: 12px; left: 12px; z-index: 10; background: rgba(255,255,255,0.94); border: 1px solid #e5e7eb; border-radius: 10px; padding: 8px 12px; font-size: 12px; max-height: 240px; overflow-y: auto; box-shadow: 0 4px 14px rgba(0,0,0,0.07); }}
  .leg-item {{ display: flex; align-items: center; gap: 6px; margin: 3px 0; }}
  .leg-dot {{ width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; border: 1px solid rgba(0,0,0,0.15); }}
  #inspector {{ position: fixed; top: 12px; right: 12px; width: 320px; max-height: calc(100vh - 24px); overflow-y: auto; z-index: 11; background: rgba(255,255,255,0.97); border: 1px solid #e5e7eb; border-radius: 10px; padding: 14px; box-shadow: 0 6px 24px rgba(0,0,0,0.12); display: none; font-size: 13px; }}
  #inspector h3 {{ font-size: 15px; margin-bottom: 6px; padding-right: 22px; word-break: break-word; }}
  #inspector .close-btn {{ position: absolute; top: 10px; right: 10px; border: none; background: transparent; font-size: 16px; cursor: pointer; color: #6b7280; }}
  #inspector .attr-table {{ width: 100%; border-collapse: collapse; margin: 8px 0 12px; font-size: 12px; }}
  #inspector .attr-table td {{ padding: 3px 4px; border-bottom: 1px solid #f3f4f6; vertical-align: top; }}
  #inspector .attr-table td:first-child {{ color: #6b7280; width: 42%; font-weight: 500; }}
  #inspector .nbr-list {{ list-style: none; max-height: 260px; overflow-y: auto; border-top: 1px solid #e5e7eb; padding-top: 6px; }}
  #inspector .nbr-list li {{ padding: 4px 6px; border-radius: 5px; cursor: pointer; display: flex; justify-content: space-between; gap: 8px; font-size: 12px; }}
  #inspector .nbr-list li:hover {{ background: #eff6ff; }}
  #inspector .nbr-w {{ color: #6b7280; font-variant-numeric: tabular-nums; flex-shrink: 0; }}
</style>
</head>
<body>
<div class="toolbar">
  <input id="searchBox" type="text" placeholder="Search document or term..." list="nodeLabels">
  <datalist id="nodeLabels"></datalist>
  <select id="colorBy"><option value="__default__">Color: Partition</option></select>
  <span class="tb-sep"></span>
  <label class="ctrl-group" title="Scale node diameters">
    Nodes
    <input id="nodeSizeSlider" type="range" min="0.4" max="2.5" step="0.05" value="1.0">
    <span class="ctrl-val" id="nodeSizeVal">1.0×</span>
  </label>
  <label class="ctrl-group" title="Adjust edge line opacity">
    Edges
    <input id="edgeOpacitySlider" type="range" min="0.05" max="1.0" step="0.05" value="0.45">
    <span class="ctrl-val" id="edgeOpacityVal">45%</span>
  </label>
  <label class="ctrl-group" title="Control how densely non-overlapping labels are placed (0% = none, 100% = all)">
    Labels
    <input id="labelDensitySlider" type="range" min="0" max="100" step="1" value="55">
    <span class="ctrl-val" id="labelDensityVal">55%</span>
  </label>
  <label class="ctrl-group" title="Scale label font size">
    Label Size
    <input id="labelSizeSlider" type="range" min="0.6" max="2.0" step="0.05" value="1.0">
    <span class="ctrl-val" id="labelSizeVal">1.0×</span>
  </label>
  <span class="tb-sep"></span>
  <button id="labelAdjustBtn" title="Gently nudge overlapping labeled nodes apart slowly over 1 second (clamped near original positions)">Label Adjust</button>
  <button id="resetBtn" title="Reset camera view (Shift-click also restores original node positions)">Reset view</button>
  <span class="tb-sep"></span>
  <button id="savePngBtn" title="Download high-resolution (2×) PNG image">Save PNG</button>
  <button id="saveSvgBtn" title="Download scalable vector SVG image">Save SVG</button>
  <span class="stats" id="statsText"></span>
</div>
<div id="legend"></div>
<div id="inspector">
  <button class="close-btn" id="closeInspector">✕</button>
  <h3 id="inspTitle"></h3>
  <table class="attr-table" id="inspAttrs"></table>
  <div style="font-weight:600; font-size:12px; margin-bottom:4px;" id="inspNbrHeader"></div>
  <ul class="nbr-list" id="inspNbrs"></ul>
</div>
<canvas id="canvas"></canvas>
<script>
const GRAPH = {graph_json};
const PALETTE = ["#4F90F3","#E67E22","#2ECC71","#9B59B6","#E74C3C","#1ABC9C","#F1C40F","#34495E","#D35400","#16A085","#8E44AD","#C0392B","#2980B9","#27AE60","#7F8C8D"];

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const searchBox = document.getElementById("searchBox");
const colorBySel = document.getElementById("colorBy");
const nodeSizeSlider = document.getElementById("nodeSizeSlider");
const nodeSizeVal = document.getElementById("nodeSizeVal");
const edgeOpacitySlider = document.getElementById("edgeOpacitySlider");
const edgeOpacityVal = document.getElementById("edgeOpacityVal");
const labelDensitySlider = document.getElementById("labelDensitySlider");
const labelDensityVal = document.getElementById("labelDensityVal");
const labelSizeSlider = document.getElementById("labelSizeSlider");
const labelSizeVal = document.getElementById("labelSizeVal");
const labelAdjustBtn = document.getElementById("labelAdjustBtn");
const resetBtn = document.getElementById("resetBtn");
const savePngBtn = document.getElementById("savePngBtn");
const saveSvgBtn = document.getElementById("saveSvgBtn");
const statsText = document.getElementById("statsText");
const legendEl = document.getElementById("legend");
const inspector = document.getElementById("inspector");

const nodeById = new Map();
const adj = new Map();
GRAPH.nodes.forEach((n, idx) => {{
  n._idx = idx;
  n._x0 = n.x;
  n._y0 = n.y;
  n._baseColor = n.color;
  n._curColor = n.color;
  nodeById.set(n.id, n);
  adj.set(n.id, []);
}});
GRAPH.edges.forEach(e => {{
  const s = nodeById.get(e.source), t = nodeById.get(e.target);
  if (!s || !t) return;
  e._s = s; e._t = t;
  adj.get(s.id).push({{ other: t, weight: e.weight, raw_freq: e.raw_freq, dir: "out" }});
  adj.get(t.id).push({{ other: s, weight: e.weight, raw_freq: e.raw_freq, dir: "in" }});
}});
const validEdges = GRAPH.edges.filter(e => e._s && e._t);
const weights = validEdges.map(e => e.weight);
const minW = weights.length ? Math.min(...weights) : 0;
const maxW = weights.length ? Math.max(...weights) : 1;

statsText.textContent = `${{GRAPH.nodes.length}} nodes · ${{validEdges.length}} edges`;

// Populate search datalist & Color-By options
const dl = document.getElementById("nodeLabels");
GRAPH.nodes.slice().sort((a,b) => b.degree - a.degree).forEach(n => {{
  const opt = document.createElement("option");
  opt.value = n.label;
  dl.appendChild(opt);
}});
(GRAPH.colorByCols || []).forEach(c => {{
  const opt = document.createElement("option");
  opt.value = c;
  opt.textContent = "Color: " + c;
  colorBySel.appendChild(opt);
}});

// Bounds & camera
let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
GRAPH.nodes.forEach(n => {{
  if (n.x < minX) minX = n.x;
  if (n.x > maxX) maxX = n.x;
  if (n.y < minY) minY = n.y;
  if (n.y > maxY) maxY = n.y;
}});
if (!isFinite(minX)) {{ minX = -100; maxX = 100; minY = -100; maxY = 100; }}
const spanX = Math.max(maxX - minX, 1), spanY = Math.max(maxY - minY, 1);
const maxSpan = Math.max(spanX, spanY);

let cam = {{ x: (minX + maxX) / 2, y: (minY + maxY) / 2, zoom: 1 }};
let hovered = null, selected = null;
let dpr = window.devicePixelRatio || 1;
let W = window.innerWidth, H = window.innerHeight;
let nodeSizeScale = 1.0;
let edgeOpacity = 0.45;
let labelDensity = 55;
let labelSizeScale = 1.0;

function fitView() {{
  const pad = 70;
  cam.x = (minX + maxX) / 2;
  cam.y = (minY + maxY) / 2;
  cam.zoom = Math.min((W - 2 * pad) / spanX, (H - 2 * pad) / spanY);
  render();
}}

function resize() {{
  dpr = window.devicePixelRatio || 1;
  W = window.innerWidth; H = window.innerHeight;
  canvas.width = Math.floor(W * dpr);
  canvas.height = Math.floor(H * dpr);
  canvas.style.width = W + "px";
  canvas.style.height = H + "px";
  fitView();
}}

function worldToScreen(wx, wy) {{
  return [(wx - cam.x) * cam.zoom + W / 2, -(wy - cam.y) * cam.zoom + H / 2];
}}
function screenToWorld(sx, sy) {{
  return [(sx - W / 2) / cam.zoom + cam.x, -((sy - H / 2) / cam.zoom) + cam.y];
}}

const sizes = GRAPH.nodes.map(n => n.size);
const minNodeSz = sizes.length ? Math.min(...sizes) : 20;
const maxNodeSz = sizes.length ? Math.max(...sizes) : 40;
function nodeRadiusPx(n) {{
  const base = maxNodeSz > minNodeSz ? (n.size - minNodeSz) / (maxNodeSz - minNodeSz) : 0.5;
  const r = (2.75 + base * 3.25) * Math.pow(Math.max(0.25, Math.min(3.5, cam.zoom * maxSpan / 900)), 0.35) * nodeSizeScale;
  return Math.max(1.5, Math.min(32, r));
}}

function applyColorBy(col) {{
  if (col === "__default__") {{
    GRAPH.nodes.forEach(n => n._curColor = n._baseColor);
    const docNode = GRAPH.nodes.find(n => n.node_class === "Metadata_Category");
    const termNode = GRAPH.nodes.find(n => n.node_class !== "Metadata_Category");
    const docCol = docNode ? docNode._baseColor : "#4F90F3";
    const termCol = termNode ? termNode._baseColor : "#AAAAAA";
    const docCount = GRAPH.nodes.filter(n => n.node_class === "Metadata_Category").length;
    const termCount = GRAPH.nodes.length - docCount;
    legendEl.innerHTML =
      `<div style="font-weight:600;margin-bottom:4px;">Partition</div>` +
      (docCount ? `<div class="leg-item"><span class="leg-dot" style="background:${{docCol}}"></span>Document / 2nd Partition (${{docCount}})</div>` : "") +
      `<div class="leg-item"><span class="leg-dot" style="background:${{termCol}}"></span>Term (${{termCount}})</div>`;
  }} else {{
    const vals = [...new Set(GRAPH.nodes.map(n => n.attrs[col]).filter(v => v !== undefined && v !== null && String(v).trim() !== ""))].sort();
    const cmap = new Map();
    vals.forEach((v, i) => cmap.set(String(v), PALETTE[i % PALETTE.length]));
    GRAPH.nodes.forEach(n => {{
      const v = n.attrs[col];
      n._curColor = (v !== undefined && v !== null && cmap.has(String(v))) ? cmap.get(String(v)) : "#D1D5DB";
    }});
    legendEl.innerHTML = `<div style="font-weight:600;margin-bottom:4px;">${{col}}</div>` +
      vals.map(v => `<div class="leg-item"><span class="leg-dot" style="background:${{cmap.get(String(v))}}"></span>${{String(v)}}</div>`).join("") +
      `<div class="leg-item"><span class="leg-dot" style="background:#D1D5DB"></span>Other / N/A</div>`;
  }}
  render();
}}

const sortedForLabels = GRAPH.nodes.slice().sort((a, b) => (b.node_class === "Metadata_Category" ? 1 : 0) - (a.node_class === "Metadata_Category" ? 1 : 0) || b.size - a.size || b.degree - a.degree);
const drawOrder = GRAPH.nodes.slice().sort((a, b) => (a.node_class === "Metadata_Category" ? 1 : 0) - (b.node_class === "Metadata_Category" ? 1 : 0));

function computeVisibleLabels(targetCtx, focusNode, focusNeighbors) {{
  const placed = [];
  if (labelDensity <= 0 && !focusNode) return placed;
  const boxes = [];
  const showAll = labelDensity >= 100;
  // Density 1..99 maps smoothly from generous spacing (pad=44px) down to tight (pad=1px)
  const t = Math.max(0, Math.min(1, labelDensity / 100));
  const padX = showAll ? 0 : Math.pow(1 - t, 1.7) * 52 + 1;
  const padY = showAll ? 0 : Math.pow(1 - t, 1.7) * 26 + 0.5;
  const labelCandidates = focusNode
    ? sortedForLabels.filter(n => focusNeighbors.has(n.id))
    : sortedForLabels;

  for (let idx = 0; idx < labelCandidates.length; idx++) {{
    const n = labelCandidates[idx];
    const [sx, sy] = worldToScreen(n.x, n.y);
    if (sx < -60 || sx > W + 60 || sy < -30 || sy > H + 30) continue;
    const r = nodeRadiusPx(n);
    const isFocus = Boolean(focusNode && focusNode.id === n.id);
    if (labelDensity <= 0 && !isFocus) continue;
    const baseFont = isFocus ? 13 : (n.node_class === "Metadata_Category" ? 11.5 : 10.5);
    const fontSize = +(baseFont * labelSizeScale).toFixed(1);
    const weight = (isFocus || n.node_class === "Metadata_Category") ? "600" : "400";
    targetCtx.font = `${{weight}} ${{fontSize}}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    const text = n.label.length > 44 && !isFocus ? n.label.slice(0, 42) + "…" : n.label;
    const tw = targetCtx.measureText(text).width;
    const lx = sx + r + 4, ly = sy;
    const bx1 = lx - padX, by1 = ly - fontSize * 0.65 - padY;
    const bx2 = lx + tw + padX, by2 = ly + fontSize * 0.65 + padY;

    if (!showAll && !isFocus) {{
      let collides = false;
      for (let i = 0; i < boxes.length; i++) {{
        const b = boxes[i];
        if (!(bx2 < b[0] || bx1 > b[2] || by2 < b[1] || by1 > b[3])) {{ collides = true; break; }}
      }}
      if (collides) continue;
      boxes.push([bx1, by1, bx2, by2]);
    }}

    placed.push({{ node: n, text, lx, ly, tw, fontSize, weight, isFocus }});
  }}
  return placed;
}}

function drawScene(targetCtx, scaleFactor, bgFill) {{
  targetCtx.setTransform(scaleFactor, 0, 0, scaleFactor, 0, 0);
  if (bgFill) {{
    targetCtx.fillStyle = bgFill;
    targetCtx.fillRect(0, 0, W, H);
  }} else {{
    targetCtx.clearRect(0, 0, W, H);
  }}

  const focusNode = hovered || selected;
  const focusNeighbors = new Set();
  if (focusNode) {{
    focusNeighbors.add(focusNode.id);
    (adj.get(focusNode.id) || []).forEach(nb => focusNeighbors.add(nb.other.id));
  }}

  // 1. Draw edges (clean straight lines, no arrows)
  const dimAlpha = Math.max(0.04, edgeOpacity * 0.30);
  const hiAlpha = Math.min(0.95, Math.max(0.65, edgeOpacity + 0.35));
  for (let i = 0; i < validEdges.length; i++) {{
    const e = validEdges[i];
    const isHi = focusNode && (e._s.id === focusNode.id || e._t.id === focusNode.id);
    if (focusNode && !isHi) {{
      targetCtx.strokeStyle = `rgba(180,188,200,${{dimAlpha.toFixed(3)}})`;
    }} else if (isHi) {{
      targetCtx.strokeStyle = `rgba(79,144,243,${{hiAlpha.toFixed(3)}})`;
    }} else {{
      targetCtx.strokeStyle = `rgba(160,170,184,${{edgeOpacity.toFixed(3)}})`;
    }}
    const wNorm = maxW > minW ? (e.weight - minW) / (maxW - minW) : 0.5;
    targetCtx.lineWidth = isHi ? (1.2 + wNorm * 2.4) : (0.6 + wNorm * 1.7);
    const [sx, sy] = worldToScreen(e._s.x, e._s.y);
    const [tx, ty] = worldToScreen(e._t.x, e._t.y);
    targetCtx.beginPath();
    targetCtx.moveTo(sx, sy);
    targetCtx.lineTo(tx, ty);
    targetCtx.stroke();
  }}

  // 2. Draw nodes (terms first, documents on top)
  for (let i = 0; i < drawOrder.length; i++) {{
    const n = drawOrder[i];
    const [sx, sy] = worldToScreen(n.x, n.y);
    if (sx < -40 || sx > W + 40 || sy < -40 || sy > H + 40) continue;
    const r = nodeRadiusPx(n);
    const dimmed = focusNode && !focusNeighbors.has(n.id);
    targetCtx.globalAlpha = dimmed ? 0.18 : 1.0;
    targetCtx.beginPath();
    targetCtx.arc(sx, sy, r, 0, Math.PI * 2);
    targetCtx.fillStyle = n._curColor;
    targetCtx.fill();
    targetCtx.lineWidth = (selected && selected.id === n.id) ? 2.5 : (hovered && hovered.id === n.id ? 2 : 0.8);
    targetCtx.strokeStyle = (selected && selected.id === n.id) ? "#111827" : "rgba(255,255,255,0.88)";
    targetCtx.stroke();
  }}
  targetCtx.globalAlpha = 1.0;

  // 3. Draw labels
  const labels = computeVisibleLabels(targetCtx, focusNode, focusNeighbors);
  targetCtx.textBaseline = "middle";
  for (let i = 0; i < labels.length; i++) {{
    const lb = labels[i];
    targetCtx.font = `${{lb.weight}} ${{lb.fontSize}}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    targetCtx.lineWidth = 3;
    targetCtx.strokeStyle = "rgba(255,255,255,0.90)";
    targetCtx.strokeText(lb.text, lb.lx, lb.ly);
    targetCtx.fillStyle = lb.isFocus ? "#111827" : "#1f2937";
    targetCtx.fillText(lb.text, lb.lx, lb.ly);
  }}
}}

function render() {{
  drawScene(ctx, dpr, null);
}}

// Gentle 1-second Label Adjust animation (slowly nudges nodes slightly when their labels overlap, clamped near FA2 positions)
let adjustRafId = null;
function stopLabelAdjust() {{
  if (adjustRafId !== null) {{
    cancelAnimationFrame(adjustRafId);
    adjustRafId = null;
  }}
  labelAdjustBtn.classList.remove("active");
  labelAdjustBtn.textContent = "Label Adjust";
}}

function runLabelAdjust() {{
  if (adjustRafId !== null) {{
    stopLabelAdjust();
    return;
  }}
  const DURATION_MS = 1000;
  const startTime = performance.now();
  const maxDisp = maxSpan * 0.025; // Strictly clamp drift to <= 2.5% of graph span from original FA2 position
  labelAdjustBtn.classList.add("active");
  labelAdjustBtn.textContent = "Adjusting…";

  // Pre-measure label text widths once at current labelSizeScale for smooth 60fps animation
  const labelInfo = GRAPH.nodes.map(n => {{
    const baseFont = n.node_class === "Metadata_Category" ? 11.5 : 10.5;
    const fontSize = +(baseFont * labelSizeScale).toFixed(1);
    const weight = n.node_class === "Metadata_Category" ? "600" : "400";
    ctx.font = `${{weight}} ${{fontSize}}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    const text = n.label.length > 44 ? n.label.slice(0, 42) + "…" : n.label;
    return {{ n, tw: ctx.measureText(text).width, th: fontSize * 1.25 }};
  }});

  function step(now) {{
    const elapsed = now - startTime;
    const progress = Math.min(1, elapsed / DURATION_MS);
    // Slow, smooth cosine decay over 1 second
    const speed = 0.025 * 0.5 * (1 + Math.cos(Math.PI * progress));
    const nCount = labelInfo.length;
    const fx = new Float64Array(nCount);
    const fy = new Float64Array(nCount);

    // Compute current screen-space boxes for nodes + their right-side labels
    const sxArr = new Float64Array(nCount);
    const syArr = new Float64Array(nCount);
    const x1Arr = new Float64Array(nCount);
    const y1Arr = new Float64Array(nCount);
    const x2Arr = new Float64Array(nCount);
    const y2Arr = new Float64Array(nCount);

    for (let i = 0; i < nCount; i++) {{
      const info = labelInfo[i];
      const [sx, sy] = worldToScreen(info.n.x, info.n.y);
      const r = nodeRadiusPx(info.n);
      sxArr[i] = sx;
      syArr[i] = sy;
      x1Arr[i] = sx - r - 1;
      x2Arr[i] = sx + r + 5 + info.tw;
      y1Arr[i] = sy - Math.max(r, info.th * 0.55) - 1;
      y2Arr[i] = sy + Math.max(r, info.th * 0.55) + 1;
    }}

    // Spatial-grid O(N) overlap detection so 60 FPS stays smooth even on 5,000-node networks
    const cellW = 140, cellH = 36;
    const grid = new Map();
    for (let i = 0; i < nCount; i++) {{
      const cx1 = Math.floor(x1Arr[i] / cellW);
      const cx2 = Math.floor(x2Arr[i] / cellW);
      const cy1 = Math.floor(y1Arr[i] / cellH);
      const cy2 = Math.floor(y2Arr[i] / cellH);
      for (let cx = cx1; cx <= cx2; cx++) {{
        for (let cy = cy1; cy <= cy2; cy++) {{
          const key = cx + "," + cy;
          let b = grid.get(key);
          if (!b) {{ b = []; grid.set(key, b); }}
          b.push(i);
        }}
      }}
    }}

    let anyOverlap = false;
    const seenPairs = new Set();
    grid.forEach(bucket => {{
      const blen = bucket.length;
      if (blen < 2) return;
      for (let a = 0; a < blen; a++) {{
        const i = bucket[a];
        for (let b = a + 1; b < blen; b++) {{
          const j = bucket[b];
          const pKey = i < j ? (i * nCount + j) : (j * nCount + i);
          if (seenPairs.has(pKey)) continue;
          seenPairs.add(pKey);
          const ox = Math.min(x2Arr[i], x2Arr[j]) - Math.max(x1Arr[i], x1Arr[j]);
          if (ox <= 0) continue;
          const oy = Math.min(y2Arr[i], y2Arr[j]) - Math.max(y1Arr[i], y1Arr[j]);
          if (oy <= 0) continue;
          anyOverlap = true;
          let dx = sxArr[i] - sxArr[j];
          let dy = syArr[i] - syArr[j];
          if (Math.abs(dx) < 1e-3 && Math.abs(dy) < 1e-3) {{ dx = (i % 2 ? 1 : -1); dy = (j % 2 ? 1 : -1); }}
          if (oy <= ox * 0.85) {{
            const pushY = (dy >= 0 ? 1 : -1) * Math.min(oy * 0.5, 10) * speed;
            const pushX = (dx >= 0 ? 1 : -1) * Math.min(ox * 0.10, 3) * speed;
            fy[i] += pushY; fy[j] -= pushY;
            fx[i] += pushX; fx[j] -= pushX;
          }} else {{
            const pushX = (dx >= 0 ? 1 : -1) * Math.min(ox * 0.30, 8) * speed;
            const pushY = (dy >= 0 ? 1 : -1) * Math.min(oy * 0.25, 6) * speed;
            fx[i] += pushX; fx[j] -= pushX;
            fy[i] += pushY; fy[j] -= pushY;
          }}
        }}
      }}
    }});

    // Apply screen-space nudges back in world coordinates, clamped strictly to maxDisp from (_x0, _y0)
    const invZoom = 1 / Math.max(cam.zoom, 1e-6);
    const stepCapPx = 0.45; // Very gentle per-frame cap so motion stays slow & subtle
    for (let i = 0; i < nCount; i++) {{
      if (fx[i] === 0 && fy[i] === 0) continue;
      const mag = Math.hypot(fx[i], fy[i]);
      const clampMag = mag > stepCapPx ? (stepCapPx / mag) : 1.0;
      const n = labelInfo[i].n;
      let nx = n.x + fx[i] * clampMag * invZoom;
      let ny = n.y - fy[i] * clampMag * invZoom;
      const d0x = nx - n._x0;
      const d0y = ny - n._y0;
      const d0 = Math.hypot(d0x, d0y);
      if (d0 > maxDisp) {{
        const s = maxDisp / d0;
        nx = n._x0 + d0x * s;
        ny = n._y0 + d0y * s;
      }}
      n.x = nx;
      n.y = ny;
    }}

    render();
    if (progress < 1 && anyOverlap) {{
      adjustRafId = requestAnimationFrame(step);
    }} else {{
      stopLabelAdjust();
    }}
  }}
  adjustRafId = requestAnimationFrame(step);
}}

// Export helpers (PNG 2x & SVG vector)
function safeSlug(s) {{
  return String(s || "lexiscape_network").replace(/[^a-zA-Z0-9_-]+/g, "_").replace(/^_+|_+$/g, "") || "lexiscape_network";
}}
function triggerDownload(url, filename) {{
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}}
function escapeXml(str) {{
  return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}}

function exportPNG() {{
  const exportScale = 2;
  const off = document.createElement("canvas");
  off.width = Math.floor(W * exportScale);
  off.height = Math.floor(H * exportScale);
  const offCtx = off.getContext("2d");
  drawScene(offCtx, exportScale, "#ffffff");
  const url = off.toDataURL("image/png");
  triggerDownload(url, safeSlug(GRAPH.title) + ".png");
}}

function exportSVG() {{
  const focusNode = hovered || selected;
  const focusNeighbors = new Set();
  if (focusNode) {{
    focusNeighbors.add(focusNode.id);
    (adj.get(focusNode.id) || []).forEach(nb => focusNeighbors.add(nb.other.id));
  }}
  const dimAlpha = Math.max(0.04, edgeOpacity * 0.30);
  const hiAlpha = Math.min(0.95, Math.max(0.65, edgeOpacity + 0.35));

  const parts = [];
  parts.push(`<?xml version="1.0" encoding="UTF-8"?>`);
  parts.push(`<svg xmlns="http://www.w3.org/2000/svg" width="${{W}}" height="${{H}}" viewBox="0 0 ${{W}} ${{H}}">`);
  parts.push(`<rect width="100%" height="100%" fill="#ffffff"/>`);

  // Edges (clean straight lines, no arrows)
  parts.push(`<g id="edges" stroke-linecap="round">`);
  for (let i = 0; i < validEdges.length; i++) {{
    const e = validEdges[i];
    const isHi = focusNode && (e._s.id === focusNode.id || e._t.id === focusNode.id);
    const stroke = isHi ? "#4F90F3" : "#A0AAB8";
    const alpha = (focusNode && !isHi) ? dimAlpha : (isHi ? hiAlpha : edgeOpacity);
    const wNorm = maxW > minW ? (e.weight - minW) / (maxW - minW) : 0.5;
    const lw = isHi ? (1.2 + wNorm * 2.4) : (0.6 + wNorm * 1.7);
    const [sx, sy] = worldToScreen(e._s.x, e._s.y);
    const [tx, ty] = worldToScreen(e._t.x, e._t.y);
    parts.push(`<line x1="${{sx.toFixed(2)}}" y1="${{sy.toFixed(2)}}" x2="${{tx.toFixed(2)}}" y2="${{ty.toFixed(2)}}" stroke="${{stroke}}" stroke-opacity="${{alpha.toFixed(3)}}" stroke-width="${{lw.toFixed(2)}}"/>`);
  }}
  parts.push(`</g>`);

  // Nodes
  parts.push(`<g id="nodes">`);
  for (let i = 0; i < drawOrder.length; i++) {{
    const n = drawOrder[i];
    const [sx, sy] = worldToScreen(n.x, n.y);
    if (sx < -40 || sx > W + 40 || sy < -40 || sy > H + 40) continue;
    const r = nodeRadiusPx(n);
    const dimmed = focusNode && !focusNeighbors.has(n.id);
    const op = dimmed ? 0.18 : 1.0;
    const strokeCol = (selected && selected.id === n.id) ? "#111827" : "#ffffff";
    const strokeW = (selected && selected.id === n.id) ? 2.5 : 0.8;
    parts.push(`<circle cx="${{sx.toFixed(2)}}" cy="${{sy.toFixed(2)}}" r="${{r.toFixed(2)}}" fill="${{escapeXml(n._curColor)}}" fill-opacity="${{op}}" stroke="${{strokeCol}}" stroke-opacity="0.88" stroke-width="${{strokeW}}"/>`);
  }}
  parts.push(`</g>`);

  // Labels
  const labels = computeVisibleLabels(ctx, focusNode, focusNeighbors);
  parts.push(`<g id="labels" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif">`);
  for (let i = 0; i < labels.length; i++) {{
    const lb = labels[i];
    const fill = lb.isFocus ? "#111827" : "#1f2937";
    parts.push(`<text x="${{lb.lx.toFixed(2)}}" y="${{lb.ly.toFixed(2)}}" font-size="${{lb.fontSize}}" font-weight="${{lb.weight}}" dominant-baseline="central" fill="${{fill}}" stroke="#ffffff" stroke-opacity="0.9" stroke-width="3" paint-order="stroke">${{escapeXml(lb.text)}}</text>`);
  }}
  parts.push(`</g>`);
  parts.push(`</svg>`);

  const blob = new Blob([parts.join("\\n")], {{ type: "image/svg+xml;charset=utf-8" }});
  const url = URL.createObjectURL(blob);
  triggerDownload(url, safeSlug(GRAPH.title) + ".svg");
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}}

function findNodeAt(sx, sy) {{
  for (let i = GRAPH.nodes.length - 1; i >= 0; i--) {{
    const n = GRAPH.nodes[i];
    const [nx, ny] = worldToScreen(n.x, n.y);
    const r = nodeRadiusPx(n) + 3;
    if ((sx - nx) ** 2 + (sy - ny) ** 2 <= r * r) return n;
  }}
  return null;
}}

function openInspector(n) {{
  selected = n;
  if (!n) {{ inspector.style.display = "none"; render(); return; }}
  document.getElementById("inspTitle").textContent = n.label;
  const tbody = document.getElementById("inspAttrs");
  const rows = [["Id", n.id], ["Class", n.node_class === "Metadata_Category" ? "Document / 2nd Partition" : "Term"], ["Degree", n.degree]];
  Object.entries(n.attrs || {{}}).forEach(([k, v]) => {{
    if (k !== "Node_Class" && k !== "Degree" && k !== "Color") rows.push([k, v]);
  }});
  tbody.innerHTML = rows.map(([k, v]) => `<tr><td>${{k}}</td><td>${{v}}</td></tr>`).join("");
  const nbrs = (adj.get(n.id) || []).slice().sort((a, b) => b.weight - a.weight);
  document.getElementById("inspNbrHeader").textContent = `Connected nodes (${{nbrs.length}})`;
  const ul = document.getElementById("inspNbrs");
  ul.innerHTML = "";
  nbrs.forEach(nb => {{
    const li = document.createElement("li");
    li.innerHTML = `<span>${{nb.other.label}}</span><span class="nbr-w">${{nb.weight.toFixed(3)}} (f=${{nb.raw_freq}})</span>`;
    li.onclick = () => {{
      cam.x = nb.other.x; cam.y = nb.other.y;
      openInspector(nb.other);
    }};
    ul.appendChild(li);
  }});
  inspector.style.display = "block";
  render();
}}

// Mouse interactions
let dragging = false, dragMoved = false, lastX = 0, lastY = 0;
canvas.addEventListener("mousedown", e => {{
  dragging = true; dragMoved = false; lastX = e.clientX; lastY = e.clientY;
  canvas.classList.add("dragging");
}});
window.addEventListener("mousemove", e => {{
  if (dragging) {{
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    if (Math.abs(dx) > 2 || Math.abs(dy) > 2) dragMoved = true;
    cam.x -= dx / cam.zoom;
    cam.y += dy / cam.zoom;
    lastX = e.clientX; lastY = e.clientY;
    render();
  }} else {{
    const hit = findNodeAt(e.clientX, e.clientY);
    if (hit !== hovered) {{
      hovered = hit;
      canvas.style.cursor = hit ? "pointer" : "grab";
      render();
    }}
  }}
}});
window.addEventListener("mouseup", e => {{
  if (dragging && !dragMoved && e.target === canvas) {{
    openInspector(findNodeAt(e.clientX, e.clientY));
  }}
  dragging = false;
  canvas.classList.remove("dragging");
}});
canvas.addEventListener("wheel", e => {{
  e.preventDefault();
  const [wx, wy] = screenToWorld(e.clientX, e.clientY);
  let dy = e.deltaY;
  if (e.deltaMode === 1) dy *= 16;
  else if (e.deltaMode === 2) dy *= 120;
  const clamped = Math.max(-80, Math.min(80, dy));
  const factor = Math.exp(-clamped * 0.0018);
  cam.zoom = Math.max(0.01, Math.min(50, cam.zoom * factor));
  const [nx, ny] = worldToScreen(wx, wy);
  cam.x -= (e.clientX - nx) / cam.zoom;
  cam.y += (e.clientY - ny) / cam.zoom;
  render();
}}, {{ passive: false }});

searchBox.addEventListener("change", () => {{
  const q = searchBox.value.trim().toLowerCase();
  if (!q) return;
  const hit = GRAPH.nodes.find(n => n.label.toLowerCase() === q || n.id.toLowerCase() === q)
           || GRAPH.nodes.find(n => n.label.toLowerCase().includes(q));
  if (hit) {{
    cam.x = hit.x; cam.y = hit.y;
    cam.zoom = Math.max(cam.zoom, 3.0 * Math.min(W / spanX, H / spanY));
    openInspector(hit);
  }}
}});
colorBySel.addEventListener("change", () => applyColorBy(colorBySel.value));
nodeSizeSlider.addEventListener("input", () => {{
  nodeSizeScale = parseFloat(nodeSizeSlider.value);
  nodeSizeVal.textContent = nodeSizeScale.toFixed(1) + "×";
  render();
}});
edgeOpacitySlider.addEventListener("input", () => {{
  edgeOpacity = parseFloat(edgeOpacitySlider.value);
  edgeOpacityVal.textContent = Math.round(edgeOpacity * 100) + "%";
  render();
}});
labelDensitySlider.addEventListener("input", () => {{
  labelDensity = parseInt(labelDensitySlider.value, 10);
  labelDensityVal.textContent = labelDensity + "%";
  render();
}});
labelSizeSlider.addEventListener("input", () => {{
  labelSizeScale = parseFloat(labelSizeSlider.value);
  labelSizeVal.textContent = labelSizeScale.toFixed(1) + "×";
  render();
}});
labelAdjustBtn.addEventListener("click", runLabelAdjust);
resetBtn.addEventListener("click", e => {{
  stopLabelAdjust();
  if (e.shiftKey) {{
    GRAPH.nodes.forEach(n => {{ n.x = n._x0; n.y = n._y0; }});
  }}
  fitView();
}});
savePngBtn.addEventListener("click", exportPNG);
saveSvgBtn.addEventListener("click", exportSVG);
document.getElementById("closeInspector").addEventListener("click", () => openInspector(null));
window.addEventListener("resize", resize);

applyColorBy("__default__");
resize();
requestAnimationFrame(resize);
setTimeout(resize, 120);
if (typeof ResizeObserver !== "undefined") {{
  new ResizeObserver(() => resize()).observe(document.body);
}}
</script>
</body>
</html>
"""
    return html_doc


def export_network_to_html(
    nodes_df,
    edges_df,
    filename="network_viewer.html",
    directed=None,
    fa2_scaling_ratio=2.0,
):
    """Writes the self-contained interactive HTML5 Canvas network viewer to disk."""
    parent = os.path.dirname(str(filename))
    if parent:
        os.makedirs(parent, exist_ok=True)

    title = os.path.basename(str(filename)).replace("_network.html", "").replace(".html", "")
    html_doc = build_network_viewer_html(nodes_df, edges_df, title=title, directed=directed)
    with open(filename, "w", encoding="utf-8") as f:
        f.write(html_doc)
    return filename


def render_inline_network_html(
    nodes_df,
    edges_df,
    height=680,
    title="LexiScape Network",
    directed=None,
):
    """
    Returns an IPython.display.HTML iframe embedding the self-contained HTML5 Canvas network viewer
    via srcdoc. Works identically in JupyterLab and Google Colab with zero third-party widgets or CDN calls.
    """
    from IPython.display import HTML

    html_doc = build_network_viewer_html(nodes_df, edges_df, title=title, directed=directed)
    escaped = _html_stdlib.escape(html_doc, quote=True)
    iframe = (
        f'<iframe srcdoc="{escaped}" '
        f'style="width:100%; height:{int(height)}px; border:1px solid #d0d7de; '
        f'border-radius:10px; background:#fafbfc; display:block; margin-top:8px;"></iframe>'
    )
    return HTML(iframe)
