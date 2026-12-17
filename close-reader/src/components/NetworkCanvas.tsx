import React, { useEffect, useMemo, useRef, useState } from "react";
import type { NetworkDataset, NetworkNode } from "../types/lexiscape";

const PALETTE = [
  "#4F90F3", "#E67E22", "#2ECC71", "#9B59B6", "#E74C3C",
  "#1ABC9C", "#F1C40F", "#34495E", "#D35400", "#16A085",
  "#8E44AD", "#C0392B", "#2980B9", "#27AE60", "#7F8C8D",
];

interface RuntimeNode extends NetworkNode {
  _x: number;
  _y: number;
  _x0: number;
  _y0: number;
  _curColor: string;
}

interface RuntimeEdge {
  source: string;
  target: string;
  weight: number;
  rawFreq: number;
  _s: RuntimeNode;
  _t: RuntimeNode;
}

interface NeighborEntry {
  other: RuntimeNode;
  weight: number;
  rawFreq: number;
}

interface LegendEntry {
  label: string;
  color: string;
}

export interface NetworkCanvasProps {
  network: NetworkDataset;
  selectedNodeId: string | null;
  /** Optional second highlighted node (e.g. active neighbor edge focus) */
  pairedNodeId?: string | null;
  /** Incrementing signal to center camera on selectedNodeId */
  panNonce?: number;
  onSelectNode: (node: NetworkNode | null) => void;
}

function safeSlug(s: string): string {
  return String(s || "lexiscape_network").replace(/[^a-zA-Z0-9_-]+/g, "_").replace(/^_+|_+$/g, "") || "lexiscape_network";
}

function escapeXml(str: string): string {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function downloadUrl(url: string, filename: string): void {
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

export const NetworkCanvas: React.FC<NetworkCanvasProps> = ({
  network,
  selectedNodeId,
  pairedNodeId = null,
  panNonce = 0,
  onSelectNode,
}) => {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const [searchValue, setSearchValue] = useState("");
  const [colorBy, setColorBy] = useState("__default__");
  const [nodeSizeScale, setNodeSizeScale] = useState(1.0);
  const [edgeOpacity, setEdgeOpacity] = useState(0.45);
  const [labelDensity, setLabelDensity] = useState(55);
  const [labelSizeScale, setLabelSizeScale] = useState(1.0);
  const [adjusting, setAdjusting] = useState(false);
  const [legendTitle, setLegendTitle] = useState("Partition");
  const [legendItems, setLegendItems] = useState<LegendEntry[]>([]);

  // Build mutable runtime graph structures whenever `network` changes
  const graphRef = useRef<{
    nodes: RuntimeNode[];
    nodeById: Map<string, RuntimeNode>;
    edges: RuntimeEdge[];
    adj: Map<string, NeighborEntry[]>;
    sortedForLabels: RuntimeNode[];
    drawOrder: RuntimeNode[];
    minX: number;
    maxX: number;
    minY: number;
    maxY: number;
    spanX: number;
    spanY: number;
    maxSpan: number;
    minW: number;
    maxW: number;
    minNodeSz: number;
    maxNodeSz: number;
  } | null>(null);

  const camRef = useRef({ x: 0, y: 0, zoom: 1 });
  const sizeRef = useRef({ w: 800, h: 600, dpr: 1 });
  const hoveredRef = useRef<RuntimeNode | null>(null);
  const selectedIdRef = useRef<string | null>(selectedNodeId);
  const pairedIdRef = useRef<string | null>(pairedNodeId);
  const onSelectNodeRef = useRef(onSelectNode);
  const visibleLabelsRef = useRef<
    { node: RuntimeNode; x1: number; y1: number; x2: number; y2: number }[]
  >([]);
  const adjustRafRef = useRef<number | null>(null);

  const settingsRef = useRef({
    nodeSizeScale,
    edgeOpacity,
    labelDensity,
    labelSizeScale,
  });
  settingsRef.current = { nodeSizeScale, edgeOpacity, labelDensity, labelSizeScale };
  selectedIdRef.current = selectedNodeId;
  pairedIdRef.current = pairedNodeId;
  onSelectNodeRef.current = onSelectNode;

  const datalistOptions = useMemo(
    () =>
      [...network.nodes]
        .sort((a, b) => b.degree - a.degree)
        .map((n) => n.label),
    [network]
  );

  // Initialize graph model when network changes
  useEffect(() => {
    setColorBy("__default__");
    setSearchValue("");
    if (adjustRafRef.current !== null) {
      cancelAnimationFrame(adjustRafRef.current);
      adjustRafRef.current = null;
      setAdjusting(false);
    }

    const nodes: RuntimeNode[] = network.nodes.map((n) => ({
      ...n,
      _x: n.x,
      _y: n.y,
      _x0: n.x,
      _y0: n.y,
      _curColor: n.color,
    }));
    const nodeById = new Map<string, RuntimeNode>();
    const adj = new Map<string, NeighborEntry[]>();
    for (const n of nodes) {
      nodeById.set(n.id, n);
      adj.set(n.id, []);
    }

    const edges: RuntimeEdge[] = [];
    for (const e of network.edges) {
      const s = nodeById.get(e.source);
      const t = nodeById.get(e.target);
      if (!s || !t) continue;
      edges.push({ source: e.source, target: e.target, weight: e.weight, rawFreq: e.rawFreq, _s: s, _t: t });
      adj.get(s.id)!.push({ other: t, weight: e.weight, rawFreq: e.rawFreq });
      adj.get(t.id)!.push({ other: s, weight: e.weight, rawFreq: e.rawFreq });
    }

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const n of nodes) {
      if (n._x < minX) minX = n._x;
      if (n._x > maxX) maxX = n._x;
      if (n._y < minY) minY = n._y;
      if (n._y > maxY) maxY = n._y;
    }
    if (!Number.isFinite(minX)) {
      minX = -100; maxX = 100; minY = -100; maxY = 100;
    }
    const spanX = Math.max(maxX - minX, 1);
    const spanY = Math.max(maxY - minY, 1);
    const maxSpan = Math.max(spanX, spanY);

    const weights = edges.map((e) => e.weight);
    const minW = weights.length ? Math.min(...weights) : 0;
    const maxW = weights.length ? Math.max(...weights) : 1;
    const sizes = nodes.map((n) => n.size);
    const minNodeSz = sizes.length ? Math.min(...sizes) : 20;
    const maxNodeSz = sizes.length ? Math.max(...sizes) : 40;

    const sortedForLabels = [...nodes].sort(
      (a, b) =>
        (b.nodeClass === "Metadata_Category" ? 1 : 0) - (a.nodeClass === "Metadata_Category" ? 1 : 0) ||
        b.size - a.size ||
        b.degree - a.degree
    );
    const drawOrder = [...nodes].sort(
      (a, b) =>
        (a.nodeClass === "Metadata_Category" ? 1 : 0) - (b.nodeClass === "Metadata_Category" ? 1 : 0)
    );

    graphRef.current = {
      nodes,
      nodeById,
      edges,
      adj,
      sortedForLabels,
      drawOrder,
      minX,
      maxX,
      minY,
      maxY,
      spanX,
      spanY,
      maxSpan,
      minW,
      maxW,
      minNodeSz,
      maxNodeSz,
    };
  }, [network]);

  // Helper coordinate transforms
  const worldToScreen = (wx: number, wy: number): [number, number] => {
    const cam = camRef.current;
    const { w, h } = sizeRef.current;
    return [(wx - cam.x) * cam.zoom + w / 2, -(wy - cam.y) * cam.zoom + h / 2];
  };

  const screenToWorld = (sx: number, sy: number): [number, number] => {
    const cam = camRef.current;
    const { w, h } = sizeRef.current;
    return [(sx - w / 2) / cam.zoom + cam.x, -((sy - h / 2) / cam.zoom) + cam.y];
  };

  const nodeRadiusPx = (n: RuntimeNode): number => {
    const g = graphRef.current;
    if (!g) return 5;
    const base = g.maxNodeSz > g.minNodeSz ? (n.size - g.minNodeSz) / (g.maxNodeSz - g.minNodeSz) : 0.5;
    const r =
      (2.75 + base * 3.25) *
      Math.pow(Math.max(0.25, Math.min(3.5, (camRef.current.zoom * g.maxSpan) / 900)), 0.35) *
      settingsRef.current.nodeSizeScale;
    return Math.max(1.5, Math.min(32, r));
  };

  const computeVisibleLabels = (
    targetCtx: CanvasRenderingContext2D,
    focusNode: RuntimeNode | null,
    focusNeighbors: Set<string>
  ) => {
    const g = graphRef.current;
    if (!g) return [];
    const { labelDensity: ld, labelSizeScale: ls } = settingsRef.current;
    const { w, h } = sizeRef.current;
    const placed: {
      node: RuntimeNode;
      text: string;
      lx: number;
      ly: number;
      tw: number;
      fontSize: number;
      weight: string;
      isFocus: boolean;
    }[] = [];
    if (ld <= 0 && !focusNode) return placed;

    const boxes: [number, number, number, number][] = [];
    const showAll = ld >= 100;
    const t = Math.max(0, Math.min(1, ld / 100));
    const padX = showAll ? 0 : Math.pow(1 - t, 1.7) * 52 + 1;
    const padY = showAll ? 0 : Math.pow(1 - t, 1.7) * 26 + 0.5;
    const candidates = focusNode
      ? g.sortedForLabels.filter((n) => focusNeighbors.has(n.id))
      : g.sortedForLabels;

    for (let idx = 0; idx < candidates.length; idx++) {
      const n = candidates[idx];
      const [sx, sy] = worldToScreen(n._x, n._y);
      if (sx < -60 || sx > w + 60 || sy < -30 || sy > h + 30) continue;
      const r = nodeRadiusPx(n);
      const isFocus = Boolean(
        (focusNode && focusNode.id === n.id) || (pairedIdRef.current && pairedIdRef.current === n.id)
      );
      if (ld <= 0 && !isFocus) continue;
      const baseFont = isFocus ? 13 : n.nodeClass === "Metadata_Category" ? 11.5 : 10.5;
      const fontSize = Number((baseFont * ls).toFixed(1));
      const weight = isFocus || n.nodeClass === "Metadata_Category" ? "600" : "400";
      targetCtx.font = `${weight} ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
      const text = n.label.length > 44 && !isFocus ? n.label.slice(0, 42) + "…" : n.label;
      const tw = targetCtx.measureText(text).width;
      const lx = sx + r + 4;
      const ly = sy;
      const bx1 = lx - padX;
      const by1 = ly - fontSize * 0.65 - padY;
      const bx2 = lx + tw + padX;
      const by2 = ly + fontSize * 0.65 + padY;

      if (!showAll && !isFocus) {
        let collides = false;
        for (let i = 0; i < boxes.length; i++) {
          const b = boxes[i];
          if (!(bx2 < b[0] || bx1 > b[2] || by2 < b[1] || by1 > b[3])) {
            collides = true;
            break;
          }
        }
        if (collides) continue;
        boxes.push([bx1, by1, bx2, by2]);
      }

      placed.push({ node: n, text, lx, ly, tw, fontSize, weight, isFocus });
    }
    return placed;
  };

  const drawScene = (targetCtx: CanvasRenderingContext2D, scaleFactor: number, bgFill: string | null) => {
    const g = graphRef.current;
    if (!g) return;
    const { w, h } = sizeRef.current;
    const { edgeOpacity: eo } = settingsRef.current;

    targetCtx.setTransform(scaleFactor, 0, 0, scaleFactor, 0, 0);
    if (bgFill) {
      targetCtx.fillStyle = bgFill;
      targetCtx.fillRect(0, 0, w, h);
    } else {
      targetCtx.clearRect(0, 0, w, h);
    }

    const selectedNode = selectedIdRef.current ? g.nodeById.get(selectedIdRef.current) || null : null;
    const focusNode = hoveredRef.current || selectedNode;
    const focusNeighbors = new Set<string>();
    if (focusNode) {
      focusNeighbors.add(focusNode.id);
      for (const nb of g.adj.get(focusNode.id) || []) {
        focusNeighbors.add(nb.other.id);
      }
    }
    if (pairedIdRef.current) {
      focusNeighbors.add(pairedIdRef.current);
    }

    const dimAlpha = Math.max(0.04, eo * 0.3);
    const hiAlpha = Math.min(0.95, Math.max(0.65, eo + 0.35));

    // 1. Edges (clean straight lines, no arrows)
    for (let i = 0; i < g.edges.length; i++) {
      const e = g.edges[i];
      const isPairedEdge =
        selectedNode &&
        pairedIdRef.current &&
        ((e._s.id === selectedNode.id && e._t.id === pairedIdRef.current) ||
          (e._t.id === selectedNode.id && e._s.id === pairedIdRef.current));
      const isHi = focusNode && (e._s.id === focusNode.id || e._t.id === focusNode.id);

      if (isPairedEdge) {
        targetCtx.strokeStyle = "rgba(234, 88, 12, 0.95)";
      } else if (focusNode && !isHi) {
        targetCtx.strokeStyle = `rgba(180,188,200,${dimAlpha.toFixed(3)})`;
      } else if (isHi) {
        targetCtx.strokeStyle = `rgba(79,144,243,${hiAlpha.toFixed(3)})`;
      } else {
        targetCtx.strokeStyle = `rgba(160,170,184,${eo.toFixed(3)})`;
      }
      const wNorm = g.maxW > g.minW ? (e.weight - g.minW) / (g.maxW - g.minW) : 0.5;
      targetCtx.lineWidth = isPairedEdge ? 3.2 : isHi ? 1.2 + wNorm * 2.4 : 0.6 + wNorm * 1.7;
      const [sx, sy] = worldToScreen(e._s._x, e._s._y);
      const [tx, ty] = worldToScreen(e._t._x, e._t._y);
      targetCtx.beginPath();
      targetCtx.moveTo(sx, sy);
      targetCtx.lineTo(tx, ty);
      targetCtx.stroke();
    }

    // 2. Nodes (terms first, 2nd partition on top)
    for (let i = 0; i < g.drawOrder.length; i++) {
      const n = g.drawOrder[i];
      const [sx, sy] = worldToScreen(n._x, n._y);
      if (sx < -40 || sx > w + 40 || sy < -40 || sy > h + 40) continue;
      const r = nodeRadiusPx(n);
      const dimmed = focusNode && !focusNeighbors.has(n.id);
      targetCtx.globalAlpha = dimmed ? 0.18 : 1.0;
      targetCtx.beginPath();
      targetCtx.arc(sx, sy, r, 0, Math.PI * 2);
      targetCtx.fillStyle = n._curColor;
      targetCtx.fill();

      const isSelected = selectedNode && selectedNode.id === n.id;
      const isPaired = pairedIdRef.current === n.id;
      const isHovered = hoveredRef.current && hoveredRef.current.id === n.id;
      targetCtx.lineWidth = isSelected || isPaired ? 2.6 : isHovered ? 2 : 0.8;
      targetCtx.strokeStyle = isPaired
        ? "#ea580c"
        : isSelected
          ? "#111827"
          : "rgba(255,255,255,0.88)";
      targetCtx.stroke();
    }
    targetCtx.globalAlpha = 1.0;

    // 3. Labels
    const labels = computeVisibleLabels(targetCtx, focusNode, focusNeighbors);
    if (!bgFill) {
      // Cache onscreen label hitboxes so clicking a node's label selects it too
      visibleLabelsRef.current = labels.map((lb) => ({
        node: lb.node,
        x1: lb.lx - 3,
        y1: lb.ly - lb.fontSize * 0.72,
        x2: lb.lx + lb.tw + 4,
        y2: lb.ly + lb.fontSize * 0.72,
      }));
    }
    targetCtx.textBaseline = "middle";
    for (let i = 0; i < labels.length; i++) {
      const lb = labels[i];
      targetCtx.font = `${lb.weight} ${lb.fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
      targetCtx.lineWidth = 3;
      targetCtx.strokeStyle = "rgba(255,255,255,0.90)";
      targetCtx.strokeText(lb.text, lb.lx, lb.ly);
      targetCtx.fillStyle = lb.isFocus ? "#111827" : "#1f2937";
      targetCtx.fillText(lb.text, lb.lx, lb.ly);
    }
  };

  const render = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    drawScene(ctx, sizeRef.current.dpr, null);
  };

  const fitView = () => {
    const g = graphRef.current;
    if (!g) return;
    const { w, h } = sizeRef.current;
    const pad = 64;
    camRef.current = {
      x: (g.minX + g.maxX) / 2,
      y: (g.minY + g.maxY) / 2,
      zoom: Math.max(0.01, Math.min((w - 2 * pad) / g.spanX, (h - 2 * pad) / g.spanY)),
    };
    render();
  };

  // Apply Color-By and update legend
  useEffect(() => {
    const g = graphRef.current;
    if (!g) return;
    if (colorBy === "__default__") {
      for (const n of g.nodes) n._curColor = n.color;
      const docNode = g.nodes.find((n) => n.nodeClass === "Metadata_Category");
      const termNode = g.nodes.find((n) => n.nodeClass !== "Metadata_Category");
      const docCount = g.nodes.filter((n) => n.nodeClass === "Metadata_Category").length;
      const termCount = g.nodes.length - docCount;
      setLegendTitle("Partition");
      const items: LegendEntry[] = [];
      if (docCount > 0) {
        items.push({
          label: `${network.inferredPrimaryCol ? `${network.inferredPrimaryCol} / 2nd Partition` : "Document / 2nd Partition"} (${docCount})`,
          color: docNode ? docNode.color : "#4F90F3",
        });
      }
      items.push({ label: `Term (${termCount})`, color: termNode ? termNode.color : "#AAAAAA" });
      setLegendItems(items);
    } else {
      const vals = Array.from(
        new Set(
          g.nodes
            .map((n) => n.attrs[colorBy])
            .filter((v) => v !== undefined && v !== null && String(v).trim() !== "")
            .map((v) => String(v))
        )
      ).sort();
      const cmap = new Map<string, string>();
      vals.forEach((v, i) => cmap.set(v, PALETTE[i % PALETTE.length]));
      for (const n of g.nodes) {
        const v = n.attrs[colorBy];
        n._curColor = v !== undefined && v !== null && cmap.has(String(v)) ? cmap.get(String(v))! : "#D1D5DB";
      }
      setLegendTitle(colorBy);
      setLegendItems([
        ...vals.map((v) => ({ label: v, color: cmap.get(v)! })),
        { label: "Other / N/A", color: "#D1D5DB" },
      ]);
    }
    render();
  }, [colorBy, network]);

  // Re-render when sliders or selection change
  useEffect(() => {
    render();
  }, [nodeSizeScale, edgeOpacity, labelDensity, labelSizeScale, selectedNodeId, pairedNodeId]);

  // Pan camera smoothly to selected node when panNonce bumps
  useEffect(() => {
    if (!panNonce || !selectedNodeId || !graphRef.current) return;
    const node = graphRef.current.nodeById.get(selectedNodeId);
    if (!node) return;
    camRef.current.x = node._x;
    camRef.current.y = node._y;
    render();
  }, [panNonce, selectedNodeId]);

  // Resize observer on container
  useEffect(() => {
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    if (!wrap || !canvas) return;
    let firstFit = true;

    const handleResize = () => {
      const rect = wrap.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const dpr = window.devicePixelRatio || 1;
      sizeRef.current = { w: rect.width, h: rect.height, dpr };
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
      if (firstFit) {
        firstFit = false;
        fitView();
      } else {
        // Keep selected node inside visible viewport if the side panel just narrowed the canvas
        if (selectedIdRef.current && graphRef.current) {
          const sel = graphRef.current.nodeById.get(selectedIdRef.current);
          if (sel) {
            const [sx, sy] = worldToScreen(sel._x, sel._y);
            if (sx < 40 || sx > rect.width - 40 || sy < 40 || sy > rect.height - 40) {
              camRef.current.x = sel._x;
              camRef.current.y = sel._y;
            }
          }
        }
        render();
      }
    };

    handleResize();
    const ro = new ResizeObserver(handleResize);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [network]);

  // Mouse pan, zoom, hover, and click hit-testing (stable listeners via refs)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let dragging = false;
    let dragMoved = false;
    let downClientX = 0;
    let downClientY = 0;
    let downLocalX = 0;
    let downLocalY = 0;
    let lastX = 0;
    let lastY = 0;

    const findNodeAt = (sx: number, sy: number): RuntimeNode | null => {
      const g = graphRef.current;
      if (!g) return null;

      // 1. Check node circles (top-to-bottom matching reverse drawOrder) with generous click radius
      let bestNode: RuntimeNode | null = null;
      let bestDistSq = Infinity;
      for (let i = g.drawOrder.length - 1; i >= 0; i--) {
        const n = g.drawOrder[i];
        const [nx, ny] = worldToScreen(n._x, n._y);
        const r = Math.max(nodeRadiusPx(n) + 7, 11);
        const dSq = (sx - nx) ** 2 + (sy - ny) ** 2;
        if (dSq <= r * r && dSq < bestDistSq) {
          bestDistSq = dSq;
          bestNode = n;
        }
      }
      if (bestNode) return bestNode;

      // 2. Check visible node label boxes so clicking a node's text label also selects it
      const labelBoxes = visibleLabelsRef.current;
      for (let i = labelBoxes.length - 1; i >= 0; i--) {
        const lb = labelBoxes[i];
        if (sx >= lb.x1 && sx <= lb.x2 && sy >= lb.y1 && sy <= lb.y2) {
          return lb.node;
        }
      }
      return null;
    };

    const getLocalCoords = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      return { x: e.clientX - rect.left, y: e.clientY - rect.top };
    };

    const onMouseDown = (e: MouseEvent) => {
      if (e.button !== 0) return;
      const local = getLocalCoords(e);
      dragging = true;
      dragMoved = false;
      downClientX = e.clientX;
      downClientY = e.clientY;
      downLocalX = local.x;
      downLocalY = local.y;
      lastX = e.clientX;
      lastY = e.clientY;
      canvas.style.cursor = "grabbing";
    };

    const onMouseMove = (e: MouseEvent) => {
      if (dragging) {
        if (!dragMoved) {
          if (Math.hypot(e.clientX - downClientX, e.clientY - downClientY) <= 6) {
            return;
          }
          dragMoved = true;
          lastX = downClientX;
          lastY = downClientY;
        }
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        camRef.current.x -= dx / camRef.current.zoom;
        camRef.current.y += dy / camRef.current.zoom;
        lastX = e.clientX;
        lastY = e.clientY;
        render();
      } else if (e.target === canvas) {
        const { x, y } = getLocalCoords(e);
        const hit = findNodeAt(x, y);
        if (hit !== hoveredRef.current) {
          hoveredRef.current = hit;
          canvas.style.cursor = hit ? "pointer" : "grab";
          render();
        }
      }
    };

    const onMouseUp = (e: MouseEvent) => {
      if (!dragging) return;
      const wasDrag = dragMoved;
      dragging = false;
      dragMoved = false;
      if (!wasDrag) {
        const upLocal = getLocalCoords(e);
        const hit = findNodeAt(downLocalX, downLocalY) || findNodeAt(upLocal.x, upLocal.y);
        onSelectNodeRef.current(hit);
      }
      canvas.style.cursor = hoveredRef.current ? "pointer" : "grab";
    };

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const { x, y } = getLocalCoords(e);
      const [wx, wy] = screenToWorld(x, y);
      let dy = e.deltaY;
      if (e.deltaMode === 1) dy *= 16;
      else if (e.deltaMode === 2) dy *= 120;
      const clamped = Math.max(-80, Math.min(80, dy));
      const factor = Math.exp(-clamped * 0.0018);
      camRef.current.zoom = Math.max(0.01, Math.min(50, camRef.current.zoom * factor));
      const [nx, ny] = worldToScreen(wx, wy);
      camRef.current.x -= (x - nx) / camRef.current.zoom;
      camRef.current.y += (y - ny) / camRef.current.zoom;
      render();
    };

    canvas.addEventListener("mousedown", onMouseDown);
    window.addEventListener("mousemove", onMouseMove);
    window.addEventListener("mouseup", onMouseUp);
    canvas.addEventListener("wheel", onWheel, { passive: false });

    return () => {
      canvas.removeEventListener("mousedown", onMouseDown);
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("mouseup", onMouseUp);
      canvas.removeEventListener("wheel", onWheel);
    };
  }, []);

  // 1-second gentle spatial-grid Label Adjust (exact port of network.py)
  const stopLabelAdjust = () => {
    if (adjustRafRef.current !== null) {
      cancelAnimationFrame(adjustRafRef.current);
      adjustRafRef.current = null;
    }
    setAdjusting(false);
  };

  const runLabelAdjust = () => {
    if (adjustRafRef.current !== null) {
      stopLabelAdjust();
      return;
    }
    const g = graphRef.current;
    const ctx = canvasRef.current?.getContext("2d");
    if (!g || !ctx) return;

    const DURATION_MS = 1000;
    const startTime = performance.now();
    const maxDisp = g.maxSpan * 0.025;
    setAdjusting(true);

    const ls = settingsRef.current.labelSizeScale;
    const labelInfo = g.nodes.map((n) => {
      const baseFont = n.nodeClass === "Metadata_Category" ? 11.5 : 10.5;
      const fontSize = Number((baseFont * ls).toFixed(1));
      const weight = n.nodeClass === "Metadata_Category" ? "600" : "400";
      ctx.font = `${weight} ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
      const text = n.label.length > 44 ? n.label.slice(0, 42) + "…" : n.label;
      return { n, tw: ctx.measureText(text).width, th: fontSize * 1.25 };
    });

    const step = (now: number) => {
      const elapsed = now - startTime;
      const progress = Math.min(1, elapsed / DURATION_MS);
      const speed = 0.025 * 0.5 * (1 + Math.cos(Math.PI * progress));
      const nCount = labelInfo.length;
      const fx = new Float64Array(nCount);
      const fy = new Float64Array(nCount);
      const sxArr = new Float64Array(nCount);
      const syArr = new Float64Array(nCount);
      const x1Arr = new Float64Array(nCount);
      const y1Arr = new Float64Array(nCount);
      const x2Arr = new Float64Array(nCount);
      const y2Arr = new Float64Array(nCount);

      for (let i = 0; i < nCount; i++) {
        const info = labelInfo[i];
        const [sx, sy] = worldToScreen(info.n._x, info.n._y);
        const r = nodeRadiusPx(info.n);
        sxArr[i] = sx;
        syArr[i] = sy;
        x1Arr[i] = sx - r - 1;
        x2Arr[i] = sx + r + 5 + info.tw;
        y1Arr[i] = sy - Math.max(r, info.th * 0.55) - 1;
        y2Arr[i] = sy + Math.max(r, info.th * 0.55) + 1;
      }

      const cellW = 140;
      const cellH = 36;
      const grid = new Map<string, number[]>();
      for (let i = 0; i < nCount; i++) {
        const cx1 = Math.floor(x1Arr[i] / cellW);
        const cx2 = Math.floor(x2Arr[i] / cellW);
        const cy1 = Math.floor(y1Arr[i] / cellH);
        const cy2 = Math.floor(y2Arr[i] / cellH);
        for (let cx = cx1; cx <= cx2; cx++) {
          for (let cy = cy1; cy <= cy2; cy++) {
            const key = `${cx},${cy}`;
            let b = grid.get(key);
            if (!b) {
              b = [];
              grid.set(key, b);
            }
            b.push(i);
          }
        }
      }

      let anyOverlap = false;
      const seenPairs = new Set<number>();
      grid.forEach((bucket) => {
        const blen = bucket.length;
        if (blen < 2) return;
        for (let a = 0; a < blen; a++) {
          const i = bucket[a];
          for (let b = a + 1; b < blen; b++) {
            const j = bucket[b];
            const pKey = i < j ? i * nCount + j : j * nCount + i;
            if (seenPairs.has(pKey)) continue;
            seenPairs.add(pKey);
            const ox = Math.min(x2Arr[i], x2Arr[j]) - Math.max(x1Arr[i], x1Arr[j]);
            if (ox <= 0) continue;
            const oy = Math.min(y2Arr[i], y2Arr[j]) - Math.max(y1Arr[i], y1Arr[j]);
            if (oy <= 0) continue;
            anyOverlap = true;
            let dx = sxArr[i] - sxArr[j];
            let dy = syArr[i] - syArr[j];
            if (Math.abs(dx) < 1e-3 && Math.abs(dy) < 1e-3) {
              dx = i % 2 ? 1 : -1;
              dy = j % 2 ? 1 : -1;
            }
            if (oy <= ox * 0.85) {
              const pushY = (dy >= 0 ? 1 : -1) * Math.min(oy * 0.5, 10) * speed;
              const pushX = (dx >= 0 ? 1 : -1) * Math.min(ox * 0.1, 3) * speed;
              fy[i] += pushY;
              fy[j] -= pushY;
              fx[i] += pushX;
              fx[j] -= pushX;
            } else {
              const pushX = (dx >= 0 ? 1 : -1) * Math.min(ox * 0.3, 8) * speed;
              const pushY = (dy >= 0 ? 1 : -1) * Math.min(oy * 0.25, 6) * speed;
              fx[i] += pushX;
              fx[j] -= pushX;
              fy[i] += pushY;
              fy[j] -= pushY;
            }
          }
        }
      });

      const invZoom = 1 / Math.max(camRef.current.zoom, 1e-6);
      const stepCapPx = 0.45;
      for (let i = 0; i < nCount; i++) {
        if (fx[i] === 0 && fy[i] === 0) continue;
        const mag = Math.hypot(fx[i], fy[i]);
        const clampMag = mag > stepCapPx ? stepCapPx / mag : 1.0;
        const n = labelInfo[i].n;
        let nx = n._x + fx[i] * clampMag * invZoom;
        let ny = n._y - fy[i] * clampMag * invZoom;
        const d0x = nx - n._x0;
        const d0y = ny - n._y0;
        const d0 = Math.hypot(d0x, d0y);
        if (d0 > maxDisp) {
          const s = maxDisp / d0;
          nx = n._x0 + d0x * s;
          ny = n._y0 + d0y * s;
        }
        n._x = nx;
        n._y = ny;
      }

      render();
      if (progress < 1 && anyOverlap) {
        adjustRafRef.current = requestAnimationFrame(step);
      } else {
        stopLabelAdjust();
      }
    };
    adjustRafRef.current = requestAnimationFrame(step);
  };

  const handleReset = (e: React.MouseEvent) => {
    stopLabelAdjust();
    if (e.shiftKey && graphRef.current) {
      for (const n of graphRef.current.nodes) {
        n._x = n._x0;
        n._y = n._y0;
      }
    }
    fitView();
  };

  const handleSearchCommit = (raw: string) => {
    setSearchValue(raw);
    const q = raw.trim().toLowerCase();
    const g = graphRef.current;
    if (!q || !g) return;
    const hit =
      g.nodes.find((n) => n.label.toLowerCase() === q || n.id.toLowerCase() === q) ||
      g.nodes.find((n) => n.label.toLowerCase().includes(q));
    if (hit) {
      const { w, h } = sizeRef.current;
      camRef.current.x = hit._x;
      camRef.current.y = hit._y;
      camRef.current.zoom = Math.max(
        camRef.current.zoom,
        3.0 * Math.min(w / g.spanX, h / g.spanY)
      );
      onSelectNode(hit);
      render();
    }
  };

  const exportPNG = () => {
    const { w, h } = sizeRef.current;
    const exportScale = 2;
    const off = document.createElement("canvas");
    off.width = Math.floor(w * exportScale);
    off.height = Math.floor(h * exportScale);
    const offCtx = off.getContext("2d");
    if (!offCtx) return;
    drawScene(offCtx, exportScale, "#ffffff");
    downloadUrl(off.toDataURL("image/png"), `${safeSlug(network.title)}.png`);
  };

  const exportSVG = () => {
    const g = graphRef.current;
    const ctx = canvasRef.current?.getContext("2d");
    if (!g || !ctx) return;
    const { w, h } = sizeRef.current;
    const { edgeOpacity: eo } = settingsRef.current;
    const selectedNode = selectedIdRef.current ? g.nodeById.get(selectedIdRef.current) || null : null;
    const focusNode = hoveredRef.current || selectedNode;
    const focusNeighbors = new Set<string>();
    if (focusNode) {
      focusNeighbors.add(focusNode.id);
      for (const nb of g.adj.get(focusNode.id) || []) focusNeighbors.add(nb.other.id);
    }
    const dimAlpha = Math.max(0.04, eo * 0.3);
    const hiAlpha = Math.min(0.95, Math.max(0.65, eo + 0.35));

    const parts: string[] = [
      `<?xml version="1.0" encoding="UTF-8"?>`,
      `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">`,
      `<rect width="100%" height="100%" fill="#ffffff"/>`,
      `<g id="edges" stroke-linecap="round">`,
    ];

    for (const e of g.edges) {
      const isHi = focusNode && (e._s.id === focusNode.id || e._t.id === focusNode.id);
      const stroke = isHi ? "#4F90F3" : "#A0AAB8";
      const alpha = focusNode && !isHi ? dimAlpha : isHi ? hiAlpha : eo;
      const wNorm = g.maxW > g.minW ? (e.weight - g.minW) / (g.maxW - g.minW) : 0.5;
      const lw = isHi ? 1.2 + wNorm * 2.4 : 0.6 + wNorm * 1.7;
      const [sx, sy] = worldToScreen(e._s._x, e._s._y);
      const [tx, ty] = worldToScreen(e._t._x, e._t._y);
      parts.push(
        `<line x1="${sx.toFixed(2)}" y1="${sy.toFixed(2)}" x2="${tx.toFixed(2)}" y2="${ty.toFixed(2)}" stroke="${stroke}" stroke-opacity="${alpha.toFixed(3)}" stroke-width="${lw.toFixed(2)}"/>`
      );
    }
    parts.push(`</g><g id="nodes">`);

    for (const n of g.drawOrder) {
      const [sx, sy] = worldToScreen(n._x, n._y);
      if (sx < -40 || sx > w + 40 || sy < -40 || sy > h + 40) continue;
      const r = nodeRadiusPx(n);
      const dimmed = focusNode && !focusNeighbors.has(n.id);
      const op = dimmed ? 0.18 : 1.0;
      const isSel = selectedNode && selectedNode.id === n.id;
      parts.push(
        `<circle cx="${sx.toFixed(2)}" cy="${sy.toFixed(2)}" r="${r.toFixed(2)}" fill="${escapeXml(n._curColor)}" fill-opacity="${op}" stroke="${isSel ? "#111827" : "#ffffff"}" stroke-opacity="0.88" stroke-width="${isSel ? 2.5 : 0.8}"/>`
      );
    }
    parts.push(`</g><g id="labels" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif">`);

    const labels = computeVisibleLabels(ctx, focusNode, focusNeighbors);
    for (const lb of labels) {
      parts.push(
        `<text x="${lb.lx.toFixed(2)}" y="${lb.ly.toFixed(2)}" font-size="${lb.fontSize}" font-weight="${lb.weight}" dominant-baseline="central" fill="${lb.isFocus ? "#111827" : "#1f2937"}" stroke="#ffffff" stroke-opacity="0.9" stroke-width="3" paint-order="stroke">${escapeXml(lb.text)}</text>`
      );
    }
    parts.push(`</g></svg>`);

    const blob = new Blob([parts.join("\n")], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    downloadUrl(url, `${safeSlug(network.title)}.svg`);
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  };

  return (
    <div className="graph-canvas-wrap" ref={wrapRef}>
      {/* Floating ForceAtlas2 Toolbar */}
      <div className="graph-toolbar">
        <input
          type="text"
          value={searchValue}
          onChange={(e) => {
            const val = e.target.value;
            setSearchValue(val);
            const q = val.trim().toLowerCase();
            if (q && graphRef.current?.nodes.some((n) => n.label.toLowerCase() === q)) {
              handleSearchCommit(val);
            }
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter") handleSearchCommit(searchValue);
          }}
          placeholder="Search node…"
          list="ls-graph-node-labels"
          className="graph-search-input"
        />
        <datalist id="ls-graph-node-labels">
          {datalistOptions.map((lbl, idx) => (
            <option key={`${lbl}-${idx}`} value={lbl} />
          ))}
        </datalist>

        <select
          className="select-sm"
          value={colorBy}
          onChange={(e) => setColorBy(e.target.value)}
          title="Color nodes by attribute"
        >
          <option value="__default__">Color: Partition</option>
          {network.colorByCols.map((col) => (
            <option key={col} value={col}>
              Color: {col}
            </option>
          ))}
        </select>

        <span className="graph-tb-sep" />

        <label className="graph-ctrl" title="Scale node diameters">
          Nodes
          <input
            type="range"
            min="0.4"
            max="2.5"
            step="0.05"
            value={nodeSizeScale}
            onChange={(e) => setNodeSizeScale(parseFloat(e.target.value))}
          />
          <span className="graph-ctrl-val">{nodeSizeScale.toFixed(1)}×</span>
        </label>

        <label className="graph-ctrl" title="Adjust edge line opacity">
          Edges
          <input
            type="range"
            min="0.05"
            max="1.0"
            step="0.05"
            value={edgeOpacity}
            onChange={(e) => setEdgeOpacity(parseFloat(e.target.value))}
          />
          <span className="graph-ctrl-val">{Math.round(edgeOpacity * 100)}%</span>
        </label>

        <label className="graph-ctrl" title="Label placement density">
          Labels
          <input
            type="range"
            min="0"
            max="100"
            step="1"
            value={labelDensity}
            onChange={(e) => setLabelDensity(parseInt(e.target.value, 10))}
          />
          <span className="graph-ctrl-val">{labelDensity}%</span>
        </label>

        <label className="graph-ctrl" title="Scale label font size">
          Size
          <input
            type="range"
            min="0.6"
            max="2.0"
            step="0.05"
            value={labelSizeScale}
            onChange={(e) => setLabelSizeScale(parseFloat(e.target.value))}
          />
          <span className="graph-ctrl-val">{labelSizeScale.toFixed(1)}×</span>
        </label>

        <span className="graph-tb-sep" />

        <button
          className={`btn btn-sm${adjusting ? " active" : ""}`}
          onClick={runLabelAdjust}
          title="Gently nudge overlapping labeled nodes apart over 1 second"
        >
          {adjusting ? "Adjusting…" : "Label Adjust"}
        </button>
        <button
          className="btn btn-sm"
          onClick={handleReset}
          title="Reset camera view (Shift-click also restores original ForceAtlas2 positions)"
        >
          Reset
        </button>
        <button className="btn btn-sm" onClick={exportPNG} title="Download 2× PNG">
          PNG
        </button>
        <button className="btn btn-sm" onClick={exportSVG} title="Download vector SVG">
          SVG
        </button>
        <span className="graph-stats">
          {network.nodes.length} nodes · {network.edges.length} edges
        </span>
      </div>

      {/* Interactive Canvas */}
      <canvas ref={canvasRef} className="graph-canvas" />

      {/* Bottom-left Legend */}
      <div className="graph-legend">
        <div style={{ fontWeight: 600, marginBottom: 4 }}>{legendTitle}</div>
        {legendItems.map((item) => (
          <div key={item.label} className="graph-leg-item">
            <span className="graph-leg-dot" style={{ background: item.color }} />
            <span>{item.label}</span>
          </div>
        ))}
      </div>

      {/* Subtle click hint when no node is selected */}
      {!selectedNodeId && (
        <div className="graph-hint-pill">
          Click a <strong>Term</strong> node for excerpts · Click a{" "}
          <strong>{network.inferredPrimaryCol || "Document / 2nd-Partition"}</strong> node to read full text
        </div>
      )}
    </div>
  );
};
