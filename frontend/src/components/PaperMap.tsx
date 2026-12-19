import { useEffect, useMemo, useRef, useState } from "react";
import type { Paper, Space, Vec3 } from "../types";

const COLOR: Record<string, string> = { LLM: "#6fc3ff", RAG: "#a99bff", "Agentic AI": "#ff9db5" };
export interface Probe { at: Vec3; label: string; kind: "question" | "rewrite" }

/**
 * The paper collection in 3D, drawn from the project's embeddings (src/researchpilot/ui/space.py).
 * Lines join a question to the papers its search really returned. Drag to turn, scroll to zoom.
 */
export function PaperMap({ space, papers, lit, probes = [], selected, onSelect, idleSpin = true, zoomable = true }: {
  space: Space; papers: Paper[]; lit?: Map<string, number>; probes?: Probe[]; selected?: string; onSelect?: (id: string) => void; idleSpin?: boolean; zoomable?: boolean;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<{ paper: Paper; x: number; y: number } | null>(null);
  const byId = useMemo(() => new Map(papers.map((p) => [p.id, p])), [papers]);
  const props = useRef({ space, byId, lit, probes, selected, onSelect });
  props.current = { space, byId, lit, probes, selected, onSelect };
  const redraw = useRef<() => void>(() => {});
  useEffect(() => redraw.current(), [space, byId, lit, probes, selected]);

  useEffect(() => {
    const el = canvas.current!;
    const ctx = el.getContext("2d")!;
    const still = matchMedia("(prefers-reduced-motion: reduce)");
    const cam = { yaw: 0.6, pitch: -0.28, zoom: 1 };
    let w = 0, h = 0, raf = 0, last = 0, pointer: { x: number; y: number } | null = null, drag: { x: number; y: number; moved: boolean } | null = null, over = false, visible = true;
    let screen: { id: string; x: number; y: number; r: number }[] = [];

    const project = ([x, y, z]: Vec3) => {
      const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
      const x1 = x * cy + z * sy, z1 = -x * sy + z * cy;
      const y1 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
      const k = 2.9 / (2.9 + z2);
      const size = Math.min(w * 0.46, h * 0.56) * cam.zoom;
      return { x: w / 2 + x1 * k * size, y: h / 2 - y1 * k * size, k, depth: z2 };
    };
    const draw = () => {
      const { space: s, byId: ids, lit: on, probes: ps, selected: pick } = props.current;
      ctx.clearRect(0, 0, w, h);
      // A level ring gives the turning cloud a horizon.
      ctx.lineWidth = 1;
      for (const r of [0.55, 1.1]) {
        ctx.beginPath();
        for (let i = 0; i <= 72; i++) { const a = (i / 72) * Math.PI * 2; const p = project([Math.cos(a) * r, -0.85, Math.sin(a) * r]); if (i) ctx.lineTo(p.x, p.y); else ctx.moveTo(p.x, p.y); }
        ctx.strokeStyle = "rgba(157,176,255,.16)"; ctx.stroke();
      }
      const focus = !!on?.size || !!pick;
      const pts = s.points.map((p) => ({ ...p, ...project(p.at), domain: ids.get(p.id)?.domain ?? "" })).sort((a, b) => b.depth - a.depth);
      const at = new Map(pts.map((p) => [p.id, p]));
      const probe = ps.at(-1);
      if (probe && on) {
        const o = project(probe.at);
        for (const id of on.keys()) { const p = at.get(id); if (!p) continue; ctx.beginPath(); ctx.moveTo(o.x, o.y); ctx.lineTo(p.x, p.y); ctx.strokeStyle = "rgba(255,255,255,.55)"; ctx.lineWidth = 1.5; ctx.stroke(); }
      }
      if (ps.length > 1) {
        ctx.setLineDash([5, 5]); ctx.beginPath();
        ps.forEach((p, i) => { const q = project(p.at); if (i) ctx.lineTo(q.x, q.y); else ctx.moveTo(q.x, q.y); });
        ctx.strokeStyle = "#ffc233"; ctx.lineWidth = 2; ctx.stroke(); ctx.setLineDash([]);
      }
      screen = [];
      for (const p of pts) {
        const hot = on?.has(p.id) || p.id === pick;
        const r = (3.9 + Math.sqrt(p.passages) * 0.16) * p.k * (hot ? 1.5 : 1) * Math.min(1.25, Math.max(0.8, w / 620));
        ctx.globalAlpha = hot ? 1 : Math.min(1, Math.max(0.22, 1.05 - (p.depth + 1) * 0.3)) * (focus ? 0.45 : 1);
        ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 7); ctx.fillStyle = COLOR[p.domain] ?? "#9db0ff"; ctx.fill();
        if (hot) { ctx.lineWidth = 2.5; ctx.strokeStyle = "#fff"; ctx.stroke(); }
        ctx.globalAlpha = 1;
        screen.push({ id: p.id, x: p.x, y: p.y, r });
      }
      ctx.font = "600 13px 'Hanken Grotesk Variable', sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      on?.forEach((n, id) => { const p = at.get(id); if (!p) return; ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(p.x + 13, p.y - 13, 9.5, 0, 7); ctx.fill(); ctx.fillStyle = "#141b52"; ctx.fillText(String(n), p.x + 13, p.y - 12.5); });
      ps.forEach((p, i) => {
        const q = project(p.at);
        ctx.globalAlpha = i === ps.length - 1 ? 1 : 0.6;
        ctx.fillStyle = "#ffc233"; ctx.beginPath(); ctx.moveTo(q.x, q.y - 9); ctx.lineTo(q.x + 9, q.y); ctx.lineTo(q.x, q.y + 9); ctx.lineTo(q.x - 9, q.y); ctx.fill();
        ctx.textAlign = "left"; const tw = ctx.measureText(p.label).width;
        const tx = Math.min(q.x + 15, w - tw - 8); ctx.fillStyle = "rgba(20,27,82,.85)"; ctx.fillRect(tx - 5, q.y - 11, tw + 10, 22); ctx.fillStyle = "#ffc233"; ctx.fillText(p.label, tx, q.y + 0.5); ctx.globalAlpha = 1;
      });
    };
    const spinning = () => idleSpin && !still.matches && !drag && !over && visible && !document.hidden;
    const frame = (t: number) => { raf = 0; if (!spinning()) return; cam.yaw += Math.min(t - last, 50) * 0.00009; last = t; draw(); raf = requestAnimationFrame(frame); };
    const wake = () => { draw(); if (!raf && spinning()) { last = performance.now(); raf = requestAnimationFrame(frame); } };
    redraw.current = wake;
    const size = new ResizeObserver(() => { const d = Math.min(devicePixelRatio || 1, 2); w = el.clientWidth; h = el.clientHeight; el.width = w * d; el.height = h * d; ctx.setTransform(d, 0, 0, d, 0, 0); wake(); });
    size.observe(el);
    const seen = new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) wake(); });
    seen.observe(el);
    const find = () => pointer && screen.filter((s) => Math.hypot(s.x - pointer!.x, s.y - pointer!.y) < Math.max(s.r + 5, 10)).at(-1);
    const local = (e: PointerEvent) => { const b = el.getBoundingClientRect(); return { x: e.clientX - b.left, y: e.clientY - b.top }; };
    const move = (e: PointerEvent) => {
      const p = local(e);
      if (drag) {
        const dx = p.x - drag.x, dy = p.y - drag.y;
        if (Math.hypot(dx, dy) > 3) drag.moved = true;
        cam.yaw += dx * 0.007; cam.pitch = Math.max(-1.3, Math.min(1.3, cam.pitch + dy * 0.007)); drag.x = p.x; drag.y = p.y; draw(); setHover(null); return;
      }
      over = true; pointer = p;
      const hit = find(); const paper = hit && props.current.byId.get(hit.id);
      setHover(paper ? { paper, x: hit.x, y: hit.y } : null); el.style.cursor = paper && props.current.onSelect ? "pointer" : "grab";
    };
    const down = (e: PointerEvent) => { const p = local(e); drag = { ...p, moved: false }; el.setPointerCapture(e.pointerId); };
    const up = (e: PointerEvent) => { const was = drag; drag = null; pointer = local(e); if (was && !was.moved) { const hit = find(); if (hit) props.current.onSelect?.(hit.id); } wake(); };
    const leave = () => { over = false; pointer = null; setHover(null); wake(); };
    const wheel = (e: WheelEvent) => { e.preventDefault(); cam.zoom = Math.max(0.6, Math.min(4, cam.zoom * Math.exp(-e.deltaY * 0.0015))); draw(); };
    el.addEventListener("pointermove", move); el.addEventListener("pointerdown", down); el.addEventListener("pointerup", up); el.addEventListener("pointerleave", leave);
    if (zoomable) el.addEventListener("wheel", wheel, { passive: false });
    document.addEventListener("visibilitychange", wake);
    return () => { cancelAnimationFrame(raf); size.disconnect(); seen.disconnect(); document.removeEventListener("visibilitychange", wake); el.removeEventListener("wheel", wheel); };
  }, [idleSpin, zoomable]);

  return (
    <div className="paper-map">
      <canvas ref={canvas} role="img" aria-label={`3D map of ${space.points.length} papers. Papers on similar topics tend to be close together.`} />
      {hover && <div className="map-tip" style={{ left: hover.x, top: hover.y }}><b>{hover.paper.title}</b><span>{hover.paper.subtopic}, {hover.paper.month?.slice(0, 4)}</span></div>}
    </div>
  );
}

export function MapKey() {
  return <p className="map-key">{Object.entries(COLOR).map(([d, c]) => <span key={d} className="key"><i style={{ background: c }} />{d === "LLM" ? "LLMs" : d}</span>)}</p>;
}
