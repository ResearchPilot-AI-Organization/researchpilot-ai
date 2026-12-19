import type { CSSProperties } from "react";
import { STATION_NAMES, type StationId, type View } from "../run";

const Y = 104;
const LOW = 188;
const MAIN: [StationId, number][] = [
  ["route", 76], ["search", 262], ["grade", 428], ["select", 594], ["write", 760], ["verify", 926], ["review", 1112], ["final", 1264],
];
const LOOPS: [StationId, number][] = [["rewrite", 345], ["revise", 926], ["change", 1112]];
const X = Object.fromEntries([...MAIN, ...LOOPS]) as Record<StationId, number>;

/** The workflow as a route map. A track is bright only when the run really travelled it. */
export function RouteMap({ view, selected, onSelect }: { view: View; selected: StationId; onSelect: (id: StationId) => void }) {
  const s = view.stations;
  const reached = (id: StationId) => s[id].state !== "idle" && s[id].state !== "missing";
  const furthest = MAIN.reduce((n, [id], i) => (reached(id) ? i : n), 0);
  const noEvidence = view.outcome === "no_evidence";
  const withheld = view.outcome === "withheld";
  const exit = view.outcome === "direct" ? view.route : null;
  const retried = view.counts.retries > 0 || s.rewrite.state === "active";
  const revised = reached("revise");
  const changed = reached("change");
  const track = (on: boolean, extra = "") => `track${on ? " on" : ""}${extra}`;
  const moving = (id: StationId) => (view.current === id ? " moving" : "");
  const loopPath = `M${X.grade} ${Y} V${LOW - 30} a30 30 0 0 1 -30 30 H${X.search + 30} a30 30 0 0 1 -30 -30 V${Y}`;
  const applying = s.change.state === "active";
  const searchAgain = view.current === "search" && view.counts.retries > 0;

  return (
    <div className="map-scroll">
      <svg className="map" viewBox="0 0 1336 244" role="group" aria-label="Workflow of this run">
        {(["general", "ambiguous", "out_of_scope"] as const).map((route, i) => (
          <g key={route} className={exit === route || (route === "ambiguous" && view.pause === "clarification") ? `exit on${route === "ambiguous" ? " ask" : ""}` : "exit"}>
            <path d={`M${X.route} ${Y} V${160 + i * 26} h16`} />
            <text x={X.route + 24} y={165 + i * 26}>{["General question", "Needs clarification", "Out of scope"][i]}</text>
          </g>
        ))}
        <g className={noEvidence ? "exit on stop" : "exit"}>
          <path d={noEvidence ? `M${X.select} ${Y} H677 V22 h16` : `M677 ${Y} V22 h16`} /><text x="701" y="27">Stop: not enough evidence</text>
        </g>
        <g className={withheld ? "exit on stop" : "exit"}>
          <path d={withheld ? `M${X.verify} ${Y} H1019 V22 h16` : `M1019 ${Y} V22 h16`} /><text x="1043" y="27">Withhold: could not verify</text>
        </g>

        {MAIN.slice(0, -1).map(([id, x], i) => {
          const [next, nx] = MAIN[i + 1];
          return <path key={id} className={track(furthest > i, searchAgain || applying ? "" : moving(next))} d={`M${x} ${Y} H${nx}`} />;
        })}
        <path className={track(retried, view.current === "rewrite" || searchAgain ? " moving" : "")} d={loopPath} />
        {([["revise", revised], ["change", changed]] as const).map(([id, on]) => (
          <path key={id} className={track(on, `${id === "change" && applying ? " moving" : moving(id)}${id === "change" ? " by-human" : ""}`)} d={`M${X[id] - 8} ${Y} V${LOW} M${X[id] + 8} ${LOW} V${Y}`} />
        ))}

        {[...MAIN, ...LOOPS].map(([id, x]) => {
          const loop = LOOPS.some(([l]) => l === id);
          const y = loop ? LOW : Y;
          const side = id === "revise" || id === "change";
          const tx = side ? x + 28 : x;
          const ty = side ? y - 3 : loop ? y + 34 : y - 42;
          const { state, note } = s[id];
          return (
            <g key={id} className={`station ${state}${selected === id ? " selected" : ""}`} role="button" tabIndex={0}
              aria-pressed={selected === id} aria-label={`${STATION_NAMES[id]}${note ? `: ${note}` : ""}`}
              style={{ "--x": `${x}px`, "--y": `${y}px` } as CSSProperties}
              onClick={() => onSelect(id)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect(id); } }}>
              <rect className="hit" x={side ? x - 24 : x - 64} y={loop ? y - 24 : y - 60} width={side ? 150 : 128} height={loop && !side ? 80 : 84 - (side ? 34 : 0)} rx="10" />
              <circle className="halo" cx={x} cy={y} r="21" />
              <circle className="dot" cx={x} cy={y} r="11" />
              <text className="name" x={tx} y={ty} textAnchor={side ? "start" : "middle"}>{STATION_NAMES[id]}</text>
              <text className="note" x={tx} y={ty + 18} textAnchor={side ? "start" : "middle"}>{note}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
