import { useMemo, useState } from 'react';
import { Digit, LatentMap, N, POINTS, decode, fit, original, type Pt } from '../lib/digits';

// Morph between two training digits. GPLVM: walk the shortest path through neighbouring
// training digits in its latent space. PCA: a straight line in its latent space. Pixel
// cross-fade: a straight line between the two images themselves.

const FRAMES = 8, K = 6;

// Symmetric k-nearest-neighbour graph on the GPLVM latent points.
const GRAPH = (() => {
  const X = POINTS.gplvm, d = (i: number, j: number) => Math.hypot(X[i][0] - X[j][0], X[i][1] - X[j][1]);
  const adj: Map<number, number>[] = X.map(() => new Map());
  X.forEach((_, i) => {
    X.map((__, j) => j).filter((j) => j !== i).sort((a, b) => d(i, a) - d(i, b)).slice(0, K)
      .forEach((j) => { adj[i].set(j, d(i, j)); adj[j].set(i, d(i, j)); });
  });
  return adj;
})();

// Dijkstra (N = 300, so a linear scan for the next node is fine).
function shortestPath(a: number, b: number): number[] | null {
  const dist = Array(N).fill(Infinity), prev = Array(N).fill(-1), done = Array(N).fill(false);
  dist[a] = 0;
  for (;;) {
    let u = -1;
    for (let i = 0; i < N; i++) if (!done[i] && dist[i] < Infinity && (u < 0 || dist[i] < dist[u])) u = i;
    if (u < 0) return null;
    if (u === b) break;
    done[u] = true;
    GRAPH[u].forEach((w, v) => { if (dist[u] + w < dist[v]) { dist[v] = dist[u] + w; prev[v] = u; } });
  }
  const path = [b];
  while (path[0] !== a) path.unshift(prev[path[0]]);
  return path;
}

// FRAMES points evenly spaced by arc length along a polyline (endpoints included).
function alongPolyline(pts: Pt[]): Pt[] {
  const seg = pts.slice(1).map((p, i) => Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1]));
  const total = seg.reduce((a, b) => a + b, 0);
  return Array.from({ length: FRAMES }, (_, f) => {
    let t = (f / (FRAMES - 1)) * total, i = 0;
    while (i < seg.length - 1 && t > seg[i]) t -= seg[i++];
    const u = seg[i] ? t / seg[i] : 0;
    return [pts[i][0] + u * (pts[i + 1][0] - pts[i][0]), pts[i][1] + u * (pts[i + 1][1] - pts[i][1])];
  });
}
const line = (a: Pt, b: Pt): Pt[] => Array.from({ length: FRAMES }, (_, f) => { const t = f / (FRAMES - 1); return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]; });

export default function DigitsMorph({ children }: { children?: React.ReactNode }) {
  const [ends, setEnds] = useState([fit.labels.indexOf(7), fit.labels.indexOf(1)]);
  const [next, setNext] = useState(0); // which end the next click replaces
  const [a, b] = ends;

  const route = useMemo(() => shortestPath(a, b) ?? [a, b], [a, b]);
  const gpPath = route.map((i) => POINTS.gplvm[i]);
  const frames = useMemo(() => {
    const ia = original(a), ib = original(b);
    return {
      gplvm: alongPolyline(gpPath).map((p) => decode('gplvm', p)),
      pca: line(POINTS.pca[a], POINTS.pca[b]).map((p) => decode('pca', p)),
      fade: Array.from({ length: FRAMES }, (_, f) => { const t = f / (FRAMES - 1); return ia.map((v, p) => (1 - t) * v + t * ib[p]); }),
    };
  }, [a, b]);
  const pick = (i: number) => {
    setEnds(next === 0 ? [i, b] : [a, i]);
    setNext(1 - next);
  };

  const strip = (imgs: number[][], name: string) => (
    <div className="gp-filmrow">
      <p className="gp-panel-label">{name}</p>
      <div className="gp-filmstrip">{imgs.map((px, f) => <Digit key={f} px={px} label={`${name}, frame ${f + 1}`} />)}</div>
    </div>
  );

  return (
    <figure className="gp-demo">
      <header className="gp-title">
        <h4>Morph Between Digits</h4>
        <p>Click either map to choose the {next === 0 ? 'start' : 'end'} digit (now a {fit.labels[a]} → a {fit.labels[b]})</p>
      </header>
      <div className="gp-panels">
        <div><LatentMap model="pca" markers={[POINTS.pca[a], POINTS.pca[b]]} path={[POINTS.pca[a], POINTS.pca[b]]} hit={[a, b]} onPick={pick} label="PCA latent space with the straight-line morph" /><p className="gp-panel-label">PCA: straight line</p></div>
        <div><LatentMap model="gplvm" markers={[POINTS.gplvm[a], POINTS.gplvm[b]]} path={gpPath} hit={[a, b]} onPick={pick} label="GPLVM latent space with the path through the data" /><p className="gp-panel-label">GPLVM: path through neighbouring digits</p></div>
      </div>
      {strip(frames.gplvm, 'GPLVM')}
      {strip(frames.pca, 'PCA')}
      {strip(frames.fade, 'Pixel cross-fade')}
      <figcaption>{children}</figcaption>
    </figure>
  );
}
