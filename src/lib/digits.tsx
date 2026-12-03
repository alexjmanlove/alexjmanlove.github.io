import { useRef } from 'react';
import fit from '../data/digits-gplvm.json';

// Shared pieces for the digits figures: the offline fit (scripts/fit-digits-gplvm.ts),
// decoders and encoders for both models, an 8x8 digit renderer and a latent map.

export { fit };
export type Model = 'gplvm' | 'pca';
export type Pt = number[];
export const N = fit.labels.length;
export const POINTS: Record<Model, Pt[]> = { gplvm: fit.gplvm.X, pca: fit.pca.X };
export const original = (i: number) => [...fit.images[i]].map((c) => parseInt(c, 17) / 16);

// Decoding. PCA: mean + Σ_q x_q sd_q v_q.  GPLVM: GP posterior mean, mean + k*ᵀ α with α = A⁻¹Y.
export function decode(model: Model, [a, b]: Pt): number[] {
  if (model === 'pca') return fit.mean.map((m, p) => m + a * fit.pca.sd[0] * fit.pca.basis[0][p] + b * fit.pca.sd[1] * fit.pca.basis[1][p]);
  const { X, alpha, l, s } = fit.gplvm;
  const k = X.map((x) => s * Math.exp(-((x[0] - a) ** 2 + (x[1] - b) ** 2) / (2 * l * l)));
  return fit.mean.map((m, p) => m + k.reduce((acc, ki, i) => acc + ki * alpha[i][p], 0));
}

const sse = (u: number[], v: number[]) => u.reduce((acc, x, p) => acc + (x - v[p]) ** 2, 0);

// Encoding an image y. PCA: orthogonal projection onto the components.
// GPLVM: the latent point whose decoding is closest to y, found on a cached 40x40 grid
// of decodings and then refined on a finer local grid.
export function encode(model: Model, y: number[]): Pt {
  if (model === 'pca') return [0, 1].map((q) => y.reduce((acc, v, p) => acc + (v - fit.mean[p]) * fit.pca.basis[q][p], 0) / fit.pca.sd[q]);
  const [x0, x1, y0, y1] = fit.gplvm.bounds, G = 40, dx = (x1 - x0) / G, dy = (y1 - y0) / G;
  const grid = gridDecodings();
  let best = 0, err = Infinity;
  grid.forEach((img, g) => { const e = sse(img, y); if (e < err) { err = e; best = g; } });
  let pt = [x0 + ((best % G) + 0.5) * dx, y0 + (Math.floor(best / G) + 0.5) * dy];
  for (let i = -3; i <= 3; i++)
    for (let j = -3; j <= 3; j++) {
      const q = [pt[0] + (i * dx) / 3, pt[1] + (j * dy) / 3], e = sse(decode('gplvm', q), y);
      if (e < err) { err = e; pt = q; }
    }
  return pt;
}
let cache: number[][] | null = null;
function gridDecodings() {
  if (cache) return cache;
  const [x0, x1, y0, y1] = fit.gplvm.bounds, G = 40;
  cache = Array.from({ length: G * G }, (_, g) => decode('gplvm', [x0 + ((g % G) + 0.5) / G * (x1 - x0), y0 + (Math.floor(g / G) + 0.5) / G * (y1 - y0)]));
  return cache;
}

// An 8x8 image with pixel values in [0, 1], drawn in the text colour so it follows the theme.
const IMG = 120;
const pix = (v: number) => `color-mix(in srgb, var(--fg) ${Math.round(100 * Math.max(0, Math.min(1, v)))}%, var(--surface))`;
export function Digit({ px, label, className = '' }: { px: number[]; label: string; className?: string }) {
  return (
    <svg className={`gp-decoded ${className}`} viewBox={`0 0 ${IMG} ${IMG}`} role="img" aria-label={label}>
      {px.map((v, p) => (
        <rect key={p} x={(p % 8) * (IMG / 8)} y={Math.floor(p / 8) * (IMG / 8)} width={IMG / 8 + 0.5} height={IMG / 8 + 0.5} style={{ fill: pix(v) }} />
      ))}
    </svg>
  );
}

// Latent map: training digits as numerals, optional confidence shading, path and markers.
export const MAP = 300, MPAD = 12;
export const toMap = (model: Model, [a, b]: Pt) => {
  const [x0, x1, y0, y1] = fit[model].bounds;
  return [MPAD + ((a - x0) / (x1 - x0)) * (MAP - 2 * MPAD), MAP - MPAD - ((b - y0) / (y1 - y0)) * (MAP - 2 * MPAD)];
};
export function LatentMap({ model, markers = [], path, hit = [], onPick, label }: {
  model: Model; markers?: Pt[]; path?: Pt[]; hit?: number[]; onPick?: (i: number) => void; label: string;
}) {
  const G = fit.gplvm.grid, cell = (MAP - 2 * MPAD) / G;
  const svg = useRef<SVGSVGElement>(null);
  // A click anywhere picks the nearest training digit; the numerals are too small to hit reliably.
  const pick = (e: React.MouseEvent) => {
    if (!onPick) return;
    const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.current!.getScreenCTM()!.inverse());
    let best = 0, d = Infinity;
    POINTS[model].forEach((x, i) => { const [px, py] = toMap(model, x), e2 = (px - q.x) ** 2 + (py - q.y) ** 2; if (e2 < d) { d = e2; best = i; } });
    onPick(best);
  };
  return (
    <svg ref={svg} className={`gp-map${onPick ? ' gp-map-pick' : ''}`} viewBox={`0 0 ${MAP} ${MAP}`} role="img" aria-label={label} onClick={pick}>
      {model === 'gplvm' && fit.gplvm.conf.map((c, g) => (
        <rect key={g} x={MPAD + (g % G) * cell} y={MAP - MPAD - (Math.floor(g / G) + 1) * cell} width={cell + 0.5} height={cell + 0.5}
          style={{ fill: `color-mix(in srgb, var(--accent) ${Math.round(22 * c)}%, var(--surface))` }} />
      ))}
      {POINTS[model].map((x, i) => {
        const [px, py] = toMap(model, x);
        return (
          <text key={i} className={hit.includes(i) ? 'gp-digit gp-digit-hit' : 'gp-digit'} x={px} y={py} dy="0.35em" textAnchor="middle">{fit.labels[i]}</text>
        );
      })}
      {path && <path className="gp-morph-path" d={path.map((p, i) => `${i ? 'L' : 'M'}${toMap(model, p).map((v) => v.toFixed(1)).join(',')}`).join('')} />}
      {markers.map((m, k) => { const [px, py] = toMap(model, m); return <circle key={k} className="gp-marker" cx={px} cy={py} r={6} />; })}
    </svg>
  );
}
