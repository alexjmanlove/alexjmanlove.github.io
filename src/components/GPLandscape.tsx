import { useMemo, useRef, useState } from 'react';
import { Frame, Sliders, W, H, XS, band, logEvidence, path, posterior, rng, sx, sy } from '../lib/gp';

// Objective L(l, σ²) = -log p(Y | X, l, s, σ²) for an RBF GP on a fixed dataset,
// drawn as a rotatable 3D mesh over log-spaced length scale and noise variance.

// Fixed noisy samples of a sinusoid (seeded, so server and client agree).
const DATA = (() => {
  const z = rng(3), n = 20;
  const X = Array.from({ length: n }, (_, i) => -4.5 + (9 * i) / (n - 1) + 0.15 * z());
  return { X, Y: X.map((x) => Math.sin(1.1 * x) + 0.3 * z()) };
})();
const S = 1; // signal variance, held fixed
const L_RANGE = [-1, 1], N_RANGE = [-3, 0.5]; // log10 l, log10 σ²
const G = 32; // mesh resolution per axis

const loss = (logl: number, logs2: number) => -logEvidence('se', { l: 10 ** logl, s: S }, 10 ** logs2, DATA.X, DATA.Y);
const lerp = ([a, b]: number[], t: number) => a + (b - a) * t;
// Sequential single-hue ramp, h in [0, 1]; the colour bar's gradient interpolates the same two stops.
const ramp = (h: number) => `color-mix(in srgb, var(--seq-lo) ${Math.round((1 - h) * 100)}%, var(--seq-hi))`;
const compact = (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(1)}k` : v.toFixed(0));
const BAR = { x: 598, top: 70, bottom: 290, w: 10 }; // colour bar, low values at the bottom
const sig = (v: number) => (v >= 10 ? v.toFixed(1) : v >= 0.1 ? v.toFixed(2) : v.toFixed(3));

const SLIDERS = [
  { key: 'l', label: 'length scale', sym: 'l', min: L_RANGE[0], max: L_RANGE[1], step: 0.01, init: 0.5, show: (v: number) => sig(10 ** v) },
  { key: 'n', label: 'noise variance', sym: <>σ<sup>2</sup></>, min: N_RANGE[0], max: N_RANGE[1], step: 0.01, init: -0.5, show: (v: number) => sig(10 ** v) },
];

// Regimes from the caption, in log10 units; the optimum is taken from the grid.
const PRESETS = [
  { name: 'Underfitting', l: 0, n: Math.log10(3) },
  { name: 'Overfitting', l: Math.log10(0.5), n: -3 },
  { name: 'Near-linear', l: 1, n: -1 },
];

// Mesh view box and camera.
// Fits any rotation: |depth| ≤ 0.71·SCALE·sin(el) and height ≤ ZH·SCALE·cos(el), with el clamped.
const MW = 640, MH = 420, CX = 300, CY = 265, SCALE = 360, ZH = 0.35, EL = [0.25, 0.65];

export default function GPLandscape({ children }: { children?: React.ReactNode }) {
  const [v, setV] = useState({ l: SLIDERS[0].init, n: SLIDERS[1].init });
  const [cam, setCam] = useState({ az: -0.75, el: 0.5 });

  // Surface over the grid.
  const surf = useMemo(() => {
    const z: number[][] = [];
    let min = Infinity, max = -Infinity, arg = [0, 0];
    for (let i = 0; i < G; i++) {
      z.push([]);
      for (let j = 0; j < G; j++) {
        const L = loss(lerp(L_RANGE, i / (G - 1)), lerp(N_RANGE, j / (G - 1)));
        z[i].push(L);
        if (L < min) { min = L; arg = [i, j]; }
        max = Math.max(max, L);
      }
    }
    return { z, min, max, arg };
  }, []);
  // Height log(1 + L - min), normalised to [0, 1]: keeps the valley readable next to the steep walls.
  // Glide the sliders to a preset over 400ms (ease-out), as the notation sidebar scrolls.
  const anim = useRef(0);
  const goTo = (to: { l: number; n: number }) => {
    cancelAnimationFrame(anim.current);
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return setV(to);
    const from = v, start = performance.now();
    const step = (now: number) => {
      const p = Math.min((now - start) / 400, 1), e = 1 - (1 - p) ** 3;
      setV({ l: from.l + (to.l - from.l) * e, n: from.n + (to.n - from.n) * e });
      if (p < 1) anim.current = requestAnimationFrame(step);
    };
    anim.current = requestAnimationFrame(step);
  };
  const presets = [
    ...PRESETS,
    { name: 'Optimum', l: lerp(L_RANGE, surf.arg[0] / (G - 1)), n: lerp(N_RANGE, surf.arg[1] / (G - 1)) },
  ];
  const near = (p: { l: number; n: number }) => Math.abs(p.l - v.l) < 0.005 && Math.abs(p.n - v.n) < 0.005;

  const h = (L: number) => Math.log1p(L - surf.min) / Math.log1p(surf.max - surf.min);

  // u: length-scale axis, v: noise axis, both in [-0.5, 0.5]; w: height in [0, ZH].
  const project = (u: number, w: number, z: number) => {
    const c = Math.cos(cam.az), s = Math.sin(cam.az);
    const x = u * c - w * s, d = u * s + w * c;
    return { X: CX + x * SCALE, Y: CY + d * SCALE * Math.sin(cam.el) - z * SCALE * Math.cos(cam.el), d };
  };
  const at = (i: number, j: number) => project(i / (G - 1) - 0.5, j / (G - 1) - 0.5, h(surf.z[i][j]) * ZH);

  const quads = useMemo(() => {
    const qs = [];
    for (let i = 0; i < G - 1; i++)
      for (let j = 0; j < G - 1; j++) {
        const c = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
        const depth = (c[0].d + c[1].d + c[2].d + c[3].d) / 4;
        const hm = (h(surf.z[i][j]) + h(surf.z[i + 1][j + 1])) / 2;
        qs.push({ key: `${i}-${j}`, depth, hm, d: `M${c.map((p) => `${p.X.toFixed(1)},${p.Y.toFixed(1)}`).join('L')}Z` });
      }
    return qs.sort((a, b) => a.depth - b.depth); // painter's algorithm: far quads first
  }, [cam, surf]);

  // Current slider position and the grid minimum, placed on the surface.
  const cur = loss(v.l, v.n);
  const pu = (v.l - L_RANGE[0]) / (L_RANGE[1] - L_RANGE[0]) - 0.5, pw = (v.n - N_RANGE[0]) / (N_RANGE[1] - N_RANGE[0]) - 0.5;
  const top = project(pu, pw, h(cur) * ZH), base = project(pu, pw, 0);
  const best = at(surf.arg[0], surf.arg[1]);
  const barY = BAR.bottom - h(cur) * (BAR.bottom - BAR.top);
  const corner = (u: number, w: number) => project(u, w, 0);

  // Axis labels go just outside whichever floor edge faces the viewer (the nearer one).
  const fu = corner(0, -0.5).d > corner(0, 0.5).d ? -1 : 1; // side of the l-axis edge
  const fw = corner(-0.5, 0).d > corner(0.5, 0).d ? -1 : 1; // side of the σ²-axis edge
  const labels: [{ X: number; Y: number }, string][] = [
    [corner(-0.5, fu * 0.6), '0.1'], [corner(0.5, fu * 0.6), '10'], [corner(0, fu * 0.7), 'length scale l'],
    [corner(fw * 0.6, -0.5), '0.001'], [corner(fw * 0.6, 0.5), '3.2'], [corner(fw * 0.72, 0), 'noise σ²'],
  ];

  // Drag to rotate.
  const drag = useRef<{ x: number; y: number; az: number; el: number } | null>(null);
  const onDown = (e: React.PointerEvent<SVGSVGElement>) => {
    drag.current = { x: e.clientX, y: e.clientY, ...cam };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const onMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    setCam({ az: d.az + (e.clientX - d.x) * 0.01, el: Math.max(EL[0], Math.min(EL[1], d.el + (e.clientY - d.y) * 0.01)) });
  };
  const onUp = () => { drag.current = null; };

  // GP fit at the current hyperparameters.
  const s2 = 10 ** v.n;
  const fit = useMemo(() => posterior('se', { l: 10 ** v.l, s: S }, s2, DATA.X, DATA.Y), [v, s2]);
  const outer = XS.map((_, i) => 2 * Math.sqrt(fit.sd[i] ** 2 + s2));

  return (
    <figure className="gp-demo">
      <header className="gp-title">
        <h4>Loss Landscape</h4>
        <p>Minimising the negative log marginal likelihood</p>
      </header>
      <svg
        className="gp-mesh"
        viewBox={`0 0 ${MW} ${MH}`}
        role="img"
        aria-label="Negative log marginal likelihood over length scale and noise variance"
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
      >
        {[[-0.5, -0.5, 0.5, -0.5], [0.5, -0.5, 0.5, 0.5], [0.5, 0.5, -0.5, 0.5], [-0.5, 0.5, -0.5, -0.5]].map(([a, b, c, d], k) => {
          const p = corner(a, b), q = corner(c, d);
          return <line key={k} className="gp-grid-line" x1={p.X} y1={p.Y} x2={q.X} y2={q.Y} />;
        })}
        {quads.map((q) => (
          <path key={q.key} className="gp-quad" d={q.d} style={{ fill: ramp(q.hm) }} />
        ))}
        <defs>
          <linearGradient id="gp-cbar" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" style={{ stopColor: 'var(--seq-hi)' }} />
            <stop offset="1" style={{ stopColor: 'var(--seq-lo)' }} />
          </linearGradient>
        </defs>
        <rect x={BAR.x} y={BAR.top} width={BAR.w} height={BAR.bottom - BAR.top} rx={2} fill="url(#gp-cbar)" />
        <text className="gp-zlabel" x={BAR.x + BAR.w / 2} y={BAR.top - 12} textAnchor="middle">ℒ</text>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <text key={t} className="gp-cbar-tick" x={BAR.x + BAR.w + 6} y={BAR.bottom - t * (BAR.bottom - BAR.top)} dy="0.35em">
            {compact(surf.min + Math.expm1(t * Math.log1p(surf.max - surf.min)))}
          </text>
        ))}
        <path className="gp-cbar-mark" d={`M${BAR.x - 2},${barY} l-7,-4.5 v9 Z`} />
        <circle className="gp-best" cx={best.X} cy={best.Y} r={6} />
        <line className="gp-drop" x1={base.X} y1={base.Y} x2={top.X} y2={top.Y} />
        <circle className="gp-point" cx={top.X} cy={top.Y} r={5} />
        <text className="gp-zlabel" x={top.X + 10} y={top.Y - 10}>ℒ = {cur.toFixed(1)}</text>
        {labels.map(([p, t], k) => (
          <text key={k} className="gp-tick" x={p.X} y={p.Y} textAnchor="middle" dy="0.35em">{t}</text>
        ))}
      </svg>

      <div className="gp-kernels gp-presets" role="group" aria-label="Presets">
        {presets.map((p) => (
          <button key={p.name} aria-pressed={near(p)} onClick={() => goTo(p)}>{p.name}</button>
        ))}
      </div>
      <div className="gp-controls">
        <Sliders params={SLIDERS} values={v} onChange={(x) => { cancelAnimationFrame(anim.current); setV(x as typeof v); }} />
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="GP fit at the selected hyperparameters">
        <Frame id="gp-landscape-clip">
          <path className="gp-band" d={band(XS.map((_, i) => fit.mean[i] - outer[i]), XS.map((_, i) => fit.mean[i] + outer[i]))} />
          <path className="gp-band-f" d={band(XS.map((_, i) => fit.mean[i] - 2 * fit.sd[i]), XS.map((_, i) => fit.mean[i] + 2 * fit.sd[i]))} />
          <path className="gp-curve" d={path(fit.mean)} />
          {DATA.X.map((x, i) => <circle key={i} className="gp-point" cx={sx(x)} cy={sy(DATA.Y[i])} r={4} />)}
        </Frame>
      </svg>

      <figcaption>{children}</figcaption>
    </figure>
  );
}
