import { useMemo, useRef, useState } from 'react';
import {
  KERNELS, N, XS, Y_MAX, X_MIN, X_MAX, Frame, IconButton, Toolbar, Sliders, band, initParams,
  ix, iy, path, posterior, rng, sampleAt, sx, sy, usePhase, W, H,
} from '../lib/gp';

// Interactive GP posterior; the outer band adds σ² for the noisy outputs Y*.

type Pt = { x: number; y: number };
const START: Pt[] = [
  { x: -4, y: -0.6 }, { x: -2.8, y: 0.9 }, { x: -1.5, y: 1.3 }, { x: 0.4, y: -0.2 }, { x: 1.6, y: -1.1 }, { x: 3.2, y: 0.5 },
];
const NOISE = { key: 'noise', label: 'noise variance', sym: <>σ<sup>2</sup></>, min: 0.005, max: 0.5, step: 0.005, init: 0.05 };
const SAMPLES = 2, MAX_PTS = 30, HIT = 12;

// The caption is passed in from the post, so its maths goes through KaTeX.
export default function GPRegression({ children }: { children?: React.ReactNode }) {
  const [kernel, setKernel] = useState('se');
  const [params, setParams] = useState(initParams);
  const [noise, setNoise] = useState({ noise: NOISE.init });
  const [pts, setPts] = useState(START);
  const { t, playing, setPlaying } = usePhase(0.45);
  const normal = useRef(rng(11));
  const [z] = useState(() => Array.from({ length: SAMPLES }, () => [0, 1].map(() => Float64Array.from({ length: N }, normal.current))));

  const p = params[kernel];
  const s2 = noise.noise;
  const post = useMemo(() => posterior(kernel, p, s2, pts.map((q) => q.x), pts.map((q) => q.y)), [kernel, p, s2, pts]);

  // Pointer: click empty space to add, drag to move, click a point to remove.
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<{ i: number; moved: boolean; added: boolean } | null>(null);
  const [dragging, setDragging] = useState(false);
  const toPlot = (e: React.PointerEvent) => {
    const m = svg.current!.getScreenCTM()!.inverse();
    const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(m);
    return { px: q.x, py: q.y, x: Math.max(X_MIN, Math.min(X_MAX, ix(q.x))), y: Math.max(-Y_MAX, Math.min(Y_MAX, iy(q.y))) };
  };
  const onDown = (e: React.PointerEvent) => {
    const { px, py, x, y } = toPlot(e);
    let i = pts.findIndex((q) => Math.hypot(sx(q.x) - px, sy(q.y) - py) < HIT);
    const added = i < 0;
    if (added) {
      if (pts.length >= MAX_PTS) return;
      i = pts.length;
      setPts([...pts, { x, y }]);
    }
    drag.current = { i, moved: false, added };
    setDragging(true);
    svg.current!.setPointerCapture(e.pointerId);
  };
  const onMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const { x, y } = toPlot(e);
    d.moved = true;
    setPts((ps) => ps.map((q, j) => (j === d.i ? { x, y } : q)));
  };
  const onUp = () => {
    const d = drag.current;
    if (d && !d.moved && !d.added) setPts((ps) => ps.filter((_, j) => j !== d.i));
    drag.current = null;
    setDragging(false);
  };

  const { mean, sd, L } = post;
  const outer = XS.map((_, i) => 2 * Math.sqrt(sd[i] ** 2 + s2));
  return (
    <figure className="gp-demo">
      <header className="gp-title">
        <h4>Posterior Inference</h4>
        <p>Conditioning a GP on noisy observations</p>
      </header>
      <Toolbar kernel={kernel} onKernel={setKernel}>
        <IconButton icon={playing ? 'pause' : 'play'} label={playing ? 'Pause' : 'Play'} onClick={() => setPlaying(!playing)} />
        <IconButton icon="refresh" label="Reset observations" onClick={() => setPts(START)} />
        <IconButton icon="clear" label="Clear observations" onClick={() => setPts([])} />
      </Toolbar>
      <ul className="gp-legend">
        <li><i className="sw-mean" />posterior mean</li>
        <li><i className="sw-sample" />posterior samples</li>
        <li><i className="sw-band" />±2 sd of <var>f*</var></li>
        <li><i className="sw-band-y" />±2 sd of <var>Y*</var></li>
        <li><i className="sw-point" />observations</li>
      </ul>
      <svg
        ref={svg}
        className={`gp-interactive${dragging ? ' dragging' : ''}`}
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`GP posterior with the ${KERNELS[kernel].name} kernel given ${pts.length} observations`}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
      >
        <Frame id="gp-post-clip">
          <path className="gp-band" d={band(XS.map((_, i) => mean[i] - outer[i]), XS.map((_, i) => mean[i] + outer[i]))} />
          <path className="gp-band-f" d={band(XS.map((_, i) => mean[i] - 2 * sd[i]), XS.map((_, i) => mean[i] + 2 * sd[i]))} />
          {z.map((zi, i) => (
            <path key={i} className="gp-curve gp-sample" d={path(sampleAt(L, zi, t, mean))} />
          ))}
          <path className="gp-curve" d={path(mean)} />
          {pts.map((q, i) => (
            <g key={i}>
              <circle className="gp-point" cx={sx(q.x)} cy={sy(q.y)} r={4.5} />
              {/* Invisible target matching the HIT radius used by onDown. */}
              <circle className="gp-hit" cx={sx(q.x)} cy={sy(q.y)} r={HIT} />
            </g>
          ))}
        </Frame>
      </svg>
      <div className="gp-controls">
        <Sliders params={KERNELS[kernel].params} values={p} onChange={(v) => setParams({ ...params, [kernel]: v })} />
        <Sliders params={[NOISE]} values={noise} onChange={setNoise} />
      </div>
      <figcaption>{children}</figcaption>
    </figure>
  );
}
