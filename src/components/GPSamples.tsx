import { useMemo, useRef, useState } from 'react';
import { KERNELS, N, XS, Frame, IconButton, Toolbar, Sliders, band, cholesky, gram, initParams, path, rng, sampleAt, usePhase, W, H } from '../lib/gp';

// Prior samples f = L z(t) from a zero-mean GP, where L L^T = K.

const SAMPLES = 3;

// The caption is passed in from the post, so its maths goes through KaTeX.
export default function GPSamples({ children }: { children?: React.ReactNode }) {
  const [kernel, setKernel] = useState('se');
  const [params, setParams] = useState(initParams);
  const { t, playing, setPlaying } = usePhase(0.55);
  const normal = useRef(rng(7));
  const draw = () => Array.from({ length: SAMPLES }, () => [0, 1].map(() => Float64Array.from({ length: N }, normal.current)));
  const [z, setZ] = useState(draw);

  const p = params[kernel];
  const { L, sd } = useMemo(() => {
    const K = gram(kernel, p, XS, XS);
    const sd = XS.map((_, i) => Math.sqrt(K[i * N + i]));
    for (let i = 0; i < N; i++) K[i * N + i] += 1e-6 * p.s;
    return { L: cholesky(K, N), sd };
  }, [kernel, p]);

  return (
    <figure className="gp-demo">
      <header className="gp-title">
        <h4>Prior Samples</h4>
        <p>Draws from a zero-mean GP prior</p>
      </header>
      <Toolbar kernel={kernel} onKernel={setKernel}>
        <IconButton icon={playing ? 'pause' : 'play'} label={playing ? 'Pause' : 'Play'} onClick={() => setPlaying(!playing)} />
        <IconButton icon="refresh" label="Resample" onClick={() => setZ(draw())} />
      </Toolbar>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${SAMPLES} samples from a GP prior with the ${KERNELS[kernel].name} kernel`}>
        <Frame id="gp-prior-clip">
          <path className="gp-band" d={band(sd.map((v) => -2 * v), sd.map((v) => 2 * v))} />
          {z.map((zi, i) => (
            <path key={i} className={`gp-curve gp-curve-${i}`} d={path(sampleAt(L, zi, t))} />
          ))}
        </Frame>
      </svg>
      <div className="gp-controls">
        <Sliders params={KERNELS[kernel].params} values={p} onChange={(v) => setParams({ ...params, [kernel]: v })} />
      </div>
      <figcaption>{children}</figcaption>
    </figure>
  );
}
