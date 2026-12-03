import { useEffect, useState } from 'react';

// Shared maths, plot frame and controls for the GP figures.

export const N = 160;
export const X_MIN = -5, X_MAX = 5, Y_MAX = 3;
export const XS = Array.from({ length: N }, (_, i) => X_MIN + ((X_MAX - X_MIN) * i) / (N - 1));

export type Params = Record<string, number>;
type Param = {
  key: string; label: string; sym: React.ReactNode; min: number; max: number; step: number; init: number;
  show?: (v: number) => string; // display value, e.g. for a slider over log10 of the parameter
};
type Kernel = { name: string; params: Param[]; k: (x: number, y: number, p: Params) => number };

const s: Param = { key: 's', label: 'signal variance', sym: 's', min: 0.1, max: 2, step: 0.05, init: 1 };
const l: Param = { key: 'l', label: 'length scale', sym: 'l', min: 0.1, max: 3, step: 0.05, init: 1 };

export const KERNELS: Record<string, Kernel> = {
  linear: {
    name: 'Linear',
    params: [{ ...s, min: 0.01, max: 0.4, step: 0.01, init: 0.1 }],
    k: (x, y, p) => p.s * x * y,
  },
  se: {
    name: 'Squared Exponential',
    params: [l, s],
    k: (x, y, p) => p.s * Math.exp(-((x - y) ** 2) / (2 * p.l ** 2)),
  },
  matern: {
    name: 'Matérn',
    params: [l, s, { key: 'nu', label: 'smoothness', sym: 'ν', min: 0, max: 2, step: 1, init: 1 }],
    k: (x, y, p) => {
      const r = Math.abs(x - y) / p.l;
      if (p.nu === 0) return p.s * Math.exp(-r);
      if (p.nu === 1) return p.s * (1 + Math.sqrt(3) * r) * Math.exp(-Math.sqrt(3) * r);
      return p.s * (1 + Math.sqrt(5) * r + (5 * r * r) / 3) * Math.exp(-Math.sqrt(5) * r);
    },
  },
  rq: {
    name: 'Rational Quadratic',
    params: [l, s, { key: 'alpha', label: 'shape', sym: 'α', min: 0.05, max: 5, step: 0.05, init: 0.5 }],
    k: (x, y, p) => p.s * (1 + (x - y) ** 2 / (2 * p.alpha * p.l ** 2)) ** -p.alpha,
  },
  periodic: {
    name: 'Periodic',
    params: [l, s, { key: 'p', label: 'period', sym: 'p', min: 0.5, max: 5, step: 0.05, init: 2 }],
    k: (x, y, p) => p.s * Math.exp((-2 / p.l ** 2) * Math.sin((Math.PI * Math.abs(x - y)) / p.p) ** 2),
  },
};

// Matérn ν is restricted to half-integers, where K_ν has a closed form.
const NU = ['1/2', '3/2', '5/2'];
const fmt = (key: string, v: number) => (key === 'nu' ? NU[v] : v < 0.1 ? v.toFixed(3) : v.toFixed(2));

export const initParams = (): Record<string, Params> =>
  Object.fromEntries(Object.entries(KERNELS).map(([id, k]) => [id, Object.fromEntries(k.params.map((p) => [p.key, p.init]))]));

// Kernel matrix between two point sets, row-major |a| x |b|.
export function gram(kernel: string, p: Params, a: number[], b: number[]): Float64Array {
  const K = new Float64Array(a.length * b.length);
  for (let i = 0; i < a.length; i++) for (let j = 0; j < b.length; j++) K[i * b.length + j] = KERNELS[kernel].k(a[i], b[j], p);
  return K;
}

// Lower Cholesky factor (row-major). A clamped pivot keeps near-singular
// matrices (linear kernel, long length scales) usable.
export function cholesky(K: Float64Array, n: number): Float64Array {
  const L = new Float64Array(n * n);
  for (let j = 0; j < n; j++) {
    let d = K[j * n + j];
    for (let k = 0; k < j; k++) d -= L[j * n + k] ** 2;
    const ljj = Math.sqrt(Math.max(d, 0));
    L[j * n + j] = ljj;
    for (let i = j + 1; i < n; i++) {
      let v = K[i * n + j];
      for (let k = 0; k < j; k++) v -= L[i * n + k] * L[j * n + k];
      L[i * n + j] = ljj > 1e-12 ? v / ljj : 0;
    }
  }
  return L;
}

// Solves L x = b in place for each of the m columns of b (row-major n x m).
export function forwardSolve(L: Float64Array, n: number, b: Float64Array, m: number): Float64Array {
  for (let c = 0; c < m; c++)
    for (let i = 0; i < n; i++) {
      let v = b[i * m + c];
      for (let k = 0; k < i; k++) v -= L[i * n + k] * b[k * m + c];
      b[i * m + c] = v / L[i * n + i];
    }
  return b;
}

// Zero-mean GP posterior at XS given noisy observations (X, Y):
//   mean  m = K*^T [K + S]^{-1} Y,   cov  C = K** - K*^T [K + S]^{-1} K*   (latent f*).
// With A = K + S = Lc Lc^T, V = Lc^{-1} K* and a = Lc^{-1} Y: m = V^T a and C = K** - V^T V.
// Returns the mean, the latent sd, and a Cholesky factor of C for drawing samples.
export function posterior(kernel: string, p: Params, s2: number, X: number[], Y: number[]) {
  const n = X.length;
  const C = gram(kernel, p, XS, XS);
  const mean = new Float64Array(N);
  if (n) {
    const A = gram(kernel, p, X, X);
    for (let i = 0; i < n; i++) A[i * n + i] += s2;
    const Lc = cholesky(A, n);
    const V = forwardSolve(Lc, n, gram(kernel, p, X, XS), N);
    const a = forwardSolve(Lc, n, Float64Array.from(Y), 1);
    for (let j = 0; j < N; j++) for (let i = 0; i < n; i++) mean[j] += V[i * N + j] * a[i];
    for (let j = 0; j < N; j++)
      for (let k = 0; k <= j; k++) {
        let v = 0;
        for (let i = 0; i < n; i++) v += V[i * N + j] * V[i * N + k];
        C[j * N + k] -= v;
        C[k * N + j] = C[j * N + k];
      }
  }
  const sd = XS.map((_, i) => Math.sqrt(Math.max(C[i * N + i], 0)));
  for (let i = 0; i < N; i++) C[i * N + i] += 1e-6 * p.s;
  return { mean, sd, L: cholesky(C, N) };
}

// log p(Y | X, θ, σ²) = -½ YᵀA⁻¹Y - ½ log|A| - (n/2) log 2π, with A = K + σ²I = Lc Lcᵀ.
export function logEvidence(kernel: string, p: Params, s2: number, X: number[], Y: number[]) {
  const n = X.length;
  const A = gram(kernel, p, X, X);
  for (let i = 0; i < n; i++) A[i * n + i] += s2;
  const Lc = cholesky(A, n);
  const a = forwardSolve(Lc, n, Float64Array.from(Y), 1);
  let fit = 0, logdet = 0;
  for (let i = 0; i < n; i++) { fit += a[i] ** 2; logdet += 2 * Math.log(Lc[i * n + i]); }
  return -0.5 * fit - 0.5 * logdet - 0.5 * n * Math.log(2 * Math.PI);
}

// Seeded standard normals, so the server render and hydration agree.
export function rng(seed: number) {
  let a = seed >>> 0;
  const u = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
}

// Great-circle path through N(0, I): z1 cos t + z2 sin t has the same law
// for every t, so L z(t) is an exact GP sample at every frame.
export function sampleAt(L: Float64Array, [z1, z2]: Float64Array[], t: number, mean?: ArrayLike<number>) {
  const c = Math.cos(t), si = Math.sin(t);
  const f = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    let v = mean ? mean[i] : 0;
    for (let k = 0; k <= i; k++) v += L[i * N + k] * (z1[k] * c + z2[k] * si);
    f[i] = v;
  }
  return f;
}

export const W = 640, H = 260;
const PAD = { l: 34, r: 12, t: 12, b: 26 };
export const sx = (x: number) => PAD.l + ((x - X_MIN) / (X_MAX - X_MIN)) * (W - PAD.l - PAD.r);
export const sy = (y: number) => PAD.t + ((Y_MAX - y) / (2 * Y_MAX)) * (H - PAD.t - PAD.b);
export const ix = (px: number) => X_MIN + ((px - PAD.l) / (W - PAD.l - PAD.r)) * (X_MAX - X_MIN);
export const iy = (py: number) => Y_MAX - ((py - PAD.t) / (H - PAD.t - PAD.b)) * 2 * Y_MAX;

const clip = (y: number) => Math.max(-Y_MAX - 1, Math.min(Y_MAX + 1, y));
export const path = (ys: ArrayLike<number>) =>
  XS.map((x, i) => `${i ? 'L' : 'M'}${sx(x).toFixed(1)},${sy(clip(ys[i])).toFixed(1)}`).join('');
// Closed region between lo and hi.
export const band = (lo: ArrayLike<number>, hi: ArrayLike<number>) =>
  path(hi) + XS.map((x, i) => `L${sx(x).toFixed(1)},${sy(clip(lo[i])).toFixed(1)}`).reverse().join('') + 'Z';

export function Frame({ id, children }: { id: string; children: React.ReactNode }) {
  return (
    <>
      <defs>
        <clipPath id={id}>
          <rect x={PAD.l} y={PAD.t} width={W - PAD.l - PAD.r} height={H - PAD.t - PAD.b} />
        </clipPath>
      </defs>
      {[-2, 0, 2].map((y) => (
        <g key={y} className="gp-grid">
          <line x1={PAD.l} x2={W - PAD.r} y1={sy(y)} y2={sy(y)} />
          <text x={PAD.l - 8} y={sy(y)} dy="0.35em" textAnchor="end">{y}</text>
        </g>
      ))}
      {[-4, -2, 0, 2, 4].map((x) => (
        <text key={x} className="gp-tick" x={sx(x)} y={H - 6} textAnchor="middle">{x}</text>
      ))}
      <g clipPath={`url(#${id})`}>{children}</g>
    </>
  );
}

export function KernelTabs({ kernel, onChange }: { kernel: string; onChange: (id: string) => void }) {
  return (
    <div className="gp-kernels" role="tablist" aria-label="Kernel">
      {Object.entries(KERNELS).map(([id, k]) => (
        <button key={id} role="tab" aria-selected={id === kernel} onClick={() => onChange(id)}>
          {k.name}
        </button>
      ))}
    </div>
  );
}

// Kernel tabs on the left, icon buttons on the right.
export function Toolbar({ kernel, onKernel, children }: { kernel: string; onKernel: (id: string) => void; children: React.ReactNode }) {
  return (
    <div className="gp-toolbar">
      <KernelTabs kernel={kernel} onChange={onKernel} />
      <div className="gp-icons">{children}</div>
    </div>
  );
}

const ICONS = {
  pause: <path d="M6 4h4v16H6zM14 4h4v16h-4z" fill="currentColor" stroke="none" />,
  play: <path d="M7 4l13 8-13 8z" fill="currentColor" stroke="none" />,
  refresh: <path d="M20 12a8 8 0 1 1-2.34-5.66M20 4v5h-5" />,
  clear: <path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3" />,
};
export function IconButton({ icon, label, onClick }: { icon: keyof typeof ICONS; label: string; onClick: () => void }) {
  return (
    <button className="gp-icon" onClick={onClick} aria-label={label} title={label}>
      <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        {ICONS[icon]}
      </svg>
    </button>
  );
}

type Slider = Param;
export function Sliders({ params, values, onChange }: { params: Slider[]; values: Params; onChange: (p: Params) => void }) {
  return (
    <>
      {params.map((q) => (
        <label key={q.key}>
          <span>
            <span>{q.label} <var>{q.sym}</var></span> <output>{q.show ? q.show(values[q.key]) : fmt(q.key, values[q.key])}</output>
          </span>
          <input
            type="range"
            min={q.min}
            max={q.max}
            step={q.step}
            value={values[q.key]}
            onChange={(e) => onChange({ ...values, [q.key]: +e.target.value })}
          />
        </label>
      ))}
    </>
  );
}

// Advances t at `speed` rad/s while playing; starts paused under reduced motion.
export function usePhase(speed: number) {
  const [playing, setPlaying] = useState(true);
  const [t, setT] = useState(0);
  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) setPlaying(false);
  }, []);
  useEffect(() => {
    if (!playing) return;
    let raf = 0, last = performance.now();
    const tick = (now: number) => {
      setT((t) => t + (speed * Math.min(now - last, 100)) / 1000);
      last = now;
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed]);
  return { t, playing, setPlaying };
}
