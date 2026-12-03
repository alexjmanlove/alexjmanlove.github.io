// Fits the digits figures offline: 2D PCA and a 2D GPLVM on a class-balanced subset of the
// UCI optical digits test set (scikit-learn's `load_digits`), saving only what decoding needs.
// Usage: npx esbuild scripts/fit-digits-gplvm.ts --bundle --platform=node --outfile=/tmp/fit.cjs
//        node /tmp/fit.cjs path/to/optdigits.tes src/data/digits-gplvm.json [perClass=30] [steps=400]
import { readFileSync, writeFileSync } from 'node:fs';
import { adam, objective, pcaBasis, rng, step, type State } from '../src/lib/gplvm';

const [src, out, perClass = '30', steps = '400'] = process.argv.slice(2);
const rows = readFileSync(src, 'utf8').trim().split('\n').map((l) => l.split(',').map(Number));

// Class-balanced subset, shuffled with a fixed seed.
const z = rng(11);
const pick = Array.from({ length: 10 }, (_, c) => rows.filter((r) => r[64] === c).map((r) => [z(), r] as const)
  .sort((a, b) => a[0] - b[0]).slice(0, +perClass).map(([, r]) => r)).flat();
const labels = pick.map((r) => r[64]);
const raw = pick.map((r) => r.slice(0, 64).map((v) => v / 16)); // pixels in [0, 1]
const mean = Array.from({ length: 64 }, (_, d) => raw.reduce((a, y) => a + y[d], 0) / raw.length);
const Y = raw.map((y) => y.map((v, d) => v - mean[d]));
const N = Y.length;

// 1-nearest-neighbour accuracy in the latent space (leave one out): how well classes separate.
const knn = (X: number[][]) => X.filter((xi, i) => {
  let best = Infinity, lab = -1;
  X.forEach((xj, j) => { const d = (xi[0] - xj[0]) ** 2 + (xi[1] - xj[1]) ** 2; if (j !== i && d < best) { best = d; lab = labels[j]; } });
  return lab === labels[i];
}).length / X.length;
const bounds = (X: number[][]) => {
  const xs = X.map((x) => x[0]), ys = X.map((x) => x[1]);
  const pad = 0.08 * Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  return [Math.min(...xs) - pad, Math.max(...xs) + pad, Math.min(...ys) - pad, Math.max(...ys) + pad];
};

const P = pcaBasis(Y, 2);
let st: State = { X: P.scores, logl: 0, logs: Math.log(0.5), logn: Math.log(0.1) };
const opt = adam(N * 2 + 3);
console.log(`N=${N}  PCA 1-NN accuracy ${knn(P.scores).toFixed(3)}`);
const t0 = Date.now();
for (let k = 1; k <= +steps; k++) {
  const r = step(st, Y, opt);
  st = r.state;
  if (k % 100 === 0) console.log(`step ${k}  L ${r.value.toFixed(1)}  1-NN ${knn(st.X).toFixed(3)}  l ${Math.exp(st.logl).toFixed(2)}  s ${Math.exp(st.logs).toFixed(3)}  σ² ${Math.exp(st.logn).toFixed(4)}  ${((Date.now() - t0) / 1000).toFixed(0)}s`);
}

// Decoding weights α = A⁻¹Y and a confidence grid (1 - predictive variance / s) over the latent bounds.
const { Ai } = objective(st, Y, 0);
const alpha = Array.from({ length: N }, (_, i) => Array.from({ length: 64 }, (_, d) => Y.reduce((a, y, k) => a + Ai[i * N + k] * y[d], 0)));
const l2 = Math.exp(2 * st.logl), s = Math.exp(st.logs);
const gb = bounds(st.X);
const G = 40;
const conf = Array.from({ length: G * G }, (_, g) => {
  const a = gb[0] + ((g % G) + 0.5) / G * (gb[1] - gb[0]), b = gb[2] + (Math.floor(g / G) + 0.5) / G * (gb[3] - gb[2]);
  const k = st.X.map((x) => s * Math.exp(-((x[0] - a) ** 2 + (x[1] - b) ** 2) / (2 * l2)));
  let q = 0;
  for (let i = 0; i < N; i++) { const ki = k[i]; if (ki < 1e-9) continue; for (let j = 0; j < N; j++) q += ki * Ai[i * N + j] * k[j]; }
  return Math.max(0, Math.min(1, q / s));
});

const r4 = (v: number) => +v.toPrecision(4);
writeFileSync(out, JSON.stringify({
  source: 'UCI Optical Recognition of Handwritten Digits (optdigits.tes), Alpaydin & Kaynak 1998, CC BY 4.0',
  labels, mean: mean.map(r4),
  // Original images, one base-17 character per pixel (raw values 0-16).
  images: pick.map((r) => r.slice(0, 64).map((v) => v.toString(17)).join('')),
  pca: { X: P.scores.map((x) => x.map(r4)), basis: P.basis.map((b) => b.map(r4)), sd: P.sd.map(r4), bounds: bounds(P.scores).map(r4) },
  gplvm: { X: st.X.map((x) => x.map(r4)), alpha: alpha.map((a) => a.map(r4)), l: r4(Math.exp(st.logl)), s: r4(s), noise: r4(Math.exp(st.logn)), bounds: gb.map(r4), grid: G, conf: conf.map((c) => +c.toFixed(2)) },
  accuracy: { pca: r4(knn(P.scores)), gplvm: r4(knn(st.X)) },
}));
console.log(`wrote ${out}`);
