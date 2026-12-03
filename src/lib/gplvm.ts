import { cholesky, forwardSolve, rng } from './gp';
export { rng };

// GPLVM with an RBF kernel, fitted by maximum likelihood as in the post:
//   L(X, θ, σ²) = D/2 log|A| + ½ Tr(A⁻¹ Y Yᵀ) + const,   A = K + σ²I,
//   ∂L/∂K = ½ (D A⁻¹ - A⁻¹ Y Yᵀ A⁻¹),
//   ∂K_ij/∂x_i = -K_ij (x_i - x_j) / l²,  ∂K_ij/∂log l = K_ij r²_ij / l²,  ∂K/∂log s = K.
// A unit Gaussian prior on the latent points adds ½‖X‖² (Lawrence, 2005), fixing the scale of X.

// Top-Q principal component scores, scaled to unit variance (eigenvectors by Jacobi rotation).
export const pca = (Y: number[][], Q = 2) => pcaBasis(Y, Q).scores;

// Scores plus the basis: y ≈ Σ_q scores_q · sd_q · V[:, q] reconstructs (centred) data linearly.
export function pcaBasis(Y: number[][], Q = 2) {
  const n = Y.length, D = Y[0].length;
  const C = Array.from({ length: D }, (_, a) => Array.from({ length: D }, (_, b) => Y.reduce((s, y) => s + y[a] * y[b], 0) / n));
  const V = Array.from({ length: D }, (_, a) => Array.from({ length: D }, (_, b) => +(a === b)));
  for (let sweep = 0; sweep < 50; sweep++)
    for (let p = 0; p < D; p++)
      for (let q = p + 1; q < D; q++) {
        if (Math.abs(C[p][q]) < 1e-12) continue;
        const th = 0.5 * Math.atan2(2 * C[p][q], C[q][q] - C[p][p]), c = Math.cos(th), s = Math.sin(th);
        for (let k = 0; k < D; k++) {
          const a = C[k][p], b = C[k][q];
          C[k][p] = c * a - s * b; C[k][q] = s * a + c * b;
        }
        for (let k = 0; k < D; k++) {
          const a = C[p][k], b = C[q][k];
          C[p][k] = c * a - s * b; C[q][k] = s * a + c * b;
        }
        for (let k = 0; k < D; k++) {
          const a = V[k][p], b = V[k][q];
          V[k][p] = c * a - s * b; V[k][q] = s * a + c * b;
        }
      }
  const order = [...Array(D).keys()].sort((a, b) => C[b][b] - C[a][a]).slice(0, Q);
  const sd = order.map((k) => Math.sqrt(C[k][k]));
  return {
    scores: Y.map((y) => order.map((k, q) => y.reduce((s, v, d) => s + v * V[d][k], 0) / sd[q])),
    basis: order.map((k) => V.map((row) => row[k])), // Q x D
    sd,
  };
}

export type State = { X: number[][]; logl: number; logs: number; logn: number };

// Objective and gradients at the current state.
export function objective({ X, logl, logs, logn }: State, Y: number[][], prior = 1) {
  const n = X.length, D = Y[0].length, l2 = Math.exp(2 * logl), s = Math.exp(logs), s2 = Math.exp(logn);
  const K = new Float64Array(n * n), A = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      let r2 = 0;
      for (let q = 0; q < X[i].length; q++) r2 += (X[i][q] - X[j][q]) ** 2;
      K[i * n + j] = s * Math.exp(-r2 / (2 * l2));
      A[i * n + j] = K[i * n + j] + (i === j ? s2 : 0);
    }
  const Lc = cholesky(A, n);
  let logdet = 0;
  for (let i = 0; i < n; i++) logdet += 2 * Math.log(Lc[i * n + i]);
  // A⁻¹ = Lc⁻ᵀ Lc⁻¹, from Lc⁻¹ = forward solve against the identity.
  const Li = forwardSolve(Lc, n, Float64Array.from({ length: n * n }, (_, k) => +(k % (n + 1) === 0)), n);
  const Ai = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      let v = 0;
      for (let k = Math.max(i, j); k < n; k++) v += Li[k * n + i] * Li[k * n + j];
      Ai[i * n + j] = v;
    }
  const AiY = Array.from({ length: n }, (_, i) => Array.from({ length: D }, (_, d) => Y.reduce((a, y, k) => a + Ai[i * n + k] * y[d], 0)));
  let fit = 0;
  for (let i = 0; i < n; i++) for (let d = 0; d < D; d++) fit += Y[i][d] * AiY[i][d];
  // prior: weight of the unit Gaussian prior on latent points, adding ½‖X‖² (Lawrence, 2005).
  const value = 0.5 * D * logdet + 0.5 * fit + 0.5 * n * D * Math.log(2 * Math.PI) + 0.5 * prior * X.flat().reduce((a, v) => a + v * v, 0);

  // G = ∂L/∂K = ½ (D A⁻¹ - (A⁻¹Y)(A⁻¹Y)ᵀ)
  const G = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      let v = 0;
      for (let d = 0; d < D; d++) v += AiY[i][d] * AiY[j][d];
      G[i * n + j] = 0.5 * (D * Ai[i * n + j] - v);
    }
  const gX = X.map((xi, i) => xi.map((_, q) => {
    let v = 0;
    for (let j = 0; j < n; j++) v += G[i * n + j] * K[i * n + j] * (xi[q] - X[j][q]);
    return (-2 / l2) * v + prior * xi[q];
  }));
  let gl = 0, gs = 0, gn = 0;
  for (let i = 0; i < n; i++) {
    gn += G[i * n + i] * s2;
    for (let j = 0; j < n; j++) {
      let r2 = 0;
      for (let q = 0; q < X[i].length; q++) r2 += (X[i][q] - X[j][q]) ** 2;
      gl += G[i * n + j] * K[i * n + j] * (r2 / l2);
      gs += G[i * n + j] * K[i * n + j];
    }
  }
  return { value, gX, gl, gs, gn, Ai };
}

// One Adam step on all parameters. m and v carry the moment estimates between steps.
export type Adam = { m: number[]; v: number[]; k: number };
export const adam = (size: number): Adam => ({ m: Array(size).fill(0), v: Array(size).fill(0), k: 0 });

export function step(st: State, Y: number[][], opt: Adam, lr = 0.02, prior = 1) {
  const o = objective(st, Y, prior);
  const g = [...o.gX.flat(), o.gl, o.gs, o.gn];
  const p = [...st.X.flat(), st.logl, st.logs, st.logn];
  opt.k++;
  for (let i = 0; i < p.length; i++) {
    opt.m[i] = 0.9 * opt.m[i] + 0.1 * g[i];
    opt.v[i] = 0.999 * opt.v[i] + 0.001 * g[i] ** 2;
    const mh = opt.m[i] / (1 - 0.9 ** opt.k), vh = opt.v[i] / (1 - 0.999 ** opt.k);
    p[i] -= (lr * mh) / (Math.sqrt(vh) + 1e-8);
  }
  const Q = st.X[0].length;
  return {
    state: { X: st.X.map((_, i) => p.slice(i * Q, i * Q + Q)), logl: p[p.length - 3], logs: p[p.length - 2], logn: p[p.length - 1] },
    value: o.value,
  };
}
