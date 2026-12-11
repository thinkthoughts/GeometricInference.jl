// RLT-GI-003 — VIS-002 reference model (JavaScript port of BWReference.jl).
// Clipped Bures–Wasserstein map executed by GeometricInference.jl
// (Wasserstein() ↓ FullRankGaussian(), source pin 0cc585c) on a Gaussian
// target N(m, P⁻¹), reduced to the closed map on (μ̂, Σ̂). No dependencies.
//
//   b  = −P(μ − m),  C = −ΣP,  R = Σ_reg⁻¹ (eigenvalues of Σ floored at 1e-6)
//   S  = R + ½(RC + CᵀR)                      (= Σ⁻¹ − P when the floor is inactive)
//   A  = W diag(exp(clamp(dt·φ, −½, ½))) Wᵀ,  (φ, W) = eig(S)
//   Δμ = dt·b, rescaled to Mahalanobis length 2 under R if longer
//   μ' = μ + Δμ,  Σ' = AΣAᵀ
//
// Facts a visualisation can show (all derived and tested in RLT-GI-003):
//   local multipliers at (m, P⁻¹): mean 1 − dt·pᵢ, covariance 1 − dt(pᵢ+pⱼ);
//   locally stable iff dt·λmax(P) < 1;
//   scalar covariance map u' = u·exp(2·clamp(x(1/u − 1), ±½)), x = dt·p:
//     fixed point u = 1 for x < 1, flip bifurcation at x = 1, clipped 2-cycles
//     with ratio e (neutral: multiplier 1) once the clip engages;
//   mean error per coordinate obeys |eᵢ'| ≤ max(|eᵢ|, 2√Σ_reg,ii);
//   above the threshold the mean can be chaotic (λ ≈ 0.53/step for P =
//   diag(100, 0.01), dt = 0.05): pointwise values stop agreeing across
//   implementations after ~60 steps, while bounds and cycles agree.

"use strict";

function zeros(n, m) { return Array.from({ length: n }, () => new Array(m).fill(0)); }
function eye(n) { const A = zeros(n, n); for (let i = 0; i < n; i++) A[i][i] = 1; return A; }
function matmul(A, B) {
  const n = A.length, k = B.length, m = B[0].length, C = zeros(n, m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { let s = 0; for (let t = 0; t < k; t++) s += A[i][t] * B[t][j]; C[i][j] = s; }
  return C;
}
function transpose(A) { return A[0].map((_, j) => A.map(r => r[j])); }
function matvec(A, x) { return A.map(r => r.reduce((s, a, j) => s + a * x[j], 0)); }
function dot(x, y) { return x.reduce((s, a, i) => s + a * y[i], 0); }

// Cyclic Jacobi eigendecomposition (same algorithm as BWReference.jacobi_eigen)
function jacobiEigen(A0, sweeps = 100) {
  const n = A0.length;
  const A = A0.map((r, i) => r.map((v, j) => (v + A0[j][i]) / 2));
  const V = eye(n), tol = Number.EPSILON;
  for (let sw = 0; sw < sweeps; sw++) {
    let off = 0, sc = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] ** 2;
    for (let i = 0; i < n; i++) sc += A[i][i] ** 2;
    if (off <= tol * tol * Math.max(sc, Number.MIN_VALUE)) break;
    for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
      if (A[p][q] === 0) continue;
      const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      let t = Math.sign(th) / (Math.abs(th) + Math.sqrt(th * th + 1));
      if (th === 0) t = 1;
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; }
      for (let k = 0; k < n; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; }
      for (let k = 0; k < n; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; }
    }
  }
  return { values: A.map((r, i) => r[i]), vectors: V };
}
function spectral(V, lam, f) {
  const n = lam.length, D = zeros(n, n);
  for (let i = 0; i < n; i++) D[i][i] = f(lam[i]);
  return matmul(matmul(V, D), transpose(V));
}

const DEFAULTS = { maxLogScale: 0.5, maxMahal: 2, epsSigma: 1e-6 };

function bwStep(state, params) {
  const { m, P, dt } = params;
  const { maxLogScale, maxMahal, epsSigma } = { ...DEFAULTS, ...params };
  const mu = state.mu, Sig = state.Sigma, d = mu.length;
  const b = matvec(P, mu.map((v, i) => v - m[i])).map(v => -v);
  const C = matmul(Sig, P).map(r => r.map(v => -v));
  const e1 = jacobiEigen(Sig);
  const R = spectral(e1.vectors, e1.values, x => 1 / Math.max(x, epsSigma));
  const M = matmul(R, C), Mt = transpose(M);
  const S = R.map((r, i) => r.map((v, j) => v + (M[i][j] + Mt[i][j]) / 2));
  const e2 = jacobiEigen(S);
  const A = spectral(e2.vectors, e2.values, x => Math.exp(Math.min(Math.max(dt * x, -maxLogScale), maxLogScale)));
  let dmu = b.map(v => dt * v);
  const q = dot(dmu, matvec(R, dmu));
  if (Number.isFinite(q) && q > maxMahal * maxMahal) dmu = dmu.map(v => v * maxMahal / Math.sqrt(q));
  else if (!Number.isFinite(q)) dmu = dmu.map(() => 0);
  const Sn = matmul(matmul(A, Sig), transpose(A));
  return { mu: mu.map((v, i) => v + dmu[i]), Sigma: Sn.map((r, i) => r.map((v, j) => (v + Sn[j][i]) / 2)) };
}

function bwRun(state, params, n, record = false) {
  const traj = record ? [state] : null;
  for (let k = 0; k < n; k++) { state = bwStep(state, params); if (record) traj.push(state); }
  return record ? traj : state;
}

// Mean error (target-std units, max over coordinates) and ‖ΣP − I‖₂
function metrics(state, params) {
  const { m, P } = params, d = m.length;
  const me = Math.max(...state.mu.map((v, i) => Math.abs(v - m[i]) * Math.sqrt(P[i][i])));
  const E = matmul(state.Sigma, P).map((r, i) => r.map((v, j) => v - (i === j ? 1 : 0)));
  const ev = jacobiEigen(matmul(transpose(E), E)).values;
  return { meanErr: me, covErr: Math.sqrt(Math.max(...ev.map(Math.abs))) };
}

// Local multipliers at the fixed point for eigenvalues p of P
function localMultipliers(p, dt) {
  const mean = p.map(pi => 1 - dt * pi), cov = [];
  for (let i = 0; i < p.length; i++) for (let j = i; j < p.length; j++) cov.push(1 - dt * (p[i] + p[j]));
  const rho = Math.max(...mean.concat(cov).map(Math.abs));
  return { mean, cov, spectralRadius: rho, locallyStable: rho < 1 };
}

// Scalar covariance map in u = σ²p, x = dt·p (floor inactive)
const scalarMap = (u, x) => u * Math.exp(2 * Math.min(Math.max(x * (1 / u - 1), -0.5), 0.5));

// Per-coordinate invariant envelope: |e_i,n| ≤ max(|e_i,j|, 2·max_{k≥j} √(Σ_kk + ε)) (std units)
function meanErrorBound(traj, params, j = 0) {
  const { m, P } = params, eps = (params.epsSigma ?? DEFAULTS.epsSigma);
  return m.map((mi, i) => {
    let env = 0;
    for (let k = j; k < traj.length - 1; k++) env = Math.max(env, 2 * Math.sqrt((traj[k].Sigma[i][i] + eps) * P[i][i]));
    return Math.max(Math.abs(traj[j].mu[i] - mi) * Math.sqrt(P[i][i]), env);
  });
}

module.exports = { bwStep, bwRun, metrics, jacobiEigen, localMultipliers, scalarMap, meanErrorBound };
