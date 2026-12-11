// RLT-GI-003 — Node test of bw_reference.js against the Julia test vectors.
// Run: node reference/test_bw_reference.js   (exit 0 iff all checks pass)
"use strict";
const fs = require("fs"), path = require("path");
const R = require("./bw_reference.js");
const V = JSON.parse(fs.readFileSync(path.join(__dirname, "vis002_vectors.json"), "utf8"));
let fails = 0;
const close = (a, b, rtol) => Math.abs(a - b) <= rtol * Math.max(1, Math.abs(a), Math.abs(b));
function check(cond, msg) { if (!cond) { fails++; console.log("FAIL " + msg); } }

for (const c of V.cases) {
  const params = { m: c.m, P: c.P, dt: c.dt };
  const traj = R.bwRun({ mu: c.mu0, Sigma: c.Sigma0 }, params, c.steps, true);
  const horizon = c.check === "pointwise" ? c.steps : 20;
  const rtol = c.check === "pointwise" ? 1e-10 : 1e-6;
  let maxdev = 0;
  for (let k = 0; k <= horizon; k++) {
    for (let i = 0; i < c.m.length; i++) {
      check(close(traj[k].mu[i], c.mu[k][i], rtol), `${c.name} step ${k} mu[${i}]`);
      for (let j = 0; j < c.m.length; j++) {
        check(close(traj[k].Sigma[i][j], c.Sigma[k][i][j], rtol), `${c.name} step ${k} Sigma[${i}][${j}]`);
        maxdev = Math.max(maxdev, Math.abs(traj[k].Sigma[i][j] - c.Sigma[k][i][j]));
      }
    }
  }
  const mt = R.metrics(traj[traj.length - 1], params);
  // covariance is determined in every case: terminal covariance error must agree
  check(close(mt.covErr, c.terminal.covErr, 1e-8), `${c.name} terminal covErr ${mt.covErr} vs ${c.terminal.covErr}`);
  if (c.check === "pointwise") {
    check(close(mt.meanErr, c.terminal.meanErr, 1e-8) || Math.abs(mt.meanErr - c.terminal.meanErr) < 1e-12, `${c.name} terminal meanErr`);
  } else {
    // chaotic: both JS and Julia terminal mean errors inside the invariant envelope from step 20
    const juliaTraj = c.mu.map((mu, k) => ({ mu, Sigma: c.Sigma[k] }));
    const bJS = Math.max(...R.meanErrorBound(traj, params, 20)), bJl = Math.max(...R.meanErrorBound(juliaTraj, params, 20));
    check(mt.meanErr <= bJS * (1 + 1e-9), `${c.name} JS terminal meanErr inside its envelope`);
    check(c.terminal.meanErr <= bJl * (1 + 1e-9), `${c.name} Julia terminal meanErr inside its envelope`);
    check(close(bJS, bJl, 1e-6), `${c.name} envelopes agree (${bJS} vs ${bJl})`);
  }
  console.log(`${c.name.padEnd(16)} ${c.check.padEnd(9)} max|ΔΣ| first ${horizon} steps ${maxdev.toExponential(2)}  terminal meanErr JS ${mt.meanErr.toPrecision(6)} Julia ${c.terminal.meanErr.toPrecision(6)}`);
}
// local multipliers and the dt·λmax < 1 threshold
for (const [p, dt, stable] of [[[100, 0.01], 0.0099, true], [[100, 0.01], 0.0101, false], [[2, 0.5], 0.3, true], [[2, 0.5], 0.6, false]]) {
  const lm = R.localMultipliers(p, dt);
  check(lm.locallyStable === stable, `localMultipliers p=${p} dt=${dt}`);
}
// scalar map: fixed point for x < 1, clipped 2-cycle ratio e for large x
let u = 0.7; for (let k = 0; k < 4000; k++) u = R.scalarMap(u, 0.9);
check(Math.abs(u - 1) < 1e-12, "scalar map converges for x = 0.9");
u = 0.7; for (let k = 0; k < 4000; k++) u = R.scalarMap(u, 3.0);
const r = R.scalarMap(u, 3.0) / u;
check(close(Math.max(r, 1 / r), Math.E, 1e-12), "clipped 2-cycle ratio e at x = 3");
console.log(fails === 0 ? "ALL VIS-002 REFERENCE CHECKS PASS" : `${fails} FAILURES`);
process.exit(fails === 0 ? 0 : 1);
