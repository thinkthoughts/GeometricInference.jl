/-
RLT-GI-002D — Independent formal mathematics for the splitting relationships
assessed in GeometricInference.jl at 0cc585c02901127158d99c9e9a4d58e6975963c8.

Core Lean 4 only (no Mathlib). Toolchain: leanprover/lean4:v4.34.0-rc2.
Run:  lean GI002.lean

SCOPE. Every theorem below is a statement about integer polynomials or integer
inequalities. Each is proved by Lean's kernel. None of them mentions Julia,
GeometricInference.jl, floating point or a probability measure. The link to
the package is an IMPLEMENTATION CORRESPONDENCE established separately and
numerically by the research scripts:

  * gi002a_correspondence.jl / A2 records that the package's Strang dispatch
    executes the substep sequence  A(h/2) → B(h) → A(h/2)  with forward-Euler
    substeps (ForwardEuler(0.5*dt), ForwardEuler(dt)).
  * gi002b_convergence.jl / D1 checks that, on the scalar linear test flow,
    the executed one-step map equals (1+αz/2)(1+βz)(1+αz/2), z = λh.
  * gi002b_convergence.jl / S checks the Langevin one-step maps.
  * gi002c_stability.jl / C5t checks the Bures–Wasserstein threshold.

Scaling convention. Halves are removed by multiplying through by a power of
two, so every identity lives in ℤ:
  4·(1+αz/2)(1+βz)(1+αz/2)   = (2+αz)(1+βz)(2+αz)
  128·T₂(αz/2)·T₂(βz)·T₂(αz/2) = (8+4αz+α²z²)·(2+2βz+β²z²)·(8+4αz+α²z²)/... (see below)
where T₂(x) = 1 + x + x²/2 is the second-order Taylor (Heun, for linear
fields) substep.
-/

namespace GI002

/-! ## 1. Strang composition with forward-Euler substeps (the package's scheme) -/

/-- Four times the one-step amplification of Strang splitting with forward-Euler
substeps, A(h/2) ∘ B(h) ∘ A(h/2), on the commuting scalar flow x' = (α+β)λx,
expanded in z = λh. -/
theorem strangEuler_expand (α β z : Int) :
    (2 + α*z) * (1 + β*z) * (2 + α*z)
      = 4 + 4*(α+β)*z + (α*α + 4*α*β)*z*z + α*α*β*z*z*z := by
  grind

/-- Second-order defect. The exact flow's z² coefficient, scaled by 4, is
2(α+β)². The Euler-substep Strang coefficient is α² + 4αβ. Their difference is
−(α² + 2β²). -/
theorem strangEuler_z2_defect (α β : Int) :
    (α*α + 4*α*β) - 2*(α+β)*(α+β) = -(α*α + 2*(β*β)) := by
  grind

theorem mul_self_nonneg' (a : Int) : 0 ≤ a*a := by
  rcases Int.le_total 0 a with h | h
  · exact Int.mul_nonneg h h
  · have h' : 0 ≤ -a := by omega
    have := Int.mul_nonneg h' h'
    rwa [Int.neg_mul_neg] at this

theorem mul_self_eq_zero' {a : Int} (h : a*a = 0) : a = 0 := by
  rcases Int.mul_eq_zero.mp h with h | h <;> exact h

/-- The defect vanishes only for the trivial flow. Hence for every non-trivial
pair (α, β) the Euler-substep Strang step disagrees with the exact flow at
order z²: its local error is O(h²), not O(h³). -/
theorem strangEuler_defect_zero_iff (α β : Int) :
    α*α + 2*(β*β) = 0 ↔ α = 0 ∧ β = 0 := by
  constructor
  · intro h
    have ha := mul_self_nonneg' α
    have hb := mul_self_nonneg' β
    have h1 : α*α = 0 := by omega
    have h2 : β*β = 0 := by omega
    exact ⟨mul_self_eq_zero' h1, mul_self_eq_zero' h2⟩
  · rintro ⟨rfl, rfl⟩
    rfl

/-- Positive-definiteness form used in the assessment: the defect is strictly
negative whenever the flow is non-trivial. -/
theorem strangEuler_defect_neg (α β : Int) (h : α ≠ 0 ∨ β ≠ 0) :
    (α*α + 4*α*β) - 2*(α+β)*(α+β) < 0 := by
  rw [strangEuler_z2_defect]
  have ha := mul_self_nonneg' α
  have hb := mul_self_nonneg' β
  have hne : α*α + 2*(β*β) ≠ 0 := by
    intro h0
    have := (strangEuler_defect_zero_iff α β).mp h0
    omega
  omega

/-! ## 2. Lie–Trotter with forward-Euler substeps -/

theorem lieEuler_expand (α β z : Int) :
    (1 + α*z) * (1 + β*z) = 1 + (α+β)*z + α*β*z*z := by
  grind

/-- Scaled by 2: exact z² coefficient (α+β)², Lie–Euler 2αβ. -/
theorem lieEuler_z2_defect (α β : Int) :
    2*α*β - (α+β)*(α+β) = -(α*α + β*β) := by
  grind

/-! ## 3. Strang composition with second-order substeps

T₂(x) = 1 + x + x²/2. Scaling: 8·T₂(αz/2) = 8 + 4αz + α²z², 2·T₂(βz) = 2 + 2βz + β²z².
The product of the three scaled factors is 128·(Strang step). Up to z² it agrees
with 128·exp((α+β)z) = 128 + 128(α+β)z + 64(α+β)²z² + O(z³): local error O(h³),
global order 2 — the order observed in gi002b_convergence.jl / D2_strang_rk2. -/
theorem strangRK2_expand (α β z : Int) :
    (8 + 4*α*z + α*α*z*z) * (2 + 2*β*z + β*β*z*z) * (8 + 4*α*z + α*α*z*z)
      = 128 + 128*(α+β)*z + 64*(α+β)*(α+β)*z*z
        + z*z*z * (α*α*α*α*β*β*z*z*z + 2*α*α*α*α*β*z*z + 2*α*α*α*α*z
                   + 8*α*α*α*β*β*z*z + 16*α*α*α*β*z + 16*α*α*α
                   + 32*α*α*β*β*z + 64*α*α*β + 64*α*β*β) := by
  grind

/-! ## 4. Local-to-global error relationship

For one-step amplifications a (scheme) and b (exact) the n-step difference
telescopes: aⁿ − bⁿ = (a − b)·Σ_{k<n} aᵏ b^{n−1−k}. With a − b = z^{p+1}·c
(local order p+1) and n = T/h terms of bounded size, the global error is
O(z^p). This is the algebraic part of the order statement; the bound on the
sum is analytic and is not formalised here. -/

def geomSum (a b : Int) : Nat → Int
  | 0 => 0
  | n+1 => a^n + b * geomSum a b n

theorem pow_sub_pow_eq (a b : Int) : ∀ n : Nat, a^n - b^n = (a - b) * geomSum a b n
  | 0 => by simp [geomSum]
  | n+1 => by
    have ih := pow_sub_pow_eq a b n
    simp only [geomSum, Int.pow_succ]
    grind

/-- Instantiated: local defect of order z² propagates as a global factor z². -/
theorem global_from_local (a b c z : Int) (n : Nat) (hloc : a - b = z*z*c) :
    a^n - b^n = z*z*(c * geomSum a b n) := by
  rw [pow_sub_pow_eq, hloc]
  grind

/-! ## 5. Langevin (ULA) invariant-variance relationship

ULA on N(0, 1/λ): X' = (1−λh)X + √(2h)ξ. The stationary variance v solves
v·(1 − (1−λh)²) = 2h, and 1 − (1−λh)² = λh(2 − λh); so v = 2/(λ(2−λh)) and
v − 1/λ = h/(2−λh): weak order one at stationarity (gi002b B_ULA_invariant_bias). -/
theorem ula_stationary_factor (lh : Int) :
    1 - (1 - lh)*(1 - lh) = lh*(2 - lh) := by
  grind

theorem ula_bias_numerator (lh : Int) : 2 - (2 - lh) = lh := by
  omega

/-! ## 6. Linear stability thresholds (gi002c_stability.jl / C5t)

Write x = dt·p = a/b with b > 0.
 * Bures–Wasserstein covariance update, linearised at Σ = P⁻¹: amplification
   1 − 2x. Stable iff |1 − 2x| < 1 iff 0 < x < 1.
 * Forward-Euler mean update: amplification 1 − x. Stable iff 0 < x < 2. -/
theorem bw_linear_amp (a b : Int) (_hb : 0 < b) :
    (-b < b - 2*a ∧ b - 2*a < b) ↔ (0 < a ∧ a < b) := by
  omega

theorem euler_mean_amp (a b : Int) (_hb : 0 < b) :
    (-b < b - a ∧ b - a < b) ↔ (0 < a ∧ a < 2*b) := by
  omega

/-- Euler-substep Strang stability boundary for α = 1, β = 1/2 (gi002c C6):
the amplification (1 − z/2)²(1 − z/2) = ((2 − z)/2)³ reaches −1 at z = 4. -/
theorem strangEuler_boundary : (2 - (4:Int))^3 = -(2^3) := by decide

end GI002
