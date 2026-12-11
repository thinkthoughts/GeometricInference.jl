/-
RLT-GI-003 — formal support for the cross-environment reproducibility
criteria. Core Lean 4 only. Toolchain leanprover/lean4:v4.34.0-rc2.
Run: lean GI003.lean

Every theorem concerns integers or natural numbers. The link to the executed
clipped Bures–Wasserstein map is an implementation correspondence established
numerically (gi003b_dynamics.jl B1/B3, criteria/classify.jl), not by Lean.

  §1  capped step toward the target cannot leave the interval [−max(|e|,M), max(|e|,M)]
  §2  induction: |eₙ| ≤ max(|e₀|, M) along any sequence of such steps (CRITERIA.md §4)
  §3  2-D component bound behind |Δᵢ| ≤ 2√Σᵢᵢ:  a·(xᵀ adj(Σ) x) − det(Σ)·x₁² = (c x₁ − a x₂)²
  §4  local stability of the reduced map at (m, P⁻¹): multipliers 1 − dt·pᵢ and
      1 − dt(pᵢ+pⱼ); all inside (−1, 1) iff dt·λmax < 1 (scaled integers)
  §5  doubling horizon: a separation that at least doubles each step reaches 2ⁿ·d₀
-/

namespace GI003

/-! ## 1. One capped step -/

/-- A step `d` toward the target (same sign as `e`, here `e ≥ 0`, `d ≥ 0`) with
`d ≤ M` lands in `[−e, e]` (no overshoot) or in `[−M, M]` (overshoot by at most
the cap). This is the executed mean update eᵢ' = eᵢ − c·dt·pᵢ·eᵢ with
|c·dt·pᵢ·eᵢ| ≤ 2√Σ_reg,ii =: M. -/
theorem capped_step_nonneg (e d M : Int) (he : 0 ≤ e) (hd : 0 ≤ d) (hdM : d ≤ M) :
    (-e ≤ e - d ∧ e - d ≤ e) ∨ (-M ≤ e - d ∧ e - d ≤ M) := by
  omega

/-- The same for `e ≤ 0` (the step `d ≤ 0` again points toward the target). -/
theorem capped_step_nonpos (e d M : Int) (he : e ≤ 0) (hd : d ≤ 0) (hdM : -M ≤ d) :
    (e ≤ e - d ∧ e - d ≤ -e) ∨ (-M ≤ e - d ∧ e - d ≤ M) := by
  omega

/-- Absolute-value form: |e − d| ≤ max(|e|, M). -/
theorem capped_step_invariant (e d M : Int) (hsign : (0 ≤ e ∧ 0 ≤ d) ∨ (e ≤ 0 ∧ d ≤ 0))
    (hcap : -M ≤ d ∧ d ≤ M) :
    (e - d).natAbs ≤ max e.natAbs M.natAbs := by
  omega

/-! ## 2. Induction along a trajectory -/

/-- If every step satisfies aₖ₊₁ ≤ max(aₖ, M) (aₖ = |eₖ| in any units), then
aₙ ≤ max(a₀, M) for all n. Applied from any start j this is the bound
|eₙ| ≤ max(|eⱼ|, 2·max_{j≤k<n} √Σ_reg,k,ii) of CRITERIA.md §4 (with M the
envelope maximum over the window). -/
theorem trajectory_bound (a : Nat → Nat) (M : Nat) (h : ∀ k, a (k + 1) ≤ max (a k) M) :
    ∀ n, a n ≤ max (a 0) M
  | 0 => by omega
  | n + 1 => by
    have ih := trajectory_bound a M h n
    have hk := h n
    omega

/-- Once inside the interval [0, M], a trajectory stays inside. -/
theorem stays_inside (a : Nat → Nat) (M j : Nat) (h : ∀ k, a (k + 1) ≤ max (a k) M)
    (hj : a j ≤ M) : ∀ n, a (j + n) ≤ M
  | 0 => by simpa using hj
  | n + 1 => by
    have ih := stays_inside a M j h hj n
    have hk := h (j + n)
    have : j + (n + 1) = j + n + 1 := by omega
    rw [this]; omega

/-! ## 3. Component bound of a Mahalanobis trust region (2-D)

For SPD Σ = [[a, c], [c, b]] (a > 0, ab − c² > 0) and Δ = (x₁, x₂):
Δᵀ Σ⁻¹ Δ = (b x₁² − 2c x₁x₂ + a x₂²)/det, and
a·(b x₁² − 2c x₁x₂ + a x₂²) − det·x₁² = (c x₁ − a x₂)² ≥ 0,
so Δᵀ Σ⁻¹ Δ ≥ x₁²/a: the trust region ‖Δ‖ ≤ 2 forces |x₁| ≤ 2√a. -/
theorem mahalanobis_component_identity (a b c x₁ x₂ : Int) :
    a * (b*x₁*x₁ - 2*c*x₁*x₂ + a*x₂*x₂) - (a*b - c*c)*x₁*x₁ = (c*x₁ - a*x₂)*(c*x₁ - a*x₂) := by
  grind

theorem sq_nonneg' (t : Int) : 0 ≤ t*t := by
  rcases Int.le_total 0 t with h | h
  · exact Int.mul_nonneg h h
  · have h' : 0 ≤ -t := by omega
    have := Int.mul_nonneg h' h'
    rwa [Int.neg_mul_neg] at this

theorem mahalanobis_component_bound (a b c x₁ x₂ : Int) :
    (a*b - c*c)*x₁*x₁ ≤ a * (b*x₁*x₁ - 2*c*x₁*x₂ + a*x₂*x₂) := by
  have h := mahalanobis_component_identity a b c x₁ x₂
  have := sq_nonneg' (c*x₁ - a*x₂)
  omega

/-! ## 4. Local stability of the reduced map at the fixed point

Scaled integers: dt·pᵢ = aᵢ/b with b > 0. Mean modes 1 − aᵢ/b, covariance
modes 1 − (aᵢ + aⱼ)/b (gi003b B3 confirms these multipliers numerically to
≤ 4.4e-16). With 0 < a₁ ≤ a₂ all five multipliers lie in (−1, 1) iff a₂ < b,
i.e. dt·λmax(P) < 1. -/
theorem mode_stable (s b : Int) (_hb : 0 < b) : (-b < b - s ∧ b - s < b) ↔ (0 < s ∧ s < 2*b) := by
  omega

theorem local_stability_iff (a₁ a₂ b : Int) (hb : 0 < b) (h1 : 0 < a₁) (h12 : a₁ ≤ a₂) :
    ((-b < b - a₁ ∧ b - a₁ < b) ∧ (-b < b - a₂ ∧ b - a₂ < b) ∧
     (-b < b - 2*a₁ ∧ b - 2*a₁ < b) ∧ (-b < b - (a₁ + a₂) ∧ b - (a₁ + a₂) < b) ∧
     (-b < b - 2*a₂ ∧ b - 2*a₂ < b)) ↔ a₂ < b := by
  omega

/-- The covariance block decides: mean modes are stable on the wider range a < 2b. -/
theorem mean_modes_wider (a b : Int) (hb : 0 < b) (_ha : 0 < a) (hcov : a < b) : a < 2*b := by
  omega

/-! ## 5. Doubling horizon

If a separation at least doubles per step (finite-time exponent ≥ ln 2), then
after n steps it is at least 2ⁿ times its initial size: from one unit in the
last place (2⁻⁵² relative) to order one within 52 steps. The measured exponent
0.56 per step (gi003b B2) gives the observed ~60-step horizon. -/
theorem doubling_horizon (d : Nat → Nat) (h : ∀ k, 2 * d k ≤ d (k + 1)) :
    ∀ n, 2^n * d 0 ≤ d n
  | 0 => by simp
  | n + 1 => by
    have ih := doubling_horizon d h n
    have hk := h n
    rw [Nat.pow_succ]
    calc 2^n * 2 * d 0 = 2 * (2^n * d 0) := by rw [Nat.mul_comm (2^n) 2, Nat.mul_assoc]
      _ ≤ 2 * d n := Nat.mul_le_mul_left 2 ih
      _ ≤ d (n + 1) := hk

end GI003
