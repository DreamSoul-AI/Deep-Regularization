import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

noncomputable section
open Set
namespace FMProof.Method

/-- The scalar identity holds for every coordinate and hence for a sum of squares. -/
theorem endpoint (t y n d : ℝ) (ht : t ≠ 1) :
    (1-t)^2 * ((d-((1-t)*n+t*y))/(1-t)-(y-n))^2 = (d-y)^2 := by
  have hn : 1-t ≠ 0 := sub_ne_zero.mpr (Ne.symm ht)
  field_simp
  ring

theorem endpoint_vector {ι : Type*} [Fintype ι] (t : ℝ) (y n d : ι → ℝ) (ht : t ≠ 1) :
    (1-t)^2 * (∑ i, ((d i-((1-t)*n i+t*y i))/(1-t)-(y i-n i))^2) =
      ∑ i, (d i-y i)^2 := by
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun i _ => endpoint t (y i) (n i) (d i) ht)

theorem simplex_distance {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x y : E) {k : ℝ} (hx : ‖x‖^2 = k-1) (hy : ‖y‖^2 = k-1)
    (hxy : (inner x y : ℝ) = -1) : ‖x-y‖^2 = 2*k := by
  rw [norm_sub_sq_real, hx, hy, hxy]
  ring

theorem score_rescale {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (W : E) (g a : ℝ) (ha : a ≠ 0) :
    (a*g) • (a⁻¹ • W) = g • W ∧ |a*g| * ‖a⁻¹ • W‖ = |g| * ‖W‖ := by
  have h : (a*g) • (a⁻¹ • W) = g • W := by
    rw [smul_smul, show a*g*a⁻¹ = g by field_simp]
  refine ⟨h, ?_⟩
  simpa only [norm_smul, Real.norm_eq_abs] using congrArg norm h

theorem admm_square (g z u ρ : ℝ) :
    ρ/2*(g-z+u)^2-ρ/2*u^2 = ρ*u*(g-z)+ρ/2*(g-z)^2 := by ring

def shrink (w A C ρ : ℝ) :=
  if A = 0 then 0 else (if w < 0 then (-1:ℝ) else 1) * max (|w| - C/(ρ*A)) 0

theorem survives {A C ρ : ℝ} (hA : 0 ≤ A) (hC : 0 < C) (hρ : 0 < ρ) (w : ℝ) :
    shrink w A C ρ ≠ 0 ↔ A*|w| > C/ρ := by
  have hp : 0 < C/ρ := div_pos hC hρ
  rcases hA.eq_or_lt with h|h
  · simp [← h, shrink, hp.le]
  have h' : A ≠ 0 := h.ne'
  have hs : A*|w| > C/ρ ↔ 0 < |w|-C/(ρ*A) := by
    rw [sub_pos, ← div_div, div_lt_iff₀ h, mul_comm A]
  rw [hs]
  unfold shrink
  rw [if_neg h']
  constructor
  · intro hn
    apply lt_of_not_ge
    intro hnon
    apply hn
    rw [max_eq_right hnon, mul_zero]
  · intro hg
    have hs' : (if w < 0 then (-1:ℝ) else 1) ≠ 0 := by split <;> norm_num
    exact mul_ne_zero hs' (ne_of_gt (lt_of_lt_of_le hg (le_max_left _ _)))

theorem first_update {A C ρ : ℝ} (hA : 0 ≤ A) (hC : 0 < C) (hρ : 0 < ρ) (g : ℝ) :
    shrink (g+0) A C ρ ≠ 0 ↔ |g| * A > C/ρ := by
  rw [survives hA hC hρ, add_zero, mul_comm]

theorem radial_support {τ : ℝ} (ht : 1 ≤ τ) (h : ℝ) : τ*h ≠ 0 ↔ h ≠ 0 := by
  simp [show τ ≠ 0 by linarith]

def poly (b x : ℝ) := (x^2-1)^2/4 - b*x

theorem strict_min {b u x : ℝ} (hu : 1 ≤ u) (hx : 1 ≤ x)
    (h : u^3-u=b) (hne : x ≠ u) : poly b u < poly b x := by
  have hg : poly b x - poly b u = (x-u)^2 * ((x+u)^2+2*(u^2-1))/4 := by
    rw [← h]
    unfold poly
    ring
  rw [← sub_pos, hg]
  have h1 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  have h2 : 0 < (x+u)^2+2*(u^2-1) := by nlinarith
  positivity

theorem cubic_root {b : ℝ} (hb : 0 ≤ b) :
    ∃! τ : ℝ, 1 ≤ τ ∧ τ^3-τ=b := by
  have hm : b ∈ Icc ((1:ℝ)^3-1) ((1+b)^3-(1+b)) := by
    constructor
    · linarith
    · nlinarith [pow_nonneg hb 3]
  obtain ⟨u,hu,he⟩ := intermediate_value_Icc (show 1 ≤ 1+b by linarith)
    (f := fun t : ℝ => t^3-t) (by fun_prop) hm
  refine ⟨u, ⟨hu.1, he⟩, ?_⟩
  rintro x ⟨hx,hx'⟩
  by_contra hne
  exact not_le_of_gt (strict_min hu.1 hx he hne) (strict_min hx hu.1 hx' (Ne.symm hne)).le

theorem root_minimizes {b : ℝ} (hb : 0 ≤ b) :
    ∃! u : ℝ, 1 ≤ u ∧ ∀ x ≥ 1, poly b u ≤ poly b x := by
  obtain ⟨u, ⟨hu,he⟩, _⟩ := cubic_root hb
  refine ⟨u, ⟨hu, ?_⟩, ?_⟩
  · intro x hx
    by_cases h : x = u
    · exact h ▸ le_rfl
    · exact (strict_min hu hx he h).le
  · rintro x ⟨hx,hmin⟩
    by_contra hn
    exact not_le_of_gt (strict_min hu hx he hn) (hmin u hu)

end FMProof.Method
