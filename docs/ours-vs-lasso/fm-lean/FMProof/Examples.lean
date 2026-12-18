import FMProof.Gaussian
import FMProof.Posterior

/-! Worked examples in the manuscript. Expectations are exact rational weights. -/
noncomputable section
open Set
namespace FMProof.Binary

/-- The direct loss ties for a reveal probability 1-v. -/
theorem reveal_tie (u : ℝ) : (1-u)*0 + u*1 = u := by ring

theorem reveal_wins {u : ℝ} (hu : u ∈ Ioo (0:ℝ) 1) :
    (1-u)*H 0 + u*H 1 < H u := by
  have h := H_shape.2.2.2 (left_mem_Icc.mpr zero_le_one)
    (right_mem_Icc.mpr zero_le_one) zero_ne_one (sub_pos.mpr hu.2) hu.1
    (show 1-u+u=1 by ring)
  simpa only [smul_eq_mul, mul_zero, mul_one, zero_add] using h

/-- Binary symmetric flip rate 1/10 gives posterior means ±4/5.
The erasure channel gives ±1 or 0. The best errors agree on the direct task. -/
theorem example_90_64 :
    v (1 - 2*(1/10)) = 36/100 ∧
    v (-(1 - 2*(1/10))) = 36/100 ∧
    (64/100)*v 1 + (36/100)*v 0 = 36/100 ∧
    (64/100)*H (v 1) + (36/100)*H (v 0) < H (v (1 - 2*(1/10))) := by
  have h := reveal_wins (show (36:ℝ)/100 ∈ Ioo 0 1 by constructor <;> norm_num)
  norm_num [v] at h ⊢
  exact h

def parity (i j : Bool) : ℝ := if i = j then -1 else 1

theorem xor_row (i : Bool) :
    (parity i false + parity i true)/2 = 0 ∧
    (parity false i + parity true i)/2 = 0 ∧
    v (parity i false) = 0 ∧ v (parity i true) = 0 := by
  cases i <;> norm_num [parity,v]

theorem xor_gain (i j : Bool) :
    H (v 0) - H (v ((parity i false + parity i true)/2)) = 0 ∧
    0 < H (v ((parity i false + parity i true)/2)) - H (v (parity i j)) := by
  have hi := H_shape.2.1 (left_mem_Icc.mpr zero_le_one)
    (right_mem_Icc.mpr zero_le_one) zero_lt_one
  rw [(xor_row i).1, sub_self]
  have hj : v (parity i j) = 0 := by
    cases j
    · exact (xor_row i).2.2.1
    · exact (xor_row i).2.2.2
  rw [hj, show v 0 = 1 by norm_num [v]]
  exact ⟨rfl, sub_pos.mpr hi⟩

/-- The only possible variances in fair XOR are 0 and 1.
All subset risks on that scale are therefore proportional. -/
theorem xor_same_scale {u : ℝ} (h : u = 0 ∨ u = 1) : H u = u * H 1 := by
  rcases h with rfl|rfl <;> simp [H_shape.1]

end FMProof.Binary
