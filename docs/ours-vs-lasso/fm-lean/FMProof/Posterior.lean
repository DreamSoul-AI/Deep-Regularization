import FMProof.Shape
import Mathlib.Tactic.LinearCombination

noncomputable section
open Set
namespace FMProof.Binary

def v (m : ℝ) := 1 - m^2
def post (m r : ℝ) := (m+r)/(1+m*r)
def bayes (m r : ℝ) := v m * (1-r^2) / (1+m*r)
def loss (m r d : ℝ) :=
  ((1+m)/2)*(1+r)*(1-d)^2 + ((1-m)/2)*(1-r)*(-1-d)^2

theorem v_mem {m : ℝ} (hm : m ∈ Icc (-1:ℝ) 1) : v m ∈ Icc (0:ℝ) 1 := by
  unfold v
  constructor
  · nlinarith [mul_nonneg (sub_nonneg.mpr hm.1) (sub_nonneg.mpr hm.2)]
  · linarith [sq_nonneg m]

theorem direct (m d : ℝ) :
    ((1+m)/2)*(1-d)^2 + ((1-m)/2)*(-1-d)^2 = v m + (d-m)^2 := by
  unfold v
  ring

theorem mix_pos {m r : ℝ} (hm : m ∈ Icc (-1:ℝ) 1) (hr : -1 < r ∧ r < 1) :
    0 < 1 + m*r := by
  rcases le_total 0 r with h|h
  · nlinarith [hm.1, hr.2]
  · nlinarith [hm.2, hr.1]

theorem post_variance {m r : ℝ} (h : 0 < 1+m*r) :
    1 - post m r ^ 2 = v m * (1-r^2)/(1+m*r)^2 := by
  unfold post v
  field_simp
  ring

theorem bayes_decomp {m r : ℝ} (hh : 0 < 1+m*r) (d : ℝ) :
    loss m r d = bayes m r + (1+m*r)*(d-post m r)^2 := by
  unfold loss bayes v post
  field_simp
  ring

theorem bayes_bounds {m r : ℝ} (hm : m ∈ Icc (-1:ℝ) 1) (hr : -1 < r ∧ r < 1) :
    0 ≤ bayes m r ∧ bayes m r ≤ 2 := by
  have hd := mix_pos hm hr
  have he : bayes m r = (1+m*r) * (1 - post m r ^ 2) := by
    rw [post_variance hd]
    unfold bayes
    field_simp
    ring
  constructor
  · exact div_nonneg (mul_nonneg (v_mem hm).1 (v_mem ⟨hr.1.le,hr.2.le⟩).1) hd.le
  · rw [he]
    have h := mix_pos hm (show -1 < -r ∧ -r < 1 by constructor <;> linarith [hr.1,hr.2])
    exact (mul_le_of_le_one_right hd.le (sub_le_self _ (sq_nonneg _))).trans (by linarith)

theorem mirror {m r : ℝ} (hm : m ∈ Icc (-1:ℝ) 1) (hr : -1 < r ∧ r < 1) :
    (bayes m r + bayes m (-r)) / 2 = f (1-r^2) (v m) := by
  have h1 := mix_pos hm hr
  have h2 := mix_pos hm (show -1 < -r ∧ -r < 1 by constructor <;> linarith [hr.1,hr.2])
  have hc : 1-r^2 ∈ Ioc (0:ℝ) 1 := by
    constructor
    · nlinarith [mul_pos (sub_pos.mpr hr.1) (sub_pos.mpr hr.2)]
    · linarith [sq_nonneg r]
  have h3 := den_pos hc (v_mem hm).1
  unfold bayes f
  have h4 : 0 < 1-m*r := by linarith
  rw [mul_neg, ← sub_eq_add_neg, neg_sq]
  field_simp [h4.ne', h1.ne', h3.ne']
  unfold v den
  ring

end FMProof.Binary
