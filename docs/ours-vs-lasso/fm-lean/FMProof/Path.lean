import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FunProp

/-! The analytic reduction for Proposition 1. Information curves are in nats.
The Gaussian I-MMSE theorem is an explicit input, not a declared axiom. -/
noncomputable section
open Set MeasureTheory Filter
open scoped Topology Interval
namespace FMProof

def snr (t : ℝ) := t^2 / (1-t)^2
def weight (t : ℝ) := (1-t)^3/t
def kernel (t : ℝ) := (1-t)^2 * (1+2*t) / t^2

theorem kernel_pos {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1) : 0 < kernel t := by
  obtain ⟨h, h'⟩ := ht
  have : 0 < 1-t := sub_pos.mpr h'
  unfold kernel
  positivity

theorem snr_diff {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1) :
    HasDerivAt snr (2*t / (1-t)^3) t := by
  have h : 1-t ≠ 0 := (sub_pos.mpr ht.2).ne'
  have hf := ((hasDerivAt_id' t).pow 2).div
    (((hasDerivAt_id' t).const_sub 1).pow 2) (pow_ne_zero 2 h)
  convert hf using 1
  simp only [snr, Nat.cast_ofNat, Nat.reduceSub, pow_one]
  field_simp
  ring

theorem weight_diff {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1) :
    HasDerivAt weight (-kernel t) t := by
  have h := ht.1.ne'
  have hf := (((hasDerivAt_id' t).const_sub 1).pow 3).div (hasDerivAt_id' t) h
  convert hf using 1
  simp only [weight, kernel, Nat.cast_ofNat, Nat.reduceSub, pow_one]
  field_simp
  ring

/-- Two conditional information curves and the corresponding sum-of-squares MMSEs.
Input data are channel properties, independent of any claim about trained gates. -/
structure Channel where
  small : ℝ → ℝ
  big : ℝ → ℝ
  ms : ℝ → ℝ
  mt : ℝ → ℝ
  bound : ℝ
  small0 : small 0 = 0
  big0 : big 0 = 0
  smallCont : ContinuousOn small (Ici 0)
  bigCont : ContinuousOn big (Ici 0)
  immseS : ∀ x, 0 < x → HasDerivAt small (ms x / 2) x
  immseT : ∀ x, 0 < x → HasDerivAt big (mt x / 2) x
  order : ∀ x, 0 < x → mt x ≤ ms x
  bounded : ∀ x, 0 < x → ms x - mt x ≤ bound
  intS : IntervalIntegrable (fun t => ms (snr t)) volume 0 1
  intT : IntervalIntegrable (fun t => mt (snr t)) volume 0 1

namespace Channel
variable (c : Channel)

def J (x : ℝ) := c.small x - c.big x
def gap (x : ℝ) := c.ms x - c.mt x
def integrand (t : ℝ) := kernel t * c.J (snr t)
def boundary (t : ℝ) := weight t * c.J (snr t)
def risk (m : ℝ → ℝ) (p : ℝ) := (∫ t in (0:ℝ)..1, m (snr t)) / p

theorem j_deriv {x : ℝ} (hx : 0 < x) :
    HasDerivAt c.J (c.gap x / 2) x := by
  unfold J gap
  rw [sub_div]
  exact (c.immseS x hx).sub (c.immseT x hx)

theorem j_bounds {x : ℝ} (hx : 0 < x) :
    0 ≤ c.J x ∧ c.J x ≤ c.bound / 2 * x := by
  have hcont : ContinuousOn c.J (Icc 0 x) :=
    (c.smallCont.sub c.bigCont).mono Icc_subset_Ici_self
  obtain ⟨y,hy,he⟩ := exists_hasDerivAt_eq_slope c.J (fun u => c.gap u / 2)
    hx hcont (fun _ hu => c.j_deriv hu.1)
  have h0 : c.J 0 = 0 := by simp [J, c.small0, c.big0]
  rw [h0, sub_zero, sub_zero] at he
  rw [← (eq_div_iff hx.ne').mp he]
  have ho : 0 ≤ c.gap y := sub_nonneg.mpr (c.order y hy.1)
  have hb : c.gap y ≤ c.bound := c.bounded y hy.1
  exact ⟨by positivity, mul_le_mul_of_nonneg_right (by linarith) hx.le⟩

theorem snr_pos {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1) : 0 < snr t := by
  exact div_pos (pow_pos ht.1 _) (pow_pos (sub_pos.mpr ht.2) _)

theorem boundary_bounds {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1) :
    0 ≤ c.boundary t ∧ c.boundary t ≤ c.bound / 2 * t * (1-t) := by
  have h := ht.1
  have k : 0 < 1-t := sub_pos.mpr ht.2
  have hw : 0 < weight t := by unfold weight; positivity
  have j := c.j_bounds (snr_pos ht)
  refine ⟨mul_nonneg hw.le j.1, (mul_le_mul_of_nonneg_left j.2 hw.le).trans_eq ?_⟩
  unfold weight snr
  field_simp
  ring

theorem bd_deriv {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1) :
    HasDerivAt c.boundary (c.gap (snr t) - c.integrand t) t := by
  have ht0 := ht.1.ne'
  have ht1 := (sub_pos.mpr ht.2).ne'
  have hf := (weight_diff ht).mul ((c.j_deriv (snr_pos ht)).comp t (snr_diff ht))
  convert hf using 1
  simp only [boundary, integrand, weight, Function.comp_apply]
  field_simp
  ring

theorem integrand_bounds {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1) :
    0 ≤ c.integrand t ∧ c.integrand t ≤ 3 * c.bound / 2 := by
  have h := ht.1
  have k : 0 < 1-t := sub_pos.mpr ht.2
  have hk := kernel_pos ht
  have j := c.j_bounds (snr_pos ht)
  have hb : 0 ≤ c.bound := (sub_nonneg.mpr (c.order 1 one_pos)).trans (c.bounded 1 one_pos)
  refine ⟨mul_nonneg hk.le j.1, (mul_le_mul_of_nonneg_left j.2 hk.le).trans ?_⟩
  calc
    _ = (1 + 2*t) * (c.bound/2) := by unfold kernel snr; field_simp; ring
    _ ≤ 3 * c.bound / 2 := by nlinarith [mul_nonneg k.le hb]


theorem integrable_info : IntervalIntegrable c.integrand volume 0 1 := by
  rw [intervalIntegrable_iff_integrableOn_Ioo_of_le zero_le_one]
  have hcont : ContinuousOn c.integrand (Ioo 0 1) := by
    intro t ht
    have hJ := (c.j_deriv (snr_pos ht)).continuousAt.comp
      (snr_diff ht).continuousAt
    have hk : ContinuousAt kernel t := by
      unfold kernel
      exact (by fun_prop : ContinuousAt (fun s : ℝ => (1-s)^2 * (1+2*s)) t).div
        (by fun_prop : ContinuousAt (fun s : ℝ => s^2) t) (pow_ne_zero 2 ht.1.ne')
    exact (hk.mul hJ).continuousWithinAt
  apply (integrableOn_const (C := 3*c.bound/2) (s := Ioo (0:ℝ) 1)
    (μ := volume) |>.mpr (Or.inr measure_Ioo_lt_top)).mono' (hcont.aestronglyMeasurable measurableSet_Ioo)
  filter_upwards [ae_restrict_mem (μ := volume) measurableSet_Ioo] with t ht
  have h := c.integrand_bounds ht
  rw [Real.norm_eq_abs, abs_of_nonneg h.1]
  exact h.2

theorem boundary_left : Tendsto c.boundary (𝓝[>] (0:ℝ)) (𝓝 0) := by
  have ht : Tendsto (fun t : ℝ => c.bound / 2 * t * (1-t)) (𝓝[>] 0) (𝓝 0) := by
    simpa using (show Continuous (fun t : ℝ => c.bound / 2 * t * (1-t)) by fun_prop).continuousWithinAt (s := Ioi 0) (x := 0) |>.tendsto
  have hi : ∀ᶠ t in 𝓝[>] (0:ℝ), t ∈ Ioo (0:ℝ) 1 := Ioo_mem_nhdsGT zero_lt_one
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (hi.mono fun _ h => (c.boundary_bounds h).1) (hi.mono fun _ h => (c.boundary_bounds h).2)

theorem boundary_right : Tendsto c.boundary (𝓝[<] (1:ℝ)) (𝓝 0) := by
  have ht : Tendsto (fun t : ℝ => c.bound / 2 * t * (1-t)) (𝓝[<] 1) (𝓝 0) := by
    simpa using (show Continuous (fun t : ℝ => c.bound / 2 * t * (1-t)) by fun_prop).continuousWithinAt (s := Iio 1) (x := 1) |>.tendsto
  have hi : ∀ᶠ t in 𝓝[<] (1:ℝ), t ∈ Ioo (0:ℝ) 1 := Ioo_mem_nhdsLT zero_lt_one
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (hi.mono fun _ h => (c.boundary_bounds h).1) (hi.mono fun _ h => (c.boundary_bounds h).2)

theorem proposition_one (p : ℝ) (hp : 0 < p) :
    risk c.ms p - risk c.mt p =
    (1/p) * ∫ t in (0:ℝ)..1, kernel t * c.J (snr t) := by
  have hg : IntervalIntegrable (fun t => c.gap (snr t)) volume 0 1 := c.intS.sub c.intT
  have he := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_tendsto
    zero_lt_one (fun t ht => c.bd_deriv ht) (hg.sub c.integrable_info)
    c.boundary_left c.boundary_right
  rw [intervalIntegral.integral_sub hg c.integrable_info, sub_self, sub_eq_zero] at he
  change risk c.ms p - risk c.mt p = (1/p) * ∫ t in (0:ℝ)..1, c.integrand t
  rw [← he]
  unfold risk gap
  rw [intervalIntegral.integral_sub c.intS c.intT]
  field_simp


end Channel
end FMProof
