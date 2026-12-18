import FMProof.Shape
import FMProof.Information
import Mathlib.Probability.Distributions.Gaussian
import Mathlib.Tactic.Measurability

/-! The actual (t,z) reference measure for the binary channel.
Given label ±1 the rescaled observation has density N(±a,1). -/
noncomputable section
open MeasureTheory ProbabilityTheory Set Filter
namespace FMProof.Binary
abbrev Obs := ℝ × ℝ
def base : Measure Obs := times.prod volume
def a (t : ℝ) := t/(1-t)
def pdf (s : ℝ) (w : Obs) := gaussianPDFReal (s*a w.1) 1 w.2
def q (w : Obs) := (pdf 1 w + pdf (-1) w)/2
def r (w : Obs) := (pdf 1 w - pdf (-1) w)/(pdf 1 w + pdf (-1) w)
def cc (w : Obs) := 1 - (r w)^2
def H : ℝ → ℝ := avg base q cc

theorem unit_noise {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1) (y n : ℝ) :
    ((1-t)*n+t*y)/(1-t) = a t*y+n := by
  have h := (sub_pos.mpr ht.2).ne'
  unfold a
  field_simp
  ring

theorem pdf_pos (s : ℝ) (w : Obs) : 0 < pdf s w :=
  gaussianPDFReal_pos _ _ _ one_ne_zero

theorem q_pos (w : Obs) : 0 < q w := half_pos (add_pos (pdf_pos 1 w) (pdf_pos (-1) w))

theorem r_range (w : Obs) : -1 < r w ∧ r w < 1 := by
  have hp := pdf_pos 1 w
  have hn := pdf_pos (-1) w
  unfold r
  rw [lt_div_iff₀ (add_pos hp hn), div_lt_iff₀ (add_pos hp hn)]
  constructor <;> linarith

theorem cc_mem (w : Obs) : cc w ∈ Ioc (0:ℝ) 1 := by
  have h := r_range w
  unfold cc
  constructor
  · nlinarith [mul_pos (sub_pos.mpr h.1) (sub_pos.mpr h.2)]
  · linarith [sq_nonneg (r w)]

theorem pdf_factor (w : Obs) (s : ℝ) (hs : s^2 = 1) :
    pdf s w = ((Real.sqrt (2*Real.pi))⁻¹ * Real.exp (-(w.2^2 + (a w.1)^2)/2)) *
      Real.exp (s*(a w.1*w.2)) := by
  unfold pdf gaussianPDFReal
  rw [NNReal.coe_one, mul_one, mul_one, mul_assoc, ← Real.exp_add]
  congr 2
  linear_combination -(a w.1)^2/2 * hs

theorem r_eq_tanh (w : Obs) : r w = Real.tanh (a w.1*w.2) := by
  have h : (Real.sqrt (2*Real.pi))⁻¹ * Real.exp (-(w.2^2 + (a w.1)^2)/2) ≠ 0 := by positivity
  unfold r
  rw [pdf_factor w 1 (by norm_num), pdf_factor w (-1) (by norm_num),
    one_mul, neg_one_mul, ← mul_sub, ← mul_add, mul_div_mul_left _ _ h,
    Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, div_div_div_cancel_right₀]
  norm_num

theorem cc_interior : ∀ᵐ w ∂base, cc w ∈ Ioo (0:ℝ) 1 := by
  have ht : ∀ᵐ t ∂times, t ∈ Ioo (0:ℝ) 1 := ae_restrict_mem measurableSet_Ioo
  have hz : ∀ᵐ z : ℝ ∂volume, z ≠ 0 := by simp [ae_iff]
  unfold base
  filter_upwards [Measure.quasiMeasurePreserving_fst.ae ht,
    Measure.quasiMeasurePreserving_snd.ae hz] with w hw hwz
  have hne : r w ≠ 0 := by
    intro he
    have hsum := (add_pos (pdf_pos 1 w) (pdf_pos (-1) w)).ne'
    have heq := sub_eq_zero.mp ((div_eq_zero_iff.mp he).resolve_right hsum)
    unfold pdf gaussianPDFReal at heq
    simp only [NNReal.coe_one, mul_one, one_mul, neg_one_mul] at heq
    have e := Real.exp_injective (mul_left_cancel₀ (by positivity : (Real.sqrt (2*Real.pi))⁻¹ ≠ 0) heq)
    have hn : a w.1 * w.2 ≠ 0 := mul_ne_zero
      (div_ne_zero hw.1.ne' (sub_pos.mpr hw.2).ne') hwz
    apply hn
    linarith
  exact ⟨(cc_mem w).1, sub_lt_self 1 (sq_pos_of_ne_zero hne)⟩

@[measurability] theorem pdf_meas (s : ℝ) : Measurable (pdf s) := by
  unfold pdf gaussianPDFReal a
  fun_prop

@[measurability] theorem q_meas : Measurable q := by
  exact ((pdf_meas 1).add (pdf_meas (-1))).div_const 2

@[measurability] theorem r_meas : Measurable r :=
  ((pdf_meas 1).sub (pdf_meas (-1))).div ((pdf_meas 1).add (pdf_meas (-1)))

@[measurability] theorem cc_meas : Measurable cc := measurable_const.sub (r_meas.pow_const 2)

theorem pdf_int (s : ℝ) : Integrable (pdf s) base := by
  unfold base
  apply (integrable_prod_iff (pdf_meas s).aestronglyMeasurable).mpr
  refine ⟨Eventually.of_forall (fun t => integrable_gaussianPDFReal (s*a t) 1), ?_⟩
  refine (integrable_const (μ := times) (1:ℝ)).congr (Eventually.of_forall ?_)
  intro t
  simp_rw [Real.norm_eq_abs, abs_of_pos (pdf_pos _ _)]
  exact (integral_gaussianPDFReal_eq_one (s*a t) (one_ne_zero : (1:NNReal) ≠ 0)).symm

theorem pdf_one (s : ℝ) : (∫ w, pdf s w ∂base) = 1 := by
  unfold base
  rw [integral_prod _ (pdf_int s)]
  change (∫ t, ∫ z, gaussianPDFReal (s*a t) 1 z ∂volume ∂times) = 1
  simp [integral_gaussianPDFReal_eq_one]

theorem q_int : Integrable q base := ((pdf_int 1).add (pdf_int (-1))).div_const 2

theorem q_one : (∫ w, q w ∂base) = 1 := by
  unfold q
  rw [integral_div, integral_add (pdf_int 1) (pdf_int (-1)), pdf_one, pdf_one]
  norm_num

instance baseNZ : NeZero base := by
  constructor
  intro he
  have h := q_one
  rw [he, integral_zero_measure] at h
  exact zero_ne_one h

theorem f_int (v : ℝ) (hv : v ∈ Icc (0:ℝ) 1) :
    Integrable (fun w => q w * f (cc w) v) base := by
  have hm : Measurable (fun w => q w * f (cc w) v) := by
    unfold f den
    measurability
  apply q_int.mono' hm.aestronglyMeasurable
  filter_upwards with w
  have hb := f_bounds (cc_mem w) hv
  rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (q_pos w).le hb.1)]
  exact mul_le_of_le_one_right (q_pos w).le hb.2

theorem H_shape : H 0 = 0 ∧ StrictMonoOn H (Icc (0:ℝ) 1) ∧
    StrictConcaveOn ℝ (Icc (0:ℝ) 1) H :=
  avg_shape (Eventually.of_forall q_pos) cc_interior f_int

end FMProof.Binary
