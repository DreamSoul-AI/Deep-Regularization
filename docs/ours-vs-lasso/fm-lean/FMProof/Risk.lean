import FMProof.Gaussian
import FMProof.Posterior

/-! Proposition 2 in the binary conditional-law parametrization.
A feature observation x determines P(Y=+1|x)=(1+m(x))/2.
Both optima below range over measurable predictors of finite risk. -/
noncomputable section
open Set MeasureTheory Filter ProbabilityTheory
namespace FMProof.Binary

local instance : SFinite base := by unfold base; infer_instance

def row (m d : ℝ) (w : Obs) :=
    ((1+m)/2)*pdf 1 w*(1-d)^2 + ((1-m)/2)*pdf (-1) w*(-1-d)^2
def best (m : ℝ) (w : Obs) := q w * bayes m (r w)
def reflZ : Obs ≃ᵐ Obs := (MeasurableEquiv.refl ℝ).prodCongr (MeasurableEquiv.neg ℝ)

theorem reflect : MeasurePreserving reflZ base base :=
  (MeasurePreserving.id times).prod (Measure.measurePreserving_neg volume)

theorem pdf_flip (w : Obs) (s : ℝ) : pdf s (reflZ w) = pdf (-s) w := by
  change gaussianPDFReal (s*a w.1) 1 (-w.2) = _
  unfold pdf gaussianPDFReal
  rw [show -w.2 - s*a w.1 = -(w.2- -s*a w.1) by ring, neg_sq]

theorem q_flip (w : Obs) : q (reflZ w) = q w := by
  unfold q
  rw [pdf_flip, pdf_flip, neg_neg, add_comm]

theorem r_flip (w : Obs) : r (reflZ w) = -r w := by
  unfold r
  rw [pdf_flip, pdf_flip, neg_neg, add_comm (pdf (-1) w), ← neg_div, neg_sub]

theorem row_id (m d : ℝ) (w : Obs) : row m d w = q w * loss m (r w) d := by
  have hs := add_pos (pdf_pos 1 w) (pdf_pos (-1) w)
  have hpos : pdf 1 w = q w * (1+r w) := by unfold q r; field_simp; ring
  have hneg : pdf (-1) w = q w * (1-r w) := by unfold q r; field_simp; ring
  unfold row
  rw [hpos, hneg]
  unfold loss
  ring

theorem row_decomp {m : ℝ} (hm : m ∈ Icc (-1:ℝ) 1) (w : Obs) (d : ℝ) :
    row m d w = best m w + q w*(1+m*r w)*(d-post m (r w))^2 := by
  rw [row_id, bayes_decomp (mix_pos hm (r_range w))]
  unfold best
  ring

theorem best_bound {m : ℝ} (hm : m ∈ Icc (-1:ℝ) 1) (w : Obs) :
    ‖best m w‖ ≤ q w * 2 := by
  have h := bayes_bounds hm (r_range w)
  unfold best
  rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (q_pos w).le h.1)]
  exact mul_le_mul_of_nonneg_left h.2 (q_pos w).le

theorem best_int {m : ℝ} (hm : m ∈ Icc (-1:ℝ) 1) : Integrable (best m) base := by
  have he : Measurable (best m) := by unfold best bayes v; measurability
  exact (q_int.mul_const 2).mono' he.aestronglyMeasurable (Eventually.of_forall (best_bound hm))

theorem best_mirror {m : ℝ} (hm : m ∈ Icc (-1:ℝ) 1) (w : Obs) :
    q w * f (cc w) (v m) = (best m w + best m (reflZ w))/2 := by
  unfold best cc
  rw [q_flip, r_flip, ← mirror hm (r_range w)]
  ring

theorem conditional_risk {m : ℝ} (hm : m ∈ Icc (-1:ℝ) 1) :
    (∫ w, best m w ∂base) = H (v m) := by
  have hr : Integrable (fun w => best m (reflZ w)) base :=
    (reflect.integrable_comp_emb reflZ.measurableEmbedding).mpr (best_int hm)
  unfold H avg
  simp_rw [best_mirror hm]
  rw [integral_div, integral_add (best_int hm) hr, reflect.integral_comp' (best m)]
  ring

variable {X : Type*} [MeasurableSpace X] {μ : Measure X} [IsProbabilityMeasure μ]
variable {m : X → ℝ}

def directLoss (m d : X → ℝ) (x : X) :=
  ((1+m x)/2)*(1-d x)^2 + ((1-m x)/2)*(-1-d x)^2
def fmLoss (m : X → ℝ) (d : X × Obs → ℝ) (x : X × Obs) :=
  row (m x.1) (d x) x.2
def fmOpt (m : X → ℝ) (x : X × Obs) := post (m x.1) (r x.2)
def attained {X : Type*} [MeasurableSpace X] (ν : Measure X)
    (lossFn : (X → ℝ) → X → ℝ) : Set ℝ :=
  {s | ∃ d, Measurable d ∧ Integrable (lossFn d) ν ∧ (∫ x, lossFn d x ∂ν) = s}

theorem direct_optimum (me : Measurable m) (hm : ∀ x, m x ∈ Icc (-1:ℝ) 1) :
    IsLeast (attained μ (directLoss m)) (∫ x, v (m x) ∂μ) := by
  have hme : Measurable (fun x => v (m x)) := by unfold v; measurability
  have hi : Integrable (fun x => v (m x)) μ := by
    apply (integrable_const (1:ℝ)).mono' hme.aestronglyMeasurable
    filter_upwards with x
    rw [Real.norm_eq_abs, abs_of_nonneg (v_mem (hm x)).1]
    exact (v_mem (hm x)).2
  constructor
  · refine ⟨m,me,?_⟩
    have he : directLoss m m = fun x => v (m x) := by
      funext x
      unfold directLoss
      rw [direct]
      ring
    rw [he]
    exact ⟨hi,rfl⟩
  · rintro y ⟨d,_,hid,rfl⟩
    apply integral_mono hi hid
    intro x
    unfold directLoss
    rw [direct]
    exact le_add_of_nonneg_right (sq_nonneg _)

set_option maxHeartbeats 600000 in
theorem fm_optimum (me : Measurable m) (hm : ∀ x, m x ∈ Icc (-1:ℝ) 1) :
    IsLeast (attained (μ.prod base) (fmLoss m)) (∫ x, H (v (m x)) ∂μ) := by
  let B : X × Obs → ℝ := fun x => best (m x.1) x.2
  have hq : Integrable (fun x : X × Obs => q x.2) (μ.prod base) := by
    have hme : Measurable (fun x : X × Obs => q x.2) := q_meas.comp measurable_snd
    apply (integrable_prod_iff hme.aestronglyMeasurable).mpr
    exact ⟨Eventually.of_forall fun _ => q_int, integrable_const (μ := μ) (∫ y, ‖q y‖ ∂base)⟩
  have hme : Measurable B := by
    unfold B best bayes v
    have h₁ : Measurable (fun p : X × Obs => q p.2) := q_meas.comp measurable_snd
    have h₂ : Measurable (fun p : X × Obs => r p.2) := r_meas.comp measurable_snd
    have h₃ : Measurable (fun p : X × Obs => m p.1) := me.comp measurable_fst
    have one : Measurable (fun _ : X × Obs => (1:ℝ)) := measurable_const
    exact h₁.mul (((one.sub (h₃.pow_const 2)).mul (one.sub (h₂.pow_const 2))).div
      (one.add (h₃.mul h₂)))
  have hi : Integrable B (μ.prod base) :=
    (hq.mul_const 2).mono' hme.aestronglyMeasurable
      (Eventually.of_forall fun x => best_bound (hm x.1) x.2)
  have he : (∫ x, B x ∂μ.prod base) = ∫ x, H (v (m x)) ∂μ := by
    rw [integral_prod _ hi]
    exact integral_congr_ae (Eventually.of_forall fun x => conditional_risk (hm x))
  rw [← he]
  constructor
  · have hpred : Measurable (fmOpt m) := by
      have hr : Measurable (fun p : X × Obs => r p.2) := r_meas.comp measurable_snd
      have hs : Measurable (fun p : X × Obs => m p.1) := me.comp measurable_fst
      unfold fmOpt post
      have one : Measurable (fun _ : X × Obs => (1:ℝ)) := measurable_const
      exact (hs.add hr).div (one.add (hs.mul hr))
    have heq : fmLoss m (fmOpt m) = B := by
      funext x
      unfold fmLoss fmOpt B
      rw [row_decomp (hm x.1)]
      ring
    refine ⟨fmOpt m,hpred,?_⟩
    rw [heq]
    exact ⟨hi,rfl⟩
  · rintro y ⟨d,_,hid,rfl⟩
    apply integral_mono hi hid
    intro x
    unfold fmLoss B
    rw [row_decomp (hm x.1)]
    exact le_add_of_nonneg_right (mul_nonneg
      (mul_pos (q_pos x.2) (mix_pos (hm x.1) (r_range x.2))).le (sq_nonneg _))

end FMProof.Binary
