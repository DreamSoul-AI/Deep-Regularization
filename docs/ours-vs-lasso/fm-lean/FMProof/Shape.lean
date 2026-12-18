import Mathlib.Analysis.Convex.Jensen
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

/-! A derivative-free proof of strict curvature, including the two endpoints. -/
noncomputable section
open Set MeasureTheory Filter
namespace FMProof.Binary

def den (c v : ℝ) := c + (1-c)*v
def f (c v : ℝ) := v*c/den c v

theorem den_pos {c v : ℝ} (hc : c ∈ Ioc (0:ℝ) 1) (hv : 0 ≤ v) : 0 < den c v :=
  add_pos_of_pos_of_nonneg hc.1 (mul_nonneg (sub_nonneg.mpr hc.2) hv)

theorem f_bounds {c v : ℝ} (hc : c ∈ Ioc (0:ℝ) 1) (hv : v ∈ Icc (0:ℝ) 1) :
    0 ≤ f c v ∧ f c v ≤ 1 := by
  have hd := den_pos hc hv.1
  refine ⟨div_nonneg (mul_nonneg hv.1 hc.1.le) hd.le, (div_le_iff₀ hd).mpr ?_⟩
  have h1 := mul_le_of_le_one_left hc.1.le hv.2
  have h2 := mul_nonneg (sub_nonneg.mpr hc.2) hv.1
  unfold den
  linarith

theorem diff {c x y : ℝ} (hx : 0 < den c x) (hy : 0 < den c y) :
    f c y - f c x = c^2*(y-x)/(den c y * den c x) := by
  unfold f
  field_simp
  unfold den
  ring

theorem inc {c : ℝ} (hc : c ∈ Ioc (0:ℝ) 1) : StrictMonoOn (f c) (Icc (0:ℝ) 1) := by
  intro x hx y hy hxy
  have h1 := den_pos hc hx.1
  have h2 := den_pos hc hy.1
  rw [← sub_pos, diff h1 h2]
  exact div_pos (mul_pos (pow_pos hc.1 2) (sub_pos.mpr hxy)) (mul_pos h2 h1)

/-- Explicit Jensen gap. The square is nonzero even for x=0 or y=1. -/
theorem conc {c : ℝ} (hc : c ∈ Ioo (0:ℝ) 1) :
    StrictConcaveOn ℝ (Icc (0:ℝ) 1) (f c) := by
  refine ⟨convex_Icc _ _, ?_⟩
  intro x hx y hy hxy a b ha hb hab
  simp only [smul_eq_mul]
  let z := a*x+b*y
  have hc' : c ∈ Ioc (0:ℝ) 1 := ⟨hc.1,hc.2.le⟩
  have dx := den_pos hc' hx.1
  have dy := den_pos hc' hy.1
  have dz := den_pos hc' (show 0 ≤ z from
    add_nonneg (mul_nonneg ha.le hx.1) (mul_nonneg hb.le hy.1))
  have zx : z-x = b*(y-x) := by unfold z; linear_combination x * hab
  have zy : z-y = a*(x-y) := by unfold z; linear_combination y * hab
  have gap :
      f c z - (a*f c x + b*f c y) =
        a*b*c^2*(1-c)*(x-y)^2 / (den c x * den c y * den c z) := by
    calc
      _ = a*(f c z-f c x)+b*(f c z-f c y) := by linear_combination -(f c z) * hab
      _ = _ := by
        rw [diff dx dz, diff dy dz, zx, zy]
        field_simp
        unfold den
        ring
  rw [← sub_pos, gap]
  have h0 := hc.1
  have h1 := sub_pos.mpr hc.2
  have h2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hxy)
  positivity

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

theorem integral_strict [NeZero μ] {g h : Ω → ℝ}
    (ig : Integrable g μ) (ih : Integrable h μ)
    (hlt : ∀ᵐ x ∂μ, g x < h x) :
    (∫ x, g x ∂μ) < ∫ x, h x ∂μ := by
  have hle : g ≤ᵐ[μ] h := hlt.mono fun _ h => h.le
  refine lt_of_le_of_ne (integral_mono_ae ig ih hle) ?_
  intro he
  obtain ⟨_,hl,hr⟩ := (hlt.and ((integral_eq_iff_of_ae_le ig ih hle).mp he)).exists
  exact hl.ne hr

def avg (μ : Measure Ω) (q c : Ω → ℝ) (v : ℝ) := ∫ w, q w * f (c w) v ∂μ

theorem avg_shape [NeZero μ] {q c : Ω → ℝ}
    (hq : ∀ᵐ w ∂μ, 0 < q w) (hc : ∀ᵐ w ∂μ, c w ∈ Ioo (0:ℝ) 1)
    (hi : ∀ v ∈ Icc (0:ℝ) 1, Integrable (fun w => q w * f (c w) v) μ) :
    avg μ q c 0 = 0 ∧ StrictMonoOn (avg μ q c) (Icc (0:ℝ) 1) ∧
    StrictConcaveOn ℝ (Icc (0:ℝ) 1) (avg μ q c) := by
  refine ⟨by simp [avg, f], ?_, convex_Icc _ _, ?_⟩
  · intro x hx y hy hxy
    apply integral_strict (hi x hx) (hi y hy)
    filter_upwards [hq, hc] with w hw hc'
    exact mul_lt_mul_of_pos_left (inc ⟨hc'.1,hc'.2.le⟩ hx hy hxy) hw
  · intro x hx y hy hne a b ha hb hab
    have hz := (convex_Icc (𝕜 := ℝ) (0:ℝ) 1) hx hy ha.le hb.le hab
    simp only [smul_eq_mul, avg] at hz ⊢
    rw [← integral_const_mul, ← integral_const_mul,
      ← integral_add ((hi x hx).const_mul a) ((hi y hy).const_mul b)]
    apply integral_strict (((hi x hx).const_mul a).add ((hi y hy).const_mul b)) (hi _ hz)
    filter_upwards [hq, hc] with w hw hc'
    have h := (conc hc').2 hx hy hne ha hb hab
    simp only [smul_eq_mul] at h
    simp only [Pi.add_apply]
    convert mul_lt_mul_of_pos_left h hw using 1
    ring

end FMProof.Binary
