import FMProof.Path
import Mathlib.InformationTheory.KullbackLeibler.Basic
import Mathlib.MeasureTheory.Measure.CharacteristicFunction

/-! Corollary 1, with conditional laws as input. Conditional independence here means
P(Y | X_S, X_j) = P(Y | X_S) almost surely. The Fourier convention is Mathlib's. -/
noncomputable section
open MeasureTheory Set Filter InformationTheory
open scoped ENNReal
namespace FMProof

def times : Measure ℝ := volume.restrict (Ioo (0:ℝ) 1)
instance timesProb : IsProbabilityMeasure times := by
  constructor
  simp [times, Measure.restrict_apply, Real.volume_Ioo]

theorem gain_zero_iff_ae (c : Channel) {p : ℝ} (hp : 0 < p) :
    Channel.risk c.ms p - Channel.risk c.mt p = 0 ↔
      ∀ᵐ t ∂times, c.J (snr t) = 0 := by
  have im : IntervalIntegrable c.integrand volume 0 1 := c.integrable_info
  rw [intervalIntegrable_iff_integrableOn_Ioo_of_le zero_le_one] at im
  have ht : ∀ᵐ t ∂times, t ∈ Ioo (0:ℝ) 1 := ae_restrict_mem measurableSet_Ioo
  have hn : 0 ≤ᵐ[times] c.integrand := ht.mono (fun _ h => (c.integrand_bounds h).1)
  rw [c.proposition_one p hp, mul_eq_zero, or_iff_right (div_ne_zero one_ne_zero hp.ne'),
      intervalIntegral.integral_of_le zero_le_one, integral_Ioc_eq_integral_Ioo]
  change (∫ t, c.integrand t ∂times) = 0 ↔ _
  rw [integral_eq_zero_iff_of_nonneg_ae hn im]
  constructor
  · intro h
    filter_upwards [ht, h] with t h1 h2
    exact (mul_eq_zero.mp h2).resolve_left (kernel_pos h1).ne'
  · intro h
    filter_upwards [h] with t ht'
    simp [Channel.integrand, ht']

variable {E : Type*} [MeasurableSpace E] [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [CompleteSpace E] [BorelSpace E] [SecondCountableTopology E]

/-- The conditional channel for tY+(1-t)N, specified by its Fourier transform. -/
structure GaussianObservation (E : Type*) [MeasurableSpace E] [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] where
  law : ℝ → Measure E → Measure E
  finite : ∀ t μ, IsFiniteMeasure μ → IsFiniteMeasure (law t μ)
  fourier : ∀ t ∈ Ioo (0:ℝ) 1, ∀ μ, IsFiniteMeasure μ → ∀ ξ : E,
    charFun (law t μ) ξ = charFun μ (t • ξ) *
      Complex.exp (-(↑(((1-t)^2 * ‖ξ‖^2) / 2 : ℝ) : ℂ))

theorem gaussian_injective (N : GaussianObservation E) {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1)
    (P Q : Measure E) [IsFiniteMeasure P] [IsFiniteMeasure Q] :
    N.law t P = N.law t Q ↔ P = Q := by
  refine ⟨fun h => ?_, fun h => h ▸ rfl⟩
  apply Measure.ext_of_charFun
  funext ξ
  have he := congrArg (fun ν => charFun ν (t⁻¹ • ξ)) h
  dsimp only at he
  rw [N.fourier t ht P inferInstance, N.fourier t ht Q inferInstance,
    smul_inv_smul₀ ht.1.ne'] at he
  exact mul_right_cancel₀ (Complex.exp_ne_zero _) he

variable {Ω : Type*} [MeasurableSpace Ω]

/-- Expected conditional KL in the noisy observation space. -/
def klAt (N : GaussianObservation E) (P Q : Ω → Measure E) (t : ℝ) (x : Ω) :=
  klDiv (N.law t (P x)) (N.law t (Q x))

def cmi (μ : Measure Ω) (N : GaussianObservation E) (P Q : Ω → Measure E) (t : ℝ) :=
  ∫⁻ x, klAt N P Q t x ∂μ

theorem cmi_zero_iff {μ : Measure Ω} (N : GaussianObservation E)
    (P Q : Ω → Measure E) (hP : ∀ x, IsFiniteMeasure (P x)) (hQ : ∀ x, IsFiniteMeasure (Q x))
    {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1) (hmeas : AEMeasurable (klAt N P Q t) μ) :
    cmi μ N P Q t = 0 ↔ P =ᵐ[μ] Q := by
  unfold cmi
  rw [lintegral_eq_zero_iff' hmeas]
  constructor
  · intro h
    filter_upwards [h] with x hx
    letI := hP x
    letI := hQ x
    letI := N.finite t (P x) (hP x)
    letI := N.finite t (Q x) (hQ x)
    exact (gaussian_injective N ht (P x) (Q x)).mp (klDiv_eq_zero_iff.mp hx)
  · intro h
    filter_upwards [h] with x hx
    letI := N.finite t (Q x) (hQ x)
    change klDiv (N.law t (P x)) (N.law t (Q x)) = 0
    rw [hx, klDiv_self]

/-- The chain rule connects the two entropy curves to conditional KL.
This identity and Gaussian I-MMSE in Channel are separate hypotheses. -/
structure ConditionalModel (c : Channel) (μ : Measure Ω) (N : GaussianObservation E)
    (P Q : Ω → Measure E) : Prop where
  finiteP : ∀ x, IsFiniteMeasure (P x)
  finiteQ : ∀ x, IsFiniteMeasure (Q x)
  meas : ∀ t ∈ Ioo (0:ℝ) 1, AEMeasurable (klAt N P Q t) μ
  finiteInfo : ∀ t ∈ Ioo (0:ℝ) 1, cmi μ N P Q t ≠ ⊤
  chain : ∀ t ∈ Ioo (0:ℝ) 1, c.small (snr t) =
    (cmi μ N P Q t).toReal + c.big (snr t)

variable {c : Channel} {μ : Measure Ω} {N : GaussianObservation E} {P Q : Ω → Measure E}

omit [CompleteSpace E] [BorelSpace E] [SecondCountableTopology E] in
theorem ConditionalModel.identity (M : ConditionalModel c μ N P Q)
    {t : ℝ} (ht : t ∈ Ioo (0:ℝ) 1) :
    c.J (snr t) = (cmi μ N P Q t).toReal := by
  unfold Channel.J
  rw [M.chain t ht, add_sub_cancel_right]

omit [CompleteSpace E] [BorelSpace E] [SecondCountableTopology E] in
theorem information_gain (M : ConditionalModel c μ N P Q) {p : ℝ} (hp : 0 < p) :
    Channel.risk c.ms p - Channel.risk c.mt p =
      (1/p) * ∫ t, kernel t * (cmi μ N P Q t).toReal ∂times := by
  rw [c.proposition_one p hp, intervalIntegral.integral_of_le zero_le_one,
    integral_Ioc_eq_integral_Ioo]
  congr 1
  apply integral_congr_ae
  filter_upwards [ae_restrict_mem (μ := volume) (measurableSet_Ioo (a := (0:ℝ)) (b := 1))]
    with t ht
  rw [M.identity ht]

theorem corollary_one (M : ConditionalModel c μ N P Q) {p : ℝ} (hp : 0 < p) :
    Channel.risk c.ms p - Channel.risk c.mt p = 0 ↔ P =ᵐ[μ] Q := by
  rw [gain_zero_iff_ae c hp]
  have step : ∀ t ∈ Ioo (0:ℝ) 1, c.J (snr t) = 0 ↔ P =ᵐ[μ] Q := by
    intro t ht
    rw [M.identity ht, ENNReal.toReal_eq_zero_iff, or_iff_left (M.finiteInfo t ht)]
    exact cmi_zero_iff N P Q M.finiteP M.finiteQ ht (M.meas t ht)
  have hi : ∀ᵐ t ∂times, t ∈ Ioo (0:ℝ) 1 := ae_restrict_mem measurableSet_Ioo
  constructor
  · intro h
    obtain ⟨t, ht, he⟩ := (hi.and h).exists
    exact (step t ht).mp he
  · exact fun h => hi.mono (fun t ht => (step t ht).mpr h)

end FMProof
