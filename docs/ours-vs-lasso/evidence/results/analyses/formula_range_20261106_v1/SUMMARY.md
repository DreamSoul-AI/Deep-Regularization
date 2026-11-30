# Where the seven-coefficient Recall@2 formula holds

On the six dense-grid settings inside the original parameter range, the formula closely follows Full3D. Its mean absolute difference from Full3D is 1.2 percentage points on Ring and 6.7 on XOR. Against actual feature recovery, the errors are much larger at 25.3 and 21.8 points. The original range describes where the simpler equation approximates the model. The evidence does not identify a rectangular range that guarantees accurate recovery forecasts.

## Predicted and observed recovery

The upper panels show the bounded forecast against the observed mean of the same two instances per task. The diagonal is exact agreement. Larger symbols combine coincident settings, and counts of three or more appear in the symbol. Orange triangles mark raw predictions outside 0–100%. The lower panels show the bounded forecast minus the observed mean across the full main grid, with one panel per learning rate. Black outlines mark settings inside all three original ranges.

![Ring predicted and observed Recall@2, with dense-grid errors](ring_predicted_vs_actual.png)

![XOR predicted and observed Recall@2, with dense-grid errors](xor_predicted_vs_actual.png)

## Errors against observed Recall@2

Each cell below reports mean absolute error in percentage points. The denominator is the number of parameter triples per task. The first two rows partition the full dense grid.

| Settings | Triples | Ring bounded | XOR bounded | Ring raw | XOR raw |
|---|---:|---:|---:|---:|---:|
| Dense grid inside original range | 6 | 25.25 | 21.80 | 25.25 | 21.80 |
| Dense grid outside original range | 119 | 13.06 | 20.12 | 24.99 | 41.63 |
| Full dense grid | 125 | 13.65 | 20.20 | 25.00 | 40.68 |
| Upper-C check | 9 | 33.09 | 38.61 | 33.09 | 41.17 |
| Larger-scale runs | 16 | 20.80 | 28.32 | 21.10 | 51.29 |

**How closely does the formula follow Full3D itself?** Mean absolute differences between their bounded predictions on the full grid were 7.10 points on Ring and 17.59 on XOR. The differences increased to 13.43 and 27.37 on the upper-C check, and 18.27 and 25.88 on the larger-scale settings. These comparisons use the November relationship Full3D model that supplied the original 12 forecasts. All 150 historical paired outcomes per task contributed to fitting that model.

## Where the errors occur

- **Inside the original range.** The original 12 settings used C of 0.02 or 0.08, ρ of 1 or 4, and learning rates of 0.0002, 0.001 or 0.005. The dense grid samples six further triples within those bounds, all at C ≈ 0.03162, with ρ of 1 or 3.162 and learning rates of approximately 0.000316, 0.001 or 0.003162. At C ≈ 0.03162, ρ ≈ 3.162 and lr ≈ 0.003162, Ring was forecast at 64.6% and observed at 25% (instances 0%, 50%). At that C and ρ but lr ≈ 0.000316, XOR was forecast at 57.2% and both instances reached 100%. These interior checks sample just one C level.
- **Low C on Ring.** At C = 0.001 and 0.003162 combined, bounded MAE was 8.2 points across 50 dense-grid settings. Of those, 37 raw forecasts exceeded 100% at settings where both instances actually recovered both features. This explains much of the apparent accuracy at low C.
- **Upper C.** At C ≈ 0.3162, ρ = 0.1 and lr = 0.001, Ring was forecast at 31.1% and both instances reached 100%. At the same C, ρ ≈ 0.3162 and lr = 0.01, XOR was forecast at 89.6% and both instances scored zero.
- **Larger-scale XOR.** Holding C = 1 and ρ = 100, the raw forecast at lr = 0.00001 was 180.2%, which clips to 100%. At lr = 0.1 it was −150.1%, which clips to zero. Both instances scored zero at both learning rates. Across all 16 larger-scale settings, 12 had zero mean recovery. Always predicting zero would have scored 7.81 points MAE against the formula's 28.32.

## Formula and scope

With x = log₂(C/0.04), y = log₂(ρ/2), and z = log₅(lr/0.001), the previous formulas predict Recall@2 in percent.

- Ring = 65.10 − 11.27x − 3.04y + 1.05xy + z(1.22 + 3.19x − 4.57y)
- XOR = 56.50 − 10.73x − 10.13y + 2.50xy + z(2.60 + 1.84x − 12.20y)

This analysis applies the coefficients as previously reported in chat, rounded to two decimals, without fitting. Raw predictions evaluate the equations as written. Bounded predictions clip the output to [0%, 100%]. The same rule applies throughout. It clipped 49/125 Ring and 54/125 XOR main-grid forecasts, 0/9 and 1/9 upper-C forecasts, and 1/16 and 7/16 larger-scale forecasts, respectively.

The 600 historical fit outcomes yield 300 task–setting means across the two tasks, with complete instance pairs and unambiguous Recall@2 in every case. The dense grid includes the 108 reused evaluations once. The 300 means were checked against the development targets of the November Full3D model. The check is retrospective and uses the same two previously observed datasets per task, 128 input features and 120 epochs. It tests a fixed formula across parameter settings. It supplies no new independent datasets, training or refitting.

[Per-setting predictions, both instance outcomes and source job IDs](paired_predictions.csv) · [Reproduce the figures](plot_formula.py) · [Frozen dense grid](../../studies/dense_grid_20261029_v1/SUMMARY.md) · [Frozen larger-scale runs](../../studies/predictive_scaling_20261030_v1/SUMMARY.md) · [Original 12-setting study](../../studies/relationship_20261101_continuation_v1/SUMMARY.md)
