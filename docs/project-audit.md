# Legacy notebook audit

The original notebook is retained in `notebooks/legacy/` with outputs removed.
It is useful as a historical record, but it is not the executable source of
truth.

## Corrected issues

| Legacy behaviour | Impact | Revision |
| --- | --- | --- |
| Flatten padded storms before window generation | Windows cross padding and storm boundaries | Generate windows inside each storm |
| Fit one scaler per complete storm | Leakage and no inference path for unseen storms | Fit shared normalizers on training storms only |
| Predict numeric grid identifiers | Nearby cells can have numerically distant IDs | Predict geographic displacement |
| Hard-code reshape size `47460` | Pipeline breaks when filtering changes | Derive all shapes from data |
| Use trigonometric functions directly on degrees | Incorrect bearings | Convert coordinates to radians |
| Remove all rows with pressure `0` | Discards most observations | Preserve rows and model missingness explicitly |
| Retain conflicting positions at one timestamp | Introduces ambiguous trajectory steps | Exclude the complete affected storm |
| Mix standalone `keras` and `tensorflow.keras` imports | Version-dependent runtime behaviour | Use `tensorflow.keras` through TensorFlow only |
| Keep large notebook outputs in source | Repository noise and review friction | Strip generated outputs |

## Remaining limitations

The source data ends in 2008 and does not include atmospheric predictor
fields. Results should be interpreted as an educational sequence-modelling
experiment rather than a meteorological forecasting benchmark.
