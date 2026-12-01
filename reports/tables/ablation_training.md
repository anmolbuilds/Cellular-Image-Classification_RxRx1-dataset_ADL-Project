| Step                                             | Val acc (raw)   | Δ vs previous   | Val acc (final)   |
|:-------------------------------------------------|:----------------|:----------------|:------------------|
| Plain: global norm, softmax, no controls, no aug | 24.49%          |                 | 53.39%            |
| + per-plate normalisation                        | 32.14%          | +7.65 pp        | 61.04%            |
| + control wells as extra classes                 | 36.41%          | +4.27 pp        | 66.70%            |
| + augmentation                                   | 26.05%          | -10.36 pp       | 68.33%            |
| + ArcFace head                                   | 21.90%          | -4.15 pp        | 60.02%            |
| + cell-type FiLM (full recipe)                   | 24.15%          | +2.26 pp        | 62.57%            |