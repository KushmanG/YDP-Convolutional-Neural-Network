| Method | log10 Γ: R² | log10 Γ: RMSE | log10 Γ*: R² | log10 Γ*: RMSE | κ: R² | κ: RMSE | ms per snapshot |
|---|---|---|---|---|---|---|---|
| g(r) peak → Γ* | — | — | 0.775 ± 0.041 | 0.281 ± 0.022 | — | — | 2.11 |
| g(r) + kNN | 0.822 ± 0.011 | 0.257 ± 0.005 | 0.891 ± 0.009 | 0.196 ± 0.006 | 0.048 ± 0.042 | 0.619 ± 0.010 | 2.16 |
| g(r) + ridge | 0.894 ± 0.009 | 0.199 ± 0.007 | 0.958 ± 0.003 | 0.122 ± 0.005 | 0.365 ± 0.065 | 0.506 ± 0.027 | 2.12 |
| g(r) + quadratic ridge | 0.905 ± 0.010 | 0.187 ± 0.005 | 0.966 ± 0.003 | 0.110 ± 0.003 | 0.350 ± 0.039 | 0.512 ± 0.015 | 2.12 |
| g(r) + boosted trees | 0.904 ± 0.009 | 0.188 ± 0.006 | 0.966 ± 0.003 | 0.110 ± 0.003 | 0.275 ± 0.047 | 0.541 ± 0.017 | 2.91 |
| CNN, joint (Γ, κ) | 0.908 ± 0.010 | 0.184 ± 0.012 | 0.955 ± 0.008 | 0.126 ± 0.014 | 0.494 ± 0.047 | 0.451 ± 0.016 | 4.93 |
| CNN, Γ only | 0.913 ± 0.010 | 0.179 ± 0.005 | — | — | — | — | 4.85 |
| Floor: training mean | -0.003 ± 0.003 | 0.611 ± 0.022 | -0.003 ± 0.004 | 0.597 ± 0.022 | -0.003 ± 0.002 | 0.636 ± 0.008 | — |
| Floor: κ from true Γ* | — | — | — | — | 0.095 ± 0.053 | 0.604 ± 0.021 | — |

Mean ± std over 5 test folds (v4 split, phase = liquid). RMSE in units of the target (decades for log10).
Speed: median time per snapshot from raw positions to prediction, batch 1, CPU, 1 thread.
—: the method can't predict that target.
