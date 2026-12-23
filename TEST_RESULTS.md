# Initial numerical verification

The following example inputs were independently evaluated with SciPy 1.17.0. These are smoke tests of the formulas and reference-distribution calculations, not a substitute for instructor acceptance testing of every possible input combination.

| Procedure | Example test statistic | Two-sided p-value |
|---|---:|---:|
| One-sample Z mean | 2.00000 | 0.045500 |
| Two-sample Z means | 1.823 | 0.068299 |
| One-sample Z proportion | 1.69706 | 0.089686 |
| Two-sample Z proportions | 1.710 | 0.087061 |
| One-sample t | 1.50000 (df=15) | 0.154367 |
| Pooled independent t | 1.805 (df=36) | 0.078123 |
| Welch independent t | 1.799 (df≈34.9) | 0.080368 |
| Paired t | 2.771 (df=11) | 0.018185 |
| Chi-square GOF | 12.000 (df=3) | 0.006364 |
| Chi-square independence/homogeneity | 4.500 (df=2) | 0.105285 |
| Chi-square single variance | 29.6875 (df=19) | 0.111825 |

The application also passed Python syntax compilation. Before classroom release, test the app interactively with the course textbook's exact examples, especially edge cases and tail directions.
