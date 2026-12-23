# Validation checklist

Before classroom release, test each procedure with textbook examples and verify:
- Z one-mean: z=(xbar-mu0)/(sigma/sqrt(n)); standard normal tails.
- Z two-means: denominator sqrt(sigma1^2/n1+sigma2^2/n2).
- Z one-proportion: null-based SE sqrt(p0(1-p0)/n).
- Z two-proportions: pooled p=(x1+x2)/(n1+n2) under H0:p1=p2.
- One-sample t and paired t: df=n-1.
- Pooled t: pooled variance and df=n1+n2-2.
- Welch t: Welch-Satterthwaite df.
- Chi-square GOF: df=k-1 (minus any parameters estimated from data).
- Independence/homogeneity: df=(r-1)(c-1).
- Single variance: chi-square=(n-1)s^2/sigma0^2, df=n-1.
- For every test, left/right/two-tailed critical decisions agree with p-value decisions.
