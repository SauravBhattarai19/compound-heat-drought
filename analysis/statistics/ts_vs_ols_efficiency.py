"""Relative efficiency of the Theil-Sen slope vs OLS for the series lengths of this study (R1: "Sen's slope ... suffers
more strongly from the limited sample size than an OLS estimator would"). var(OLS)/var(Theil-Sen) under Gaussian iid
and AR(1) (phi = 0.3) errors, n = 47 (1979-2025) and 76 (1950-2025), 20,000 replicates. (2026-11-16)
Result: 0.94 (iid) and 0.96 (AR(1) 0.3) at both lengths, i.e. Theil-Sen loses about 4-6% efficiency."""
import numpy as np

rng = np.random.default_rng(1)
for n in (47, 76):
    t = np.arange(n); i, j = np.triu_indices(n, 1)
    for phi in (0.0, 0.3):
        e = np.zeros((20000, n + 50)); x = rng.normal(size=(20000, n + 50))
        for k in range(1, n + 50):
            e[:, k] = phi * e[:, k - 1] + x[:, k]
        E = e[:, 50:]
        ols = np.polyfit(t, E.T, 1)[0]
        ts = np.median((E[:, j] - E[:, i]) / (j - i), axis=1)
        print(f"n={n} phi={phi}: var(OLS)/var(Theil-Sen) = {ols.var() / ts.var():.3f}")
