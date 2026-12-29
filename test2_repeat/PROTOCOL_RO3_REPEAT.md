# Blinded repeat of the Q18 confirmation test

Written 2026-12-25, before any insider list for this test exists. Nothing has been scored.

## Why

Q18 passed its confirmation test on 2026-12-24, but Claude created and kept that insider list, so the test was not independently blinded. This is one replication with a list made and held by someone else. It does not replace the first test, and both are reported.

## What is unchanged

- The method: Q18 (q18.py) and the scoring code are the same files as in ro3_confirm2.
- The incident generator, 25% daily variation, 20 reviews a day and three confirmed incidents per cohort for ATBIF.
- The size: eight new cohorts from CERT r6.2, with 320 insiders of the four main types and 80 of the two further types.
- The evaluation code.

## What changes

- The secret number is new, and none of the 1,408 employees changed in earlier tests can be chosen.
- The list keeper runs the package on their own computer. The package asks for their role, whose computer it is and whether they take part in the analysis. The answers are kept with the files.
- The two further insider types were opened in the first Q18 test, so they are no longer new. They are reported separately, as before.

## Main question (320 insiders)

Does Q18 beat Q09 on both measures at 20 reviews a day?

- insiders reached (exact two-sided McNemar test)
- average share of each insider's malicious days found (two-sided paired t-test)

It passes only if Q18 is ahead on both and both p-values are below 0.01.

## Second comparison (only if the main question passes)

Q18 against the maximum rule, on the same two measures. As in the first test, the simple average and the increase rule are tested with it, and the larger p-value of each pair is Holm-adjusted across the three, with a limit of 0.05.

## One run

The daily reviews are locked by SHA-256 before the list is opened. The evaluation runs once and every result is reported. The two Q18 tests are not pooled to change a verdict. If this test fails, the thesis says that the first result was not replicated under independent blinding. No further test of RO3 follows.

If the keeper turns out to be the candidate or someone who takes part in the analysis, or the package was run more than once, the run is reported as not independently blinded.

## Limits

The insiders are still simulated, by the same generator. A pass shows that the first result did not depend on who held the list. It does not show how Q18 performs on real insiders.
