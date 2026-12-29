# Article A: three further draws of simulated insiders (written 28 December 2026, before any of them was created)
Purpose: answer two questions a reviewer may ask. (1) Is SBS better, equal or worse than reciprocal rank fusion (RRF) with the same temporal step? This was a post hoc finding on the first test and needs fresh insiders. (2) Does the lead of SBS over equal ranking depend on the settings of the generator?
SBS is not changed. No setting is chosen from these draws. All results are reported whatever they show. This is not a new confirmation of RO3 and does not replace the two locked tests.

## Draws (CERT r6.2 background; locked generator and scoring code of ro3_confirm2, unchanged; changes only through the wrapper gen.py)
- F, fresh: eight cohorts, standard settings (25% variation). 320 insiders of four main types + 80 of two further types.
- H, half amounts: four cohorts; every amount of an insider's activity on a day is halved (rounded up). 160 + 40 insiders.
- V, 50% variation: four cohorts; standard amounts, normal activity varies by 50%. 160 + 40 insiders.
Employees changed in the tests used to develop SBS, in its confirmation, in its repeat or in the RO1/RO2 test are excluded (2,152 accounts). The three draws may share employees with each other and with the RO2 published-methods test, which played no part in SBS.

## Rules compared at 20 reviews a day (same three signals and code as posthoc.py)
SBS; equal ranking (two scores); average of scores; RRF (constant 60) with the temporal step; mean rank of three signals with the temporal step.

## Questions
Q1 (draw F, main types): SBS against RRF + time on mean share of malicious days. Margin set now: 2 percentage points. The rules are called equivalent if the 90% interval of the paired difference lies inside -2 to +2 (two one-sided tests at 5%). If the 95% interval excludes zero, that is stated as well, in either direction. Insiders reached: exact McNemar.
Q2 (each draw, main types): SBS against equal ranking, share (paired t-test, 95% interval; also by cohort) and insiders reached (exact McNemar).
Also reported: SBS against the other rules, the further types, share of reviews on harmless changes.

## Conduct
The random number is drawn by the computer and is not shown. The insider lists stay unopened until the score files are locked by SHA-256. Claude does all steps, so this is not independently blinded. One run.
