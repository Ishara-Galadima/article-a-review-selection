# Missing-type test: does ATBIF find a kind of misuse that was absent from its labelled examples?
Written 30 December 2026, before any insider of this test existed. The candidate approved the test at 00:39 UTC.

## Question
ATBIF receives a few confirmed incidents. A detector trained on one or several kinds of misuse also learns from confirmed incidents. When the kind of misuse to be found is missing from those examples, which one finds more of it?
This is a test of the multi-scenario claim. It is not a further test of RO3, and it changes none of the earlier locked results. Q18 is not changed and no setting is chosen from these data.

## Data
Eight new cohorts on the normal activity of CERT r6.2, 25% daily variation, the locked generator and scoring code of ro3_confirm2 through the wrapper gen.py. The 2,152 employees changed in the tests used to develop or confirm Q18 are excluded.
Each cohort: 60 test insiders (10 of each of six kinds), 40 employees with harmless changes, and 18 confirmed incidents on days 150 to 174 (three of each kind).
Kinds: leaver copying to removable storage, colleagues' computers, cloud upload, mail forwarding, after-hours copying, slow leak by email.

## Example sets
- One kind: only the three incidents of one kind are labelled (six sets).
- One kind missing: the fifteen incidents of the other five kinds are labelled (six sets).
- All kinds: all eighteen (one set).
Confirmed incidents that are not in the set are removed from the fitting rows, for every method alike.

## Methods, all at 20 reviews a day
- ATBIF: Q18, unchanged. Its labelled score is refitted for each example set. The networks use no labels and are trained once per cohort.
- Trained detector, logistic: ATBIF's own context features, classes balanced, 20,000 unlabelled employee-days as negatives (as in the exploratory analysis of Figure B.36).
- Trained detector, random forest: same features and rows, 300 trees, balanced.
- Without labels: ATBIF's autoencoder alone; the local ISFL-AE and BRITD (ro2_published/published.py, unchanged).

## Measure
Share of each insider's malicious days found (mean over 480 insiders). Insiders reached are also reported.

## Criteria (two-sided paired t-tests over insiders; ATBIF must be ahead)
- C1. One kind labelled, the other five kinds tested (mean over the five sets that lack the insider's kind): ATBIF beats both trained detectors, larger p < 0.01.
- C2. The insider's own kind missing, five kinds labelled: ATBIF beats both trained detectors, larger p < 0.01.
- C3. In the setting of C2, ATBIF beats the autoencoder alone, ISFL-AE and BRITD, Holm-adjusted p < 0.05 for each.
- C4. ATBIF loses at most 5 points when the insider's own kind is missing, compared with all kinds labelled (upper end of the 95% interval of the loss below 5).
The multi-scenario claim is raised from supporting to full contribution only if C1, C2 and C3 all pass. C4 decides whether the text may say that ATBIF hardly depends on examples of the kind. Any failure is reported and the present wording stays.

## Always reported
Each kind separately, including cloud upload; the weakest kind of each method; trained detectors on their own kind; equal ranking; Q18 without its labelled score; reciprocal rank fusion with the same temporal step; p-values over the eight cohort means; reviews of harmless changes.

## Conduct
The random number is drawn by the computer and not shown. Selections of all methods are locked by SHA-256 before the list of test insiders is opened. One run. Claude does every step, so the test is not independently blinded. The code was rehearsed on the scores of an old cohort with a made-up random list, so its output had no meaning. A throwaway draw (number 777) checked the generator and was deleted unscored. The refitted labelled score reproduces the stored score of the old cohort (largest difference 0.01).

## Known beforehand
In the earlier tests ATBIF's three examples covered two kinds, and it found the four other kinds as well. Two of its three signals use no labels, so an advantage over trained detectors on missing kinds is expected. The size, and the comparison with label-free methods and with five kinds labelled, are not known. The six kinds come from the project's own generator and were seen in earlier tests.
