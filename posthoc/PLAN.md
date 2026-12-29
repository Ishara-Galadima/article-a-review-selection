# Post hoc analyses for Article A (written 28 December 2026, before any of them was run)
The results of the confirmation test are known, so nothing here is a confirmation. Every item is reported whatever it shows. SBS itself is not changed or re-chosen.
Data: the eight cohorts of the first test (stored activity, `ro3_confirm2/run1`), scored again with the unchanged locked code. A cohort is used only if its stored daily selections are reproduced exactly.
1. Budgets 5, 10, 20, 50 and 100: SBS, equal ranking, average of scores and the two count rules.
2. Same three signals at 20 reviews, other ways to join them, without the temporal step: mean rank, maximum rank, reciprocal rank fusion (constant 60), Stouffer (normal scores), sum of surprises. Mean rank and Stouffer also with the same temporal step.
3. Settings at 20 reviews, one changed at a time: short half-life 2 and 7, long half-life 15 and 60, weight 0.25 and 1.
4. Local ISFL-AE and BRITD (`ro2_published/published.py`, unchanged) on the same cohorts, budgets as in 1.
5. Running time of the selection step per day.
Outcomes: insiders reached (exact McNemar) and mean share of malicious days (paired t-test, 95% interval; also by cohort), four main types.

## Change to the plan (28 December 2026, after two cohorts were scored and before any detection result of the rerun was looked at)
The stored daily selections were not reproduced exactly. For cohorts 1 and 2, 86% and 92% of the SBS selections are the same. The count-only rules are reproduced fully, so data and selection code agree. The learned scores differ. The likely source is network training on another processor or another version of the libraries, whose versions were not recorded in December 24's log. Requiring exact reproduction would leave no data, so:
- all eight cohorts are used, as a second training of the same locked method on the same activity;
- every comparison is made inside the rerun, so all rules share the same scores;
- the main comparison (SBS against equal ranking) is reported for the rerun as well, whatever it shows, with the overlap;
- the results of the confirmation test remain those of the first run.

## Added after items 1 to 3 and 5 had been seen (28 December 2026)
Reciprocal rank fusion did better than expected without the temporal step, so it is also run with the same temporal step ("Reciprocal rank (3) + time"), as was planned for mean rank and Stouffer. The sum of surprises is compared with it directly. Reported whatever it shows. SBS is not changed.
