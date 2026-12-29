# Second RO3 confirmation test: does Q18 beat equal ranking?

LOCKED 2026-12-24. The candidate asked at 11:57 UTC for RO3 to be improved further and tested. No insider list for this test exists yet, and nothing has been scored.

## Why there is a second test

The first confirmation test failed: Q13 reached 141 of 160 insiders, Q09 reached 136 (p = 0.27), and Q13 found fewer malicious days. That result stands and stays in the thesis. Q18 is a new method, developed afterwards.

## The method (q18.py)

1. Each day, employees are ranked on three things: the SABM score, the autoencoder score, and the number of daily counts above their own earlier maximum.
2. Each rank becomes a surprise, -log(1 - rank + 0.5/n), so a very unusual day counts far more than a slightly unusual one. The three surprises are added.
3. Half of the employee's recent average (half-life 3 active days) is added, and half of their long-term average (half-life 30 active days) is taken away.
4. The 20 employees with the highest result are reviewed. No labels are used in this step. As before, ATBIF itself receives three confirmed incidents per cohort.

## How it was chosen

The rules in ro3_improve/DEV_RULES.md were written first. All candidates were compared only on data already opened: r4.2, r5.2 and the eight cohorts of the two earlier locked tests. Every attempt is logged in ro3_improve/. Development used the four existing insider types, so they are no longer unseen by the method's designers.

## Data

Eight new cohorts from CERT r6.2, with 25% daily variation, a new secret number, and none of the 664 employees changed in earlier tests.

- Main group: 320 insiders, 80 of each existing type.
- New group: 80 insiders of two types written for this test and never used in development (40 each): copying files after hours, and a slow leak of small amounts by email.

## Main question (main group)

Does Q18 beat Q09 on both measures at 20 reviews a day?

- insiders reached (exact two-sided McNemar test)
- average share of each insider's malicious days found (two-sided paired t-test)

**It passes only if both p-values are below 0.01 and Q18 is ahead on both.** The limit is 0.01, not 0.05, because this is the second attempt to confirm RO3.

## Second step (only if the main question passes)

The same two measures against the simple average, the maximum rule and the increase rule. The larger of the two p-values is used, Holm-adjusted across the three, with a limit of 0.05.

## New types (only if the main question passes)

The same two measures against Q09 in the new group, with a limit of 0.05. This is reported separately and cannot rescue a failed main question.

## Always reported, whatever the result

- Q13, both simple rules with four protected places, and Q18 without time, without counts, and with counts only.
- Known, other and new types separately, and reviews spent on harmless accounts.

## Blinding and one run

Someone other than the candidate and Claude creates the insider list on their own computer. The daily reviews are locked by SHA-256 before the list is opened. The test runs once and every result is reported. If it fails, RO3 is reported as not confirmed, and no further RO3 test is run for this thesis.

## Seen beforehand

On the two opened tests, Q18 reached 134 against 107 and 147 against 136 insiders for Q09, with 47.8% against 34.9% and 55.4% against 50.4% of malicious days. These numbers helped to choose Q18, so they are optimistic. One throwaway draw (number 777) checked the generator, and no method was scored on it.

## Limits

- The insiders are simulated, by a generator written with AI help. A pass does not show how Q18 performs on real insiders.
- The normal employees are the same r6.2 population as before, and the 25% variation is an assumption.
- On CERT as released, the maximum rule is about as good as Q18 on both releases.
- The time step added little to the number of insiders reached in development. It added about 4 to 6 points to the share of malicious days.
