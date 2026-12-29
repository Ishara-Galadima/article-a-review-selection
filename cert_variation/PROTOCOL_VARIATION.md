# Protocol: ATBIF against simple rules under day-to-day variation
Written 2026-12-24, before any method was scored on changed data. Status: DEVELOPMENT on CERT r4.2 and r5.2, both already examined. No result here is an independent confirmation.

## Question
Normal CERT employees have almost constant daily counts, so a simple rule finds most insiders. When normal behaviour varies from day to day, does ATBIF find more malicious days than simple rules at 20 reviews a day?

## Changed data
`vary.py` changes normal events only. Recorded malicious events stay exactly as released. The change applies to every employee on every day, without using the labels.

| Level | Normal daily counts |
|---|---|
| 0 | As released |
| 1 | Daily variation of 10%, no extra count noise |
| 2 | Daily variation of 25%, plus Poisson count noise |
| 3 | Daily variation of 50%, plus Poisson count noise |
| 4 | As level 3, plus harmless 10 to 40 day episodes of extra device, web or email use (0.35 expected per employee) |

Variation is log-normal, with half its variance shared by all activity types and a day-to-day correlation of 0.5. Levels 1 to 4 use three random draws (seeds 1, 2, 3).
No published measurement of real daily variation was found. The levels are assumptions, so the result is a sensitivity analysis and not an estimate for a real organisation.

## Methods
Every learned part is retrained on the changed data with the archived formulas, windows and settings. Nothing is tuned.
- Q09 and Q13: the thesis policies, from the rebuilt SABM and autoencoder scores.
- M5_4: the Stage 1 method, four protected places. M5_20: its score fills all 20 places. Both train on the other release at the same level.
- Rule_max: how many of the five daily counts exceed the employee's own maximum on days 0 to 199.
- Rule_z: sum of positive standardised increases in the five log counts, against the employee's own mean and standard deviation on days 0 to 199 (floor 0.25). Included because Rule_max is expected to weaken when counts vary.
- Rule_max_4 and Rule_z_4: the same rules with four protected places, reported as secondary.
The rules use no labels. All ATBIF methods use some labels.

r5.2 is rebuilt without its 43 content cues, because they cannot be recalculated from counts.

## Measures
Primary: each insider's share of malicious days found from day 200, averaged over insiders (66 in r4.2, 92 in r5.2).
Also reported: insiders found, malicious days, later malicious days, false-positive rate.

## Decision rule, for each level
Candidates are Q13, M5_4 and M5_20. A candidate "adds value" only if both hold in both releases:
1. Its primary measure is above Rule_max AND above Rule_z, with the 98.33% account-bootstrap interval of the paired difference above zero (draws averaged per insider first; 98.33% allows for three candidates).
2. It finds, on average, no more than two insiders fewer than either rule.
All levels and methods are reported, including losses.

## What was seen beforehand
All level 0 results for the archived scores (Stage 1). On r4.2 draw 1, the share of malicious days above the employee's own maximum: 88% as released and 11% to 15% at levels 2 to 4. Level 1 was added after that, as a gentler step that favours the rule. No method had been scored on changed data.

## Validity check
At level 0, the rebuilt Q09 and Q13 results are compared with the archived ones and any difference is reported.
Result before locking (r4.2, unchanged data): rebuilt Q09 finds 62 insiders, 436 malicious days and 16 later days (archived 61, 433, 15). Rebuilt Q13 finds 63, 434 and 10 (archived 63, 432, 10).
